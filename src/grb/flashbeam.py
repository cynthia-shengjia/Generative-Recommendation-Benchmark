"""Cached T5 beam search with optional tensorized catalog-prefix constraints."""

import torch
from transformers.modeling_outputs import BaseModelOutput


class TensorTrie:
    """Per-depth child tables; unused slots have valid=False and safe gather indices."""

    def __init__(self, index):
        levels = [{} for _ in range(index.code_length)]
        for code in index.codes.values():
            for depth, token in enumerate(code):
                levels[depth].setdefault(code[:depth], set()).add(token)
        prefixes = [sorted(level) for level in levels]
        node_ids = [{prefix: i for i, prefix in enumerate(level)} for level in prefixes]
        self.tables = []
        for depth, level in enumerate(levels):
            width = max(map(len, level.values()))
            tokens = torch.zeros(len(level), width, dtype=torch.long)
            children = torch.zeros_like(tokens)
            valid = torch.zeros_like(tokens, dtype=torch.bool)
            for row, prefix in enumerate(prefixes[depth]):
                choices = sorted(level[prefix])
                tokens[row, :len(choices)] = torch.tensor(choices)
                valid[row, :len(choices)] = True
                if depth + 1 < len(levels):
                    children[row, :len(choices)] = torch.tensor([
                        node_ids[depth + 1][prefix + (token,)] for token in choices
                    ])
            self.tables.append((tokens, children, valid))
        self.devices = {}

    def on(self, device):
        key = str(device)
        if key not in self.devices:
            self.devices[key] = [tuple(t.to(device) for t in level) for level in self.tables]
        return self.devices[key]


def trie_tables(index, device):
    trie = getattr(index, "_tensor_trie", None)
    if trie is None:
        trie = index._tensor_trie = TensorTrie(index)
    return trie.on(device)


class FlashBeamDecoder:
    """One encoder pass, cached decoder steps, and parent-aligned self/cross KV caches.

    Decode exactly code_length SID positions, then append a deterministic EOS.
    With constraint='none', all vocabulary tokens compete at every SID position,
    including reserved tokens; malformed codes are handled as invalid recommendations.
    """

    def __init__(self, model, index, constraint="trie"):
        if not getattr(model.config, "is_encoder_decoder", False):
            raise ValueError("FlashBeam requires a T5 encoder-decoder model")
        if constraint not in {"trie", "none"}:
            raise ValueError("constraint must be trie or none")
        self.model, self.index, self.constraint = model, index, constraint

    @torch.no_grad()
    def __call__(self, inputs, count, num_beams=None, temperature=1.0, return_scores=False):
        if count < 1 or temperature <= 0:
            raise ValueError("Generation count and temperature must be positive")
        support = (
            len(self.index.item_ids) if self.constraint == "trie"
            else self.model.config.vocab_size ** self.index.code_length
        )
        if count > support:
            raise ValueError("Cannot return more distinct beams than the selected SID support")
        width = max(count, num_beams or count)
        width = min(width, support)
        source, attention = inputs["input_ids"], inputs["attention_mask"]
        batch, device = source.shape[0], source.device
        hidden = self.model.get_encoder()(
            input_ids=source, attention_mask=attention, return_dict=True
        ).last_hidden_state
        encoder = BaseModelOutput(last_hidden_state=hidden)
        prefixes = source.new_full((batch, 1, 1), self.index.pad_id)
        scores = hidden.new_zeros((batch, 1), dtype=torch.float32)
        nodes = source.new_zeros((batch, 1))
        tables = trie_tables(self.index, device) if self.constraint == "trie" else None
        cache = None
        expanded_source, expanded_mask = source, attention
        trierec = getattr(self.model.config, "recommendation_model", None) == "trierec"
        for depth in range(self.index.code_length):
            previous_width = prefixes.shape[1]
            history = prefixes.reshape(batch * previous_width, -1)
            kwargs = {"encoder_input_ids": expanded_source, "decoder_history_ids": history} if trierec else {}
            output = self.model(
                encoder_outputs=encoder,
                attention_mask=expanded_mask,
                decoder_input_ids=history if cache is None else history[:, -1:],
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
                **kwargs,
            )
            logits = output.logits[:, -1].float() / temperature
            if tables is not None:
                token_table, child_table, valid_table = tables[depth]
                candidates = token_table[nodes.reshape(-1)]
                children = child_table[nodes.reshape(-1)]
                legal = valid_table[nodes.reshape(-1)]
                logits = logits.gather(1, candidates).masked_fill(~legal, -torch.inf)
            logps = logits.log_softmax(-1)
            choices = logps.shape[-1]
            joint = scores[:, :, None] + logps.view(batch, previous_width, choices)
            next_width = min(width, previous_width * choices)
            scores, selected = joint.flatten(1).topk(next_width, dim=-1)
            parents, offsets = selected.div(choices, rounding_mode="floor"), selected.remainder(choices)
            rows = (torch.arange(batch, device=device)[:, None] * previous_width + parents).flatten()
            if tables is not None:
                tokens = candidates[rows, offsets.flatten()].view(batch, next_width)
                nodes = children[rows, offsets.flatten()].view(batch, next_width)
            else:
                tokens = offsets
            prefixes = torch.cat([
                prefixes.gather(1, parents[:, :, None].expand(-1, -1, prefixes.shape[-1])),
                tokens[:, :, None],
            ], dim=-1)
            if depth + 1 < self.index.code_length:
                cache = output.past_key_values
                if cache is None or not hasattr(cache, "reorder_cache"):
                    raise TypeError("FlashBeam requires the Transformers T5 Cache interface")
                cache.reorder_cache(rows)
                if previous_width != next_width:
                    encoder = BaseModelOutput(last_hidden_state=hidden.repeat_interleave(next_width, 0))
                    expanded_source = source.repeat_interleave(next_width, 0)
                    expanded_mask = attention.repeat_interleave(next_width, 0)
        if scores.shape[1] < count or not torch.isfinite(scores[:, :count]).all():
            raise ValueError("Not enough finite beam candidates; reduce count or inspect model logits")
        tokens = prefixes[:, :count, 1:]
        eos = tokens.new_full((batch, count, 1), self.index.eos_id)
        sequences = torch.cat((tokens, eos), dim=-1).flatten(0, 1)
        return (sequences, scores[:, :count]) if return_scores else sequences
