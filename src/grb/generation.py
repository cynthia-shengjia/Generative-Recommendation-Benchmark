"""Shared fixed-length SID distributions for generation and policy likelihoods."""

import torch
from transformers import GenerationConfig, LogitsProcessor, LogitsProcessorList

from .flashbeam import FlashBeamDecoder, trie_tables


class ItemTrie(LogitsProcessor):
    def __init__(self, index):
        self.pad_id, self.eos_id = index.pad_id, index.eos_id
        self.nodes = {}
        for code in index.codes.values():
            sequence = (self.pad_id,) + code + (self.eos_id,)
            for length in range(1, len(sequence)):
                self.nodes.setdefault(sequence[:length], set()).add(sequence[length])
        self.nodes = {key: tuple(sorted(values)) for key, values in self.nodes.items()}

    def allowed(self, prefix):
        prefix = tuple(prefix)
        if self.eos_id in prefix[1:]:
            return (self.pad_id,)
        return self.nodes.get(prefix, ())

    def __call__(self, input_ids, scores):
        allowed_mask = torch.zeros_like(scores, dtype=torch.bool)
        for row, prefix in enumerate(input_ids.tolist()):
            allowed = self.allowed(prefix)
            if not allowed:
                raise ValueError(f"No legal item continuation for prefix {prefix}")
            allowed_mask[row, list(allowed)] = True
        return scores.masked_fill(~allowed_mask, -torch.inf)


class SIDLogitsProcessor(LogitsProcessor):
    def __init__(self, index, constraint, temperature):
        self.length, self.eos_id = index.code_length, index.eos_id
        self.trie = ItemTrie(index) if constraint == "trie" else None
        self.temperature = temperature

    def __call__(self, input_ids, scores):
        if input_ids.shape[1] == self.length + 1:
            forced = torch.full_like(scores, -torch.inf)
            forced[:, self.eos_id] = 0.0
            return forced
        scores = scores / self.temperature
        return self.trie(input_ids, scores) if self.trie else scores


@torch.no_grad()
def generate(
    model, inputs, index, count, mode="beam_search", temperature=1.0, num_beams=None,
    beam_backend="hf", constraint="trie",
):
    if count < 1 or temperature <= 0:
        raise ValueError("Generation count and temperature must be positive")
    if beam_backend not in {"hf", "flashbeam"} or constraint not in {"trie", "none"}:
        raise ValueError("Use beam_backend=hf|flashbeam and constraint=trie|none")
    if mode not in {"sampling", "beam_search"}:
        raise ValueError(f"Unknown generation mode: {mode}")
    support = len(index.item_ids) if constraint == "trie" else model.config.vocab_size ** index.code_length
    if mode == "beam_search" and count > support:
        raise ValueError("Cannot return more distinct beams than the selected SID support")
    if mode == "beam_search" and beam_backend == "flashbeam":
        return FlashBeamDecoder(model, index, constraint)(inputs, count, num_beams, temperature)
    width = min(max(count, num_beams or count), support)
    kwargs = {
        "do_sample": mode == "sampling",
        "num_return_sequences": count,
        "num_beams": 1 if mode == "sampling" else width,
        "max_new_tokens": index.code_length + 1,
        "pad_token_id": index.pad_id,
        # SID positions have fixed length; EOS/PAD inside an unconstrained SID are invalid item tokens.
        "eos_token_id": None,
        "decoder_start_token_id": index.pad_id,
        "logits_processor": LogitsProcessorList([SIDLogitsProcessor(index, constraint, temperature)]),
        "renormalize_logits": True,
        "length_penalty": 0.0,
        "use_cache": True,
    }
    if mode == "sampling":
        kwargs.update(top_k=0, top_p=1.0)
    sequences = model.generate(
        input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
        generation_config=GenerationConfig(), use_model_defaults=False, **kwargs
    )
    return sequences[:, 1:]


def completion_mask(tokens, eos_id=1, pad_id=0):
    # Include the first EOS, ignore every subsequent token (even if not PAD).
    eos = tokens.eq(eos_id)
    before_eos = eos.cumsum(-1) - eos.long() == 0
    return before_eos & tokens.ne(pad_id) & tokens.ne(-100)


def token_logps(model, inputs, completions, index, temperature=1.0, constraint="trie"):
    if constraint not in {"trie", "none"} or temperature <= 0:
        raise ValueError("Use constraint=trie|none and a positive temperature")
    if completions.ndim != 2 or completions.shape[1] != index.code_length + 1:
        raise ValueError("Completions must contain a fixed-length SID followed by EOS")
    if not completions[:, -1].eq(index.eos_id).all():
        raise ValueError("Completions must end with the deterministic EOS")
    config = getattr(model, "module", model).config
    if (completions < 0).any() or (completions >= config.vocab_size).any():
        raise ValueError("Completion token outside model vocabulary")
    outputs = model(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        labels=completions.contiguous(),
        use_cache=False,
        return_dict=True,
    )
    logits = outputs.logits[:, :index.code_length].float() / temperature
    if constraint == "none":
        selected = logits.log_softmax(-1).gather(-1, completions[:, :-1, None]).squeeze(-1)
    else:
        nodes = completions.new_zeros(len(completions))
        selected = []
        for depth, (tokens, children, valid) in enumerate(trie_tables(index, logits.device)):
            candidates, legal = tokens[nodes], valid[nodes]
            matches = candidates.eq(completions[:, depth, None]) & legal
            if not matches.any(-1).all():
                raise ValueError("Rollout contains a token outside the semantic index")
            positions = matches.long().argmax(-1, keepdim=True)
            scores = logits[:, depth].gather(1, candidates).masked_fill(~legal, -torch.inf)
            selected.append(scores.log_softmax(-1).gather(1, positions).squeeze(1))
            nodes = children[nodes].gather(1, positions).squeeze(1)
        selected = torch.stack(selected, dim=-1)
    # EOS is a deterministic boundary in both modes, so its log probability and gradient are zero.
    selected = torch.cat((selected, selected.new_zeros(len(completions), 1)), dim=-1)
    mask = torch.ones_like(completions, dtype=torch.bool)
    mask[:, -1] = False
    return selected, mask


def decode_candidates(tokens, index, batch_size, count):
    ids = [index.decode(seq) for seq in tokens.tolist()]
    return torch.tensor(ids, device=tokens.device, dtype=torch.long).view(batch_size, count)
