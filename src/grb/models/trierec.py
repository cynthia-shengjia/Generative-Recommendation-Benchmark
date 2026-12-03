"""TrieRec backbone with tree-aware embeddings and tree-relation attention.

Retain upstream T5 attention, blocks, stacks and KV-cache implementation. Scoped
contexts only carry integer geometry into first-layer attention; no forward graph
or request state is retained on the model.
"""

import copy
from contextvars import ContextVar
from dataclasses import dataclass

import torch
from torch import nn
from transformers.models.t5.modeling_t5 import T5Attention, T5Stack

from .t5 import RecommendationT5


@dataclass(frozen=True)
class Paths:
    tokens: torch.Tensor
    depths: torch.Tensor
    valid: torch.Tensor

    def queries(self, start):
        return Paths(self.tokens[:, start:], self.depths[:, start:], self.valid[:, start:])


# Generation and direct encoder calls use separate scopes. ContextVar is per execution
# context (unlike mutable module attributes), and each scope is reset in a finally block.
_SOURCE = ContextVar("trierec_source", default=None)
_HISTORY = ContextVar("trierec_history", default=None)
_RELATIONS = ContextVar("trierec_relations", default=None)


def semantic_mask(ids, attention_mask, use_user_tokens=False):
    valid = ids.ne(0) if attention_mask is None else attention_mask.bool()
    if valid.shape != ids.shape:
        raise ValueError("TrieRec requires a 2D attention mask matching source token IDs")
    if use_user_tokens:
        valid = valid & valid.long().cumsum(-1).ne(1)
    return valid


def encoder_paths(ids, code_length, attention_mask=None, use_user_tokens=False):
    valid = semantic_mask(ids, attention_mask, use_user_tokens)
    lengths = valid.sum(-1)
    if lengths.remainder(code_length).any() or (lengths == 0).any():
        raise ValueError("TrieRec encoder histories must contain complete semantic item codes")
    if (ids[valid] < 2).any():
        raise ValueError("Encoder item codes cannot contain padding or EOS")
    items = ids[valid].reshape(-1, code_length)
    lower = torch.ones(code_length, code_length, device=ids.device, dtype=torch.bool).tril()
    paths = ids.new_zeros(*ids.shape, code_length)
    paths[valid] = (items[:, None, :] * lower).reshape(-1, code_length)
    depths = (valid.long().cumsum(-1) - 1).remainder(code_length).add(1).masked_fill(~valid, 0)
    return Paths(paths, depths, valid)


def decoder_paths(ids, code_length):
    """Position zero is the root; position j represents the observed j-token prefix."""
    if ids.shape[1] > code_length + 1 or not ids[:, 0].eq(0).all():
        raise ValueError("TrieRec decoder needs BOS followed by at most one complete item code")
    batch, length = ids.shape
    paths = ids.new_zeros(batch, length, code_length)
    if length > 1:
        observed = ids[:, 1:]
        positions = torch.arange(length, device=ids.device)
        lower = torch.arange(length - 1, device=ids.device)[None, :] < positions[:, None]
        paths[:, :, : length - 1] = observed[:, None, :] * lower
    valid = torch.cat(
        [
            torch.ones(batch, 1, dtype=torch.bool, device=ids.device),
            ids[:, 1:].ge(2).long().cumprod(-1).bool(),
        ],
        -1,
    )
    depths = torch.arange(length, device=ids.device)[None, :].expand(batch, -1).masked_fill(~valid, 0)
    paths = paths.masked_fill(~valid[:, :, None], 0)
    return Paths(paths, depths, valid)


def relation_indices(query, key, code_length):
    """Joint (LCA depth, up distance, down distance); exclude the virtual BOS/root."""
    shape = (query.tokens.shape[0], query.tokens.shape[1], key.tokens.shape[1])
    shared = torch.ones(shape, dtype=torch.bool, device=query.tokens.device)
    lca = torch.zeros(shape, dtype=torch.long, device=query.tokens.device)
    # Avoid materializing a [batch, query, key, depth] comparison tensor.
    for depth in range(code_length):
        q = query.tokens[:, :, depth, None]
        k = key.tokens[:, None, :, depth]
        shared = shared & q.eq(k) & q.ne(0)
        lca += shared.long()
    up = (query.depths[:, :, None] - lca).clamp_min(0)
    down = (key.depths[:, None, :] - lca).clamp_min(0)
    buckets = code_length + 1
    indices = (lca * buckets + up) * buckets + down
    valid = query.valid[:, :, None] & key.valid[:, None, :]
    return indices, valid


class TAE(nn.Module):
    """Encoder-only residual aggregation of the tokens belonging to one observed item."""

    def __init__(self, config):
        super().__init__()
        self.code_length = config.trierec_code_length
        width = self.code_length * config.d_model
        self.mixer = nn.Sequential(
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Dropout(config.dropout_rate),
            nn.Linear(2 * width, width),
        )
        self.dropout = nn.Dropout(config.dropout_rate)
        self.norm = nn.LayerNorm(width, eps=config.layer_norm_epsilon)
        self.gate = nn.Linear(width, width)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, embeddings, valid):
        if valid.sum(-1).remainder(self.code_length).any():
            raise ValueError("TAE cannot aggregate partial item codes")
        items = embeddings[valid].reshape(-1, self.code_length * embeddings.shape[-1])
        residual = self.gate(self.norm(self.dropout(self.mixer(items))))
        updates = torch.zeros_like(embeddings)
        updates[valid] = residual.reshape(-1, embeddings.shape[-1]).to(embeddings.dtype)
        return embeddings + updates


class TREAttention(T5Attention):
    """Add learned tree-relation bias before upstream T5 shares first-layer position bias."""

    def __init__(self, config, has_relative_attention_bias, relation):
        super().__init__(config, has_relative_attention_bias=has_relative_attention_bias, layer_idx=0)
        self.relation = relation
        self.tre = nn.Embedding((config.trierec_code_length + 1) ** 3, config.num_heads)
        nn.init.zeros_(self.tre.weight)

    def forward(self, hidden_states, mask=None, key_value_states=None, position_bias=None, **kwargs):
        if position_bias is None:
            relations = _RELATIONS.get()
            if relations is None or self.relation not in relations:
                raise RuntimeError("TRE attention was called without its structural context")
            indices, valid = relations[self.relation]
            extra = (self.tre(indices) * valid[..., None]).permute(0, 3, 1, 2).to(hidden_states.dtype)
            mask = extra if mask is None else mask + extra
        return super().forward(
            hidden_states, mask=mask, key_value_states=key_value_states, position_bias=position_bias, **kwargs
        )


class TrieRecStack(T5Stack):
    def __init__(self, config, embed_tokens):
        super().__init__(config, embed_tokens)
        self.code_length = config.trierec_code_length
        self.tae = TAE(config) if config.trierec_tae and not self.is_decoder else None
        if config.trierec_tre:
            self.block[0].layer[0].SelfAttention = TREAttention(config, True, "self")
            if self.is_decoder and config.trierec_tre_cross_attention:
                self.block[0].layer[1].EncDecAttention = TREAttention(config, False, "cross")

    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, **kwargs):
        if self.gradient_checkpointing and self.training:
            raise NotImplementedError("TrieRec structural contexts do not support gradient checkpointing")
        relations = {}
        if not self.is_decoder:
            ids = input_ids if input_ids is not None else _SOURCE.get()
            if ids is None:
                raise ValueError(
                    "TrieRec requires source token IDs, including when inputs_embeds are supplied"
                )
            paths = encoder_paths(ids, self.code_length, attention_mask, self.config.use_user_tokens)
            if self.config.trierec_tre:
                relations["self"] = relation_indices(paths, paths, self.code_length)
            if self.tae is not None:
                inputs_embeds = self.embed_tokens(ids) if inputs_embeds is None else inputs_embeds
                inputs_embeds = self.tae(inputs_embeds, paths.valid)
                input_ids = None
        elif self.config.trierec_tre:
            history = _HISTORY.get()
            cache = kwargs.get("past_key_values")
            past_length = cache.get_seq_length() if cache is not None else 0
            if history is None:
                if past_length:
                    raise ValueError(
                        "Cached TrieRec decoding requires decoder_history_ids (generate supplies them)"
                    )
                history = input_ids
            if history is None:
                raise ValueError("TrieRec requires decoder token IDs to calculate TRE")
            all_paths = decoder_paths(history, self.code_length)
            query_length = input_ids.shape[1] if input_ids is not None else inputs_embeds.shape[1]
            if history.shape[1] != past_length + query_length:
                raise ValueError("Decoder history length is inconsistent with the KV cache")
            queries = all_paths.queries(history.shape[1] - query_length)
            relations["self"] = relation_indices(queries, all_paths, self.code_length)
            if self.config.trierec_tre_cross_attention:
                source = _SOURCE.get()
                if source is None:
                    raise ValueError("Cross-attention TRE requires encoder_input_ids")
                source_paths = encoder_paths(
                    source,
                    self.code_length,
                    kwargs.get("encoder_attention_mask"),
                    self.config.use_user_tokens,
                )
                relations["cross"] = relation_indices(queries, source_paths, self.code_length)
        token = _RELATIONS.set(relations)
        try:
            return super().forward(
                input_ids=input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds, **kwargs
            )
        finally:
            _RELATIONS.reset(token)


class TrieRecT5(RecommendationT5):
    def __init__(self, config):
        if getattr(config, "trierec_code_length", 0) < 1:
            raise ValueError("TrieRec requires the semantic index code length in its configuration")
        super().__init__(config)
        encoder_config = copy.deepcopy(config)
        encoder_config.is_decoder, encoder_config.use_cache, encoder_config.tie_encoder_decoder = (
            False,
            False,
            False,
        )
        decoder_config = copy.deepcopy(config)
        decoder_config.is_decoder, decoder_config.tie_encoder_decoder = True, False
        decoder_config.num_layers = config.num_decoder_layers
        self.encoder = TrieRecStack(encoder_config, self.shared)
        self.decoder = TrieRecStack(decoder_config, self.shared)
        self.post_init()
        # Preserve neutral residual initialization, including from_pretrained low-memory construction.
        for module in self.modules():
            if isinstance(module, TREAttention):
                nn.init.zeros_(module.tre.weight)
            elif isinstance(module, TAE):
                nn.init.zeros_(module.gate.weight)
                nn.init.zeros_(module.gate.bias)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        labels=None,
        encoder_input_ids=None,
        decoder_history_ids=None,
        **kwargs,
    ):
        source = encoder_input_ids if encoder_input_ids is not None else input_ids
        source_token = _SOURCE.set(source)
        history_token = _HISTORY.set(decoder_history_ids)
        try:
            return super().forward(
                input_ids=input_ids, attention_mask=attention_mask, labels=labels, **kwargs
            )
        finally:
            _HISTORY.reset(history_token)
            _SOURCE.reset(source_token)

    def _prepare_encoder_decoder_kwargs_for_generation(
        self, inputs_tensor, model_kwargs, model_input_name, generation_config
    ):
        if model_input_name not in (None, "input_ids"):
            raise ValueError("TrieRec generation requires input_ids, not only inputs_embeds")
        prepared = super()._prepare_encoder_decoder_kwargs_for_generation(
            inputs_tensor, model_kwargs, model_input_name, generation_config
        )
        prepared["encoder_input_ids"] = inputs_tensor
        return prepared

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        prepared = super().prepare_inputs_for_generation(input_ids, **kwargs)
        prepared["decoder_history_ids"] = input_ids
        return prepared

    def gradient_checkpointing_enable(self, *args, **kwargs):
        raise NotImplementedError(
            "TrieRec does not support gradient checkpointing; reduce batch size instead"
        )
