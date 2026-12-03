"""SASRec's causal attention and pointwise feed-forward encoder."""

import math

import torch
from torch import nn


class SASRec(nn.Module):
    def __init__(self, num_items, max_history, cfg):
        super().__init__()
        if cfg.hidden_dim % cfg.num_heads:
            raise ValueError("SASRec hidden_dim must be divisible by num_heads")
        self.item_embeddings = nn.Embedding(num_items + 1, cfg.hidden_dim, padding_idx=0)
        self.positions = nn.Embedding(max_history, cfg.hidden_dim)
        self.dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "attention_norm": nn.LayerNorm(cfg.hidden_dim, eps=1e-8),
                        "attention": nn.MultiheadAttention(
                            cfg.hidden_dim, cfg.num_heads, dropout=cfg.dropout, batch_first=True
                        ),
                        "ff_norm": nn.LayerNorm(cfg.hidden_dim, eps=1e-8),
                        "ff": nn.Sequential(
                            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
                            nn.Dropout(cfg.dropout),
                            nn.ReLU(),
                            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
                            nn.Dropout(cfg.dropout),
                        ),
                    }
                )
                for _ in range(cfg.num_layers)
            ]
        )
        self.output_norm = nn.LayerNorm(cfg.hidden_dim, eps=1e-8)
        nn.init.normal_(self.item_embeddings.weight, std=0.02)
        nn.init.normal_(self.positions.weight, std=0.02)
        with torch.no_grad():
            self.item_embeddings.weight[0].zero_()
        for block in self.blocks:
            nn.init.normal_(block["attention"].out_proj.weight, std=0.02)
            nn.init.zeros_(block["attention"].out_proj.bias)

    def forward(self, input_ids, attention_mask, timestamps=None, return_sequence=False):
        valid = attention_mask.bool()
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        hidden = self.item_embeddings(input_ids) * math.sqrt(self.item_embeddings.embedding_dim)
        hidden = self.dropout(hidden + self.positions(positions)) * valid.unsqueeze(-1)
        causal_mask = torch.ones(
            input_ids.shape[1], input_ids.shape[1], device=input_ids.device, dtype=torch.bool
        ).triu(1)
        for block in self.blocks:
            query = block["attention_norm"](hidden)
            attended, _ = block["attention"](
                query, hidden, hidden, attn_mask=causal_mask, need_weights=False
            )
            hidden = block["ff_norm"](query + attended)
            hidden = (hidden + block["ff"](hidden)) * valid.unsqueeze(-1)
        hidden = self.output_norm(hidden) * valid.unsqueeze(-1)
        if return_sequence:
            return hidden
        last = positions.expand_as(input_ids).masked_fill(~valid, -1).max(-1).values
        return hidden[torch.arange(len(hidden), device=hidden.device), last]
