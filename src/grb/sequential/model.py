from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from grb.outputs import read_json, write_json
from grb.config import SequentialConfig, resolve_sequential_defaults
from grb.data.io import save_embeddings
from grb.data.sequences import HISTORY_PROTOCOL

from .sasrec import SASRec


class HSTUEncoder(nn.Module):
    def __init__(self, num_items, max_history, cfg):
        super().__init__()
        from .hstu.components import (
            L2NormEmbeddingPostprocessor,
            LearnablePositionalEmbeddingInputFeaturesPreprocessor,
            LocalEmbeddingModule,
        )
        from .hstu.core import HSTU
        from .hstu.similarity import DotProductSimilarity

        embeddings = LocalEmbeddingModule(num_items, cfg.hidden_dim, pad_token_id=0)
        self.encoder = HSTU(
            max_sequence_len=max_history,
            max_output_len=cfg.max_output_len,
            embedding_dim=cfg.hidden_dim,
            num_blocks=cfg.num_layers,
            num_heads=cfg.num_heads,
            linear_dim=cfg.linear_dim,
            attention_dim=cfg.attention_dim,
            normalization="rel_bias",
            linear_config="uvqk",
            linear_activation="silu",
            linear_dropout_rate=cfg.dropout,
            attn_dropout_rate=cfg.dropout,
            embedding_module=embeddings,
            similarity_module=DotProductSimilarity(),
            input_features_preproc_module=LearnablePositionalEmbeddingInputFeaturesPreprocessor(
                max_history + cfg.max_output_len, cfg.hidden_dim, cfg.dropout
            ),
            output_postproc_module=L2NormEmbeddingPostprocessor(cfg.hidden_dim, 1e-6),
            enable_relative_attention_bias=True,
            verbose=False,
            normalization_length=max_history,
        )
        self.relative_time_bias = cfg.relative_time_bias

    @property
    def item_embeddings(self):
        return self.encoder._embedding_module._item_emb

    def forward(self, input_ids, attention_mask, timestamps=None, return_sequence=False):
        lengths = attention_mask.sum(-1)
        if timestamps is None or not self.relative_time_bias:
            timestamps = torch.zeros_like(input_ids)
        output = self.encoder(
            past_lengths=lengths,
            past_ids=input_ids,
            past_embeddings=self.item_embeddings(input_ids),
            past_payloads={"timestamps": timestamps},
        )
        if return_sequence:
            return output
        return output[torch.arange(len(output), device=output.device), lengths - 1]


class SequentialRecommender(nn.Module):
    def __init__(self, item_ids, max_history, cfg):
        super().__init__()
        cfg = resolve_sequential_defaults(cfg)
        self.item_ids, self.max_history, self.config = list(item_ids), max_history, cfg
        self.encoder = (SASRec if cfg.name == "sasrec" else HSTUEncoder)(len(item_ids), max_history, cfg)

    def forward(self, input_ids, attention_mask, timestamps=None, return_sequence=False):
        return self.encoder(input_ids, attention_mask, timestamps, return_sequence=return_sequence)

    def scores(self, hidden):
        return (hidden @ self.encoder.item_embeddings.weight.T / self.config.temperature).index_fill(
            1, torch.tensor([0], device=hidden.device), -torch.inf
        )

    def loss(self, hidden, targets, history):
        if targets.ndim == 2:
            valid = targets.ne(-100)
            history = history[:, None, :].expand(-1, targets.shape[1], -1)[valid]
            hidden, targets = hidden[valid], targets[valid]
        if self.config.loss == "full_softmax":
            logits = hidden @ self.encoder.item_embeddings.weight.T / self.config.temperature
            return F.cross_entropy(logits, targets)
        probabilities = torch.ones(len(targets), len(self.item_ids) + 1, device=hidden.device)
        probabilities[:, 0] = 0
        probabilities.scatter_(1, history, 0)
        probabilities.scatter_(1, targets[:, None], 0)
        if (probabilities.sum(-1) == 0).any():
            raise ValueError("No unseen negative items remain; use full_softmax or a larger catalog")
        negatives = torch.multinomial(probabilities, self.config.num_negatives, replacement=True)
        candidates = torch.cat([targets[:, None], negatives], -1)
        logits = (
            torch.einsum("bd,bkd->bk", hidden, self.encoder.item_embeddings(candidates))
            / self.config.temperature
        )
        if self.config.loss == "bce":
            labels = torch.zeros_like(logits)
            labels[:, 0] = 1
            return F.binary_cross_entropy_with_logits(logits, labels)
        # Correct for each row's uniform negative proposal over eligible items.
        correction = (self.config.num_negatives / probabilities.sum(-1)).log()
        logits = torch.cat([logits[:, :1], logits[:, 1:] - correction[:, None]], -1)
        return F.cross_entropy(logits, torch.zeros(len(targets), dtype=torch.long, device=hidden.device))

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path / "model.pt")
        write_json(
            path / "sequential.json",
            {
                "format_version": 2,
                "history_protocol": HISTORY_PROTOCOL,
                "item_ids": self.item_ids,
                "max_history": self.max_history,
                "config": asdict(self.config),
            },
        )
        save_embeddings(
            path / "item_embeddings.npz",
            self.item_ids,
            self.encoder.item_embeddings.weight.detach().cpu().numpy()[1:],
        )

    @classmethod
    def load(cls, path, item_ids, expected_config=None, max_history=None):
        path = Path(path)
        metadata_path = path / "sequential.json"
        if not metadata_path.exists():
            metadata_path = path / "baseline.json"
        metadata = read_json(metadata_path)
        if metadata.get("history_protocol") != HISTORY_PROTOCOL:
            raise ValueError(
                "Sequential checkpoint uses a different history protocol; "
                "retrain with the shared GR history protocol"
            )
        if metadata["item_ids"] != list(item_ids):
            raise ValueError("Sequential recommendation checkpoint catalog differs from evaluation catalog")
        saved_config = dict(metadata["config"])
        saved_config.setdefault("max_output_len", 0)
        cfg = resolve_sequential_defaults(SequentialConfig(**saved_config))
        if expected_config is not None:
            expected = asdict(resolve_sequential_defaults(expected_config))
            for name, value in asdict(cfg).items():
                if value != expected[name]:
                    raise ValueError(f"Sequential checkpoint differs from sequential.{name}")
        if max_history is not None and max_history != metadata["max_history"]:
            raise ValueError("Sequential checkpoint differs from data.max_history")
        model = cls(item_ids, metadata["max_history"], cfg)
        model.load_state_dict(torch.load(path / "model.pt", map_location="cpu", weights_only=True))
        return model
