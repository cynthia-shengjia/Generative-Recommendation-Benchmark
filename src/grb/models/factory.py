"""Peer backbones with explicit checkpoint dispatch and a shared semantic-index contract."""

from pathlib import Path

from transformers import T5Config

from .t5 import RecommendationT5
from .trierec import TrieRecT5

BACKBONES = {"tiger": RecommendationT5, "letter": RecommendationT5, "trierec": TrieRecT5}


def create_model(cfg, index):
    mc = cfg.model
    if mc.name not in BACKBONES:
        raise ValueError(f"Unsupported backbone: {mc.name}")
    config = T5Config(
        vocab_size=index.vocab_size(mc.use_user_tokens),
        d_model=mc.d_model,
        d_ff=mc.d_ff,
        d_kv=mc.d_kv,
        num_layers=mc.num_layers,
        num_decoder_layers=mc.num_decoder_layers,
        num_heads=mc.num_heads,
        dropout_rate=mc.dropout,
        pad_token_id=index.pad_id,
        eos_token_id=index.eos_id,
        decoder_start_token_id=index.pad_id,
        tie_word_embeddings=True,
    )
    config.recommendation_temperature = mc.temperature if mc.name in {"letter", "trierec"} else 1.0
    config.recommendation_model = mc.name
    config.semantic_index_fingerprint = index.fingerprint
    config.use_user_tokens = mc.use_user_tokens
    if mc.name == "trierec":
        config.trierec_code_length = index.code_length
        config.trierec_tae = mc.trierec.tae
        config.trierec_tre = mc.trierec.tre
        config.trierec_tre_cross_attention = mc.trierec.tre_cross_attention
        config.trierec_source_commit = "c1a5773d02f7b623ddb0e719a8c2448d6893d0ec"
    return BACKBONES[mc.name](config)


def load_model(path, index):
    path = Path(path)
    config = T5Config.from_pretrained(path)
    name = getattr(config, "recommendation_model", "tiger")
    if name not in BACKBONES:
        raise ValueError(f"Checkpoint has an unsupported backbone: {name}")
    if getattr(config, "semantic_index_fingerprint", None) != index.fingerprint:
        raise ValueError("Checkpoint and semantic index differ; do not silently change token IDs")
    if config.vocab_size != index.vocab_size(getattr(config, "use_user_tokens", False)):
        raise ValueError("Checkpoint vocabulary does not match the semantic index")
    if name == "trierec" and getattr(config, "trierec_code_length", None) != index.code_length:
        raise ValueError("TrieRec checkpoint depth does not match the semantic index")
    return BACKBONES[name].from_pretrained(path, config=config)


def validate_training_backbone(cfg, model):
    name = getattr(model.config, "recommendation_model", "tiger")
    if name != cfg.model.name:
        raise ValueError(f"Checkpoint backbone {name!r} differs from model.name={cfg.model.name!r}")
    if name == "trierec":
        for field in ("tae", "tre", "tre_cross_attention"):
            if getattr(model.config, f"trierec_{field}") != getattr(cfg.model.trierec, field):
                raise ValueError(
                    f"model.trierec.{field} differs from checkpoint architecture; use matching settings"
                )
    if name in {"letter", "trierec"} and model.config.recommendation_temperature != cfg.model.temperature:
        raise ValueError("model.temperature differs from the checkpoint")
