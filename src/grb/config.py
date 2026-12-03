"""Typed configuration, with paths resolved relative to the configuration file."""

from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Optional

from omegaconf import OmegaConf


@dataclass
class DataConfig:
    items: str = "data/Beauty/item2title.pkl"
    interactions: str = "data/Beauty/user2item.pkl"
    max_history: int = 20


@dataclass
class RuntimeConfig:
    device: str = "auto"
    seed: int = 42
    mixed_precision: str = "no"
    num_workers: int = 0
    threads: int = 2


@dataclass
class OutputsConfig:
    root: str = "outputs"
    embeddings: Optional[str] = None
    checkpoint: Optional[str] = None
    cf_embeddings: Optional[str] = None
    output_dir: Optional[str] = None
    resume: Optional[str] = None


@dataclass
class EmbeddingConfig:
    model: str = "sentence-transformers/sentence-t5-base"
    revision: Optional[str] = None
    batch_size: int = 64
    max_length: int = 256
    include_description: bool = False


@dataclass
class TokenizerConfig:
    method: str = "tiger_rqvae"
    sid_length: int = 4
    codebook_size: int = 256
    latent_dim: int = 32
    hidden_dims: list[int] = field(default_factory=lambda: [512, 256, 128])
    commitment_beta: float = 0.25
    quant_weight: float = 0.25
    diversity_weight: float = 1e-4
    cf_weight: float = 0.02
    diversity_clusters: int = 10
    kmeans_iterations: Optional[int] = None
    dropout: float = 0.0
    loss: str = "mse"
    sinkhorn_epsilon: float = 0.003
    sinkhorn_iterations: int = 100
    collision_resolve_rounds: int = 20
    collision_policy: str = "append"

    @property
    def levels(self) -> int:
        """Learned RQ levels, excluding the optional collision suffix."""
        return self.sid_length - int(self.collision_policy == "append")


@dataclass
class TrieRecConfig:
    tae: bool = True
    tre: bool = True
    tre_cross_attention: bool = False


@dataclass
class ModelConfig:
    name: str = "tiger"
    d_model: int = 128
    d_ff: int = 1024
    d_kv: int = 64
    num_layers: int = 4
    num_decoder_layers: int = 4
    num_heads: int = 6
    dropout: float = 0.1
    temperature: float = 1.0
    use_user_tokens: bool = False
    trierec: TrieRecConfig = field(default_factory=TrieRecConfig)


@dataclass
class TrainConfig:
    epochs: int = 20
    # Global examples per optimizer update; RL counts prompts before group expansion.
    batch_size: int = 32
    # Per-process inference batch size.
    eval_batch_size: int = 32
    learning_rate: float = 0.001
    weight_decay: Optional[float] = None
    gradient_accumulation_steps: int = 1
    max_grad_norm: Optional[float] = None
    max_steps: Optional[int] = None
    warmup_ratio: Optional[float] = None
    scheduler: Optional[str] = None
    evaluate_every: int = 1
    early_stopping_patience: int = 10
    metric: str = "ndcg@10"


@dataclass
class EvalConfig:
    k: list[int] = field(default_factory=lambda: [1, 5, 10])
    num_beams: int = 10
    exclude_history: bool = False
    beam_backend: str = "hf"
    constraint: str = "trie"


@dataclass
class RLConfig:
    algorithm: str = "grpo"
    generation: str = "sampling"
    beam_backend: str = "hf"
    constraint: str = "trie"
    group_size: int = 8
    inject_ground_truth: bool = False
    temperature: float = 1.0
    num_beams: int = 8
    updates_per_rollout: int = 2
    mini_batch_size: int = 16
    clip_low: Optional[float] = None
    clip_high: Optional[float] = None
    beta: Optional[float] = None
    reward: str = "match"
    ndcg_weight: float = 0.5
    advantage_epsilon: float = 1e-6
    max_sampling_batches: int = 32


@dataclass
class SequentialConfig:
    name: str = "sasrec"
    hidden_dim: Optional[int] = None
    num_layers: Optional[int] = None
    num_heads: Optional[int] = None
    dropout: Optional[float] = None
    loss: Optional[str] = None
    num_negatives: Optional[int] = None
    temperature: Optional[float] = None
    max_output_len: Optional[int] = None
    attention_dim: int = 8
    linear_dim: int = 8
    relative_time_bias: bool = True


@dataclass
class Config:
    mapping: Optional[str] = None
    data: DataConfig = field(default_factory=DataConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    outputs: OutputsConfig = field(default_factory=OutputsConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    rl: RLConfig = field(default_factory=RLConfig)
    sequential: SequentialConfig = field(default_factory=SequentialConfig)


def resolve_sequential_defaults(cfg: SequentialConfig) -> SequentialConfig:
    defaults = (
        dict(hidden_dim=32, num_layers=2, num_heads=2, dropout=0.2, max_output_len=0)
        if cfg.name == "sasrec" else
        dict(hidden_dim=64, num_layers=16, num_heads=8, dropout=0.5, max_output_len=2)
    )
    defaults.update(loss="bce", num_negatives=4, temperature=1.0)
    for name, value in defaults.items():
        if getattr(cfg, name) is None:
            setattr(cfg, name, value)
    return cfg


def resolve_defaults(cfg: Config, stage="pretrain") -> None:
    defaults = dict(weight_decay=0.01, max_grad_norm=1.0, warmup_ratio=0.05, scheduler="cosine")
    if stage == "tokenize":
        defaults.update(weight_decay=0.1, max_grad_norm=0.0, warmup_ratio=0.0)
        if cfg.tokenizer.method in {"tiger_rqvae", "letter_rqvae"}:
            defaults["scheduler"] = "constant"
    elif stage == "sequential":
        defaults.update(warmup_ratio=0.0)
    for name, value in defaults.items():
        if getattr(cfg.train, name) is None:
            setattr(cfg.train, name, value)
    resolve_sequential_defaults(cfg.sequential)
    if cfg.tokenizer.kmeans_iterations is None:
        cfg.tokenizer.kmeans_iterations = 10


def _normalize_config_names(config):
    if "artifacts" in config and config.artifacts is not None and "index" in config.artifacts:
        if "mapping" in config:
            raise ValueError("Use mapping or its legacy artifacts.index alias, not both in the same config layer")
        config["mapping"] = config.artifacts.pop("index")
    if "artifacts" in config:
        if "outputs" in config:
            raise ValueError("Use outputs or its legacy artifacts alias, not both in the same config layer")
        config["outputs"] = config.pop("artifacts")
    if "tokenizer" in config and "levels" in config.tokenizer:
        raise ValueError(
            "Use tokenizer.sid_length for the total SID length; quantizer levels are derived "
            "from collision_policy (append: sid_length-1, sk: sid_length)"
        )
    if "baseline" in config:
        if "sequential" in config:
            raise ValueError("Use sequential or its legacy baseline alias, not both in the same config layer")
        config["sequential"] = config.pop("baseline")
    return config


def resolve_output_paths(cfg: Config, stage: str, sequential=False) -> None:
    """Group generated files by stage under a shared output root."""
    root = Path(cfg.outputs.root)
    folders = {
        "embed": root / "embed",
        "tokenize": root / "tokenize" / cfg.tokenizer.method,
        "pretrain": root / "pretrain" / cfg.model.name,
        "rl": root / "rl" / cfg.model.name / cfg.rl.algorithm,
        "sequential": root / "sequential" / cfg.sequential.name,
        "evaluate": root / "evaluate" / (cfg.sequential.name if sequential else cfg.model.name),
    }
    if cfg.outputs.output_dir is None:
        cfg.outputs.output_dir = str(folders[stage])
    if cfg.outputs.embeddings is None:
        directory = Path(cfg.outputs.output_dir) if stage == "embed" else folders["embed"]
        cfg.outputs.embeddings = str(directory / "embeddings.npz")
    if cfg.mapping is None:
        directory = Path(cfg.outputs.output_dir) if stage == "tokenize" else folders["tokenize"]
        cfg.mapping = str(directory / "mapping.json")


def load_config(path: str | Path, overrides: list[str] = (), stage="pretrain", sequential=False) -> Config:
    path = Path(path).resolve()
    merged = OmegaConf.merge(
        OmegaConf.structured(Config),
        _normalize_config_names(OmegaConf.load(path)),
        _normalize_config_names(OmegaConf.from_dotlist(overrides)),
    )
    cfg = OmegaConf.to_object(merged)
    resolve_defaults(cfg, stage)
    for owner, fields in [
        (cfg, ("mapping",)),
        (cfg.data, ("items", "interactions")),
        (cfg.outputs, ("root", "embeddings", "checkpoint", "cf_embeddings", "output_dir", "resume")),
    ]:
        for name in fields:
            value = getattr(owner, name)
            if value:
                setattr(owner, name, str((path.parent / Path(value).expanduser()).resolve()))
    resolve_output_paths(cfg, stage, sequential)
    # Local encoders are explicit paths; Hub model IDs remain unchanged.
    if cfg.embedding.model.startswith((".", "/", "~")):
        cfg.embedding.model = str((path.parent / Path(cfg.embedding.model).expanduser()).resolve())
    defaults = {"grpo": (0.2, 0.2, 0.04), "gspo": (0.0003, 0.0004, 0.0), "dapo": (0.2, 0.28, 0.0)}
    if cfg.rl.algorithm not in defaults:
        raise ValueError("rl.algorithm must be grpo, gspo, or dapo")
    for name, value in zip(("clip_low", "clip_high", "beta"), defaults[cfg.rl.algorithm]):
        if getattr(cfg.rl, name) is None:
            setattr(cfg.rl, name, value)
    validate_config(cfg)
    return cfg


def validate_config(cfg: Config) -> None:
    choices = [
        (cfg.runtime.device, {"auto", "cpu", "cuda"}, "runtime.device"),
        (cfg.tokenizer.method, {"tiger_rqvae", "letter_rqvae", "rqkmeans"}, "tokenizer.method"),
        (cfg.model.name, {"tiger", "letter", "trierec"}, "model.name"),
        (cfg.sequential.name, {"sasrec", "hstu"}, "sequential.name"),
        (cfg.sequential.loss, {"full_softmax", "bce", "sampled_softmax"}, "sequential.loss"),
        (cfg.train.scheduler, {"constant", "linear", "cosine"}, "train.scheduler"),
        (cfg.tokenizer.loss, {"mse", "l1"}, "tokenizer.loss"),
        (cfg.rl.generation, {"sampling", "beam_search"}, "rl.generation"),
        (cfg.rl.beam_backend, {"hf", "flashbeam"}, "rl.beam_backend"),
        (cfg.evaluation.beam_backend, {"hf", "flashbeam"}, "evaluation.beam_backend"),
        (cfg.rl.constraint, {"trie", "none"}, "rl.constraint"),
        (cfg.evaluation.constraint, {"trie", "none"}, "evaluation.constraint"),
        (cfg.rl.reward, {"match", "ndcg"}, "rl.reward"),
        (cfg.tokenizer.collision_policy, {"append", "sk"}, "tokenizer.collision_policy"),
    ]
    for value, allowed, name in choices:
        if value not in allowed:
            raise ValueError(f"{name} must be one of {sorted(allowed)}; got {value!r}")
    if cfg.model.name == "trierec" and cfg.model.trierec.tre_cross_attention and not cfg.model.trierec.tre:
        raise ValueError("model.trierec.tre_cross_attention requires model.trierec.tre=true")
    if cfg.tokenizer.collision_policy == "append" and cfg.tokenizer.sid_length < 2:
        raise ValueError("append requires tokenizer.sid_length >= 2 (at least one RQ level plus suffix)")
    if cfg.tokenizer.collision_policy == "sk" and (
        not isfinite(cfg.tokenizer.sinkhorn_epsilon) or cfg.tokenizer.sinkhorn_epsilon <= 0
    ):
        raise ValueError("sk requires a finite positive tokenizer.sinkhorn_epsilon")
    if cfg.tokenizer.collision_resolve_rounds < 0:
        raise ValueError("tokenizer.collision_resolve_rounds must be nonnegative")
    positive = {
        "data.max_history": cfg.data.max_history,
        "train.epochs": cfg.train.epochs,
        "train.batch_size": cfg.train.batch_size,
        "train.eval_batch_size": cfg.train.eval_batch_size,
        "train.gradient_accumulation_steps": cfg.train.gradient_accumulation_steps,
        "train.evaluate_every": cfg.train.evaluate_every,
        "rl.mini_batch_size": cfg.rl.mini_batch_size,
        "rl.updates_per_rollout": cfg.rl.updates_per_rollout,
        "rl.temperature": cfg.rl.temperature,
        "model.temperature": cfg.model.temperature,
        "rl.max_sampling_batches": cfg.rl.max_sampling_batches,
        "tokenizer.sid_length": cfg.tokenizer.sid_length,
        "tokenizer.sinkhorn_iterations": cfg.tokenizer.sinkhorn_iterations,
        "tokenizer.codebook_size": cfg.tokenizer.codebook_size,
        "sequential.temperature": cfg.sequential.temperature,
        "sequential.num_negatives": cfg.sequential.num_negatives,
        "runtime.threads": cfg.runtime.threads,
        "train.learning_rate": cfg.train.learning_rate,
        "tokenizer.latent_dim": cfg.tokenizer.latent_dim,
        "rl.advantage_epsilon": cfg.rl.advantage_epsilon,
    }
    for name, value in positive.items():
        if value <= 0:
            raise ValueError(f"{name} must be positive")
    if cfg.rl.group_size < 2:
        raise ValueError("rl.group_size must be at least 2")
    if not 0 <= cfg.rl.clip_low < 1 or cfg.rl.clip_high < 0 or cfg.rl.beta < 0:
        raise ValueError("Invalid clipping bounds or KL coefficient")
    if cfg.rl.algorithm == "dapo" and cfg.rl.beta != 0:
        raise ValueError("DAPO does not use a KL penalty; set rl.beta=0")
    if cfg.train.max_steps is not None and cfg.train.max_steps < 1:
        raise ValueError("train.max_steps must be positive or null")
    if not cfg.evaluation.k or min(cfg.evaluation.k) < 1:
        raise ValueError("evaluation.k must contain positive cutoffs")
    if cfg.train.metric not in {f"{m}@{k}" for m in ("hit", "ndcg") for k in cfg.evaluation.k}:
        raise ValueError("train.metric must be present in evaluation.k")
    if cfg.evaluation.num_beams < max(cfg.evaluation.k):
        raise ValueError("evaluation.num_beams must be >= max(evaluation.k)")
    if (
        not 0 <= cfg.train.warmup_ratio < 1 or cfg.train.weight_decay < 0
        or cfg.train.max_grad_norm < 0 or cfg.runtime.num_workers < 0
    ):
        raise ValueError("Invalid warmup ratio, weight decay, or worker count")


def local_train_batch_size(cfg: Config, num_processes: int) -> int:
    divisor = num_processes * cfg.train.gradient_accumulation_steps
    if divisor < 1 or cfg.train.batch_size < 1 or cfg.train.batch_size % divisor:
        raise ValueError(
            f"Global train.batch_size ({cfg.train.batch_size}) must be divisible by "
            f"num_processes ({num_processes}) * train.gradient_accumulation_steps "
            f"({cfg.train.gradient_accumulation_steps})"
        )
    return cfg.train.batch_size // divisor
