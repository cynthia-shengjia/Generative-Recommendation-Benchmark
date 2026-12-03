from dataclasses import asdict
from pathlib import Path

from grb.outputs import digest, file_digest, write_json
from grb.data.collators import GenerativeCollator, SequentialCollator
from grb.data.io import Catalog, load_sequences
from grb.data.sequences import HISTORY_PROTOCOL, SequenceDataset, make_loader
from grb.models import create_model, load_model, validate_training_backbone
from grb.sequential.model import SequentialRecommender
from grb.tokenization.index import SemanticIndex

from .engine import fit_supervised
from .evaluation import evaluate


def training_signature(cfg, stage, extra=None):
    config = asdict(cfg)
    # Keep existing resume signatures when the resolved file paths are unchanged.
    config["artifacts"] = config.pop("outputs")
    config["artifacts"].pop("root")
    config["artifacts"]["index"] = config.pop("mapping")
    if stage == "sequential":
        config["history_protocol"] = HISTORY_PROTOCOL
    # Keep existing checkpoint signatures stable while public names use sequential recommendation.
    config["baseline"] = config.pop("sequential")
    stage = "baseline" if stage == "sequential" else stage
    # Adding an unused backbone option must not invalidate existing TIGER/LETTER resume signatures.
    if cfg.model.name != "trierec":
        config["model"].pop("trierec", None)
    config["train"].pop("max_steps")
    for name in ("output_dir", "resume"):
        config["artifacts"].pop(name)
    checkpoint_hash = None
    if cfg.outputs.checkpoint:
        directory = Path(cfg.outputs.checkpoint)
        weights = directory / ("model.pt" if stage == "baseline" else "model.safetensors")
        checkpoint_hash = file_digest(weights)
    return digest(
        {
            "stage": stage,
            "batch_size_scope": "global",
            "config": config,
            "interactions": file_digest(cfg.data.interactions),
            "items": file_digest(cfg.data.items),
            "checkpoint": checkpoint_hash,
            "extra": extra,
        }
    )


def recommendation_data(cfg, accelerator, sequential=False, training=True):
    catalog = Catalog.load(cfg.data.items)
    sequences = load_sequences(cfg.data.interactions, catalog)
    index = None if sequential else SemanticIndex.load(cfg.mapping)
    if index and index.item_ids != catalog.item_ids:
        raise ValueError("Semantic index and data catalog order differ")
    collate = (
        SequentialCollator(cfg.data.max_history, "left" if cfg.sequential.name == "sasrec" else "right")
        if sequential else GenerativeCollator(index, cfg.model.use_user_tokens)
    )
    splits = ("train", "valid", "test") if training else ("valid", "test")
    datasets = {
        split: SequenceDataset(sequences, split, cfg.data.max_history) for split in splits
    }
    train = (
        make_loader(datasets["train"], collate, cfg, True, accelerator.num_processes)
        if training else None
    )
    valid = accelerator.prepare(make_loader(datasets["valid"], collate, cfg, False))
    test = accelerator.prepare(make_loader(datasets["test"], collate, cfg, False))
    return catalog, index, train, valid, test


def train_recommender(cfg, accelerator, sequential=False):
    catalog, index, train, valid, test = recommendation_data(cfg, accelerator, sequential)
    if sequential:
        model = (
            SequentialRecommender.load(
                cfg.outputs.checkpoint, catalog.item_ids, cfg.sequential, cfg.data.max_history
            )
            if cfg.outputs.checkpoint
            else SequentialRecommender(catalog.item_ids, cfg.data.max_history, cfg.sequential)
        )
    else:
        model = (
            load_model(cfg.outputs.checkpoint, index)
            if cfg.outputs.checkpoint
            else create_model(cfg, index)
        )
        validate_training_backbone(cfg, model)
        if getattr(model.config, "use_user_tokens", False) != cfg.model.use_user_tokens:
            raise ValueError("Pretraining user-token setting must match the input checkpoint")

    def loss_fn(wrapped, batch):
        if sequential:
            full_sequence = cfg.sequential.name == "hstu"
            hidden = wrapped(
                batch["input_ids"], batch["attention_mask"], batch["timestamps"],
                return_sequence=full_sequence,
            )
            return accelerator.unwrap_model(wrapped).loss(
                hidden, batch["sequence_labels"] if full_sequence else batch["target_item_ids"],
                batch["history_item_ids"],
            )
        return wrapped(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            use_cache=False,
        ).loss

    def save(model, path):
        if sequential:
            model.save(path)
        else:
            model.save_pretrained(path)
            index.save(path / "mapping.json")

    signature = training_signature(
        cfg, "sequential" if sequential else "pretrain", index.fingerprint if index else None
    )
    model, state = fit_supervised(
        model,
        train,
        cfg,
        accelerator,
        loss_fn,
        lambda m: evaluate(m, valid, cfg, accelerator, index),
        save,
        signature,
        loss_weight_fn=(lambda b: b["sequence_labels"].ne(-100).sum())
        if sequential and cfg.sequential.name == "hstu" else None,
    )
    best = Path(cfg.outputs.output_dir) / "best"
    if not best.exists():
        best = Path(cfg.outputs.output_dir) / "last"
    model = (
        SequentialRecommender.load(best, catalog.item_ids) if sequential else load_model(best, index)
    ).to(accelerator.device)
    metrics = evaluate(model, test, cfg, accelerator, index)
    if accelerator.is_main_process:
        write_json(Path(cfg.outputs.output_dir) / "test_metrics.json", metrics)
        write_json(
            Path(cfg.outputs.output_dir) / "selection.json",
            {"checkpoint": best.name, "validated": state.best_score is not None, "metric": cfg.train.metric},
        )
    return metrics
