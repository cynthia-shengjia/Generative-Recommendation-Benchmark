"""One Accelerate runtime per stage; no second Trainer-owned device context."""

import json
import logging
import os
from dataclasses import asdict
from pathlib import Path

import torch
from accelerate import Accelerator
from accelerate.utils import set_seed

from .outputs import write_json
from .config import Config, local_train_batch_size, resolve_defaults, resolve_output_paths


def start_runtime(cfg: Config, stage: str) -> Accelerator:
    resolve_defaults(cfg, stage)
    resolve_output_paths(cfg, stage)
    device = cfg.runtime.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    os.environ["ACCELERATE_USE_CPU"] = str(device == "cpu").lower()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(cfg.runtime.threads)
    accelerator = Accelerator(
        cpu=device == "cpu",
        mixed_precision=cfg.runtime.mixed_precision,
        gradient_accumulation_steps=cfg.train.gradient_accumulation_steps,
    )
    if accelerator.device.type != device:
        raise RuntimeError(f"Requested {device}, Accelerate selected {accelerator.device}")
    training = stage in {"pretrain", "sequential", "rl"} or (
        stage == "tokenize" and cfg.tokenizer.method != "rqkmeans"
    )
    if stage == "rl" and cfg.train.gradient_accumulation_steps != 1:
        raise ValueError(
            "For RL set gradient_accumulation_steps=1 and use rl.mini_batch_size to accumulate a rollout"
        )
    local_batch = local_train_batch_size(cfg, accelerator.num_processes) if training else None
    set_seed(cfg.runtime.seed)
    output = Path(cfg.outputs.output_dir)
    if stage in {"tokenize", "pretrain", "rl", "sequential"} and not cfg.outputs.resume:
        if (output / "state/progress.json").exists() or (output / "codebooks.npz").exists():
            raise FileExistsError(
                f"Training output already exists: {output}. Choose a new output directory or use --resume."
            )
    if cfg.outputs.resume and Path(cfg.outputs.resume).resolve() != (output / "state").resolve():
        raise ValueError("Resume into the original output directory to preserve best checkpoints and history")
    if accelerator.is_main_process:
        output.mkdir(parents=True, exist_ok=True)
        if not cfg.outputs.resume:
            write_json(output / "config.json", asdict(cfg))
    accelerator.wait_for_everyone()
    handlers = [logging.StreamHandler()]
    if accelerator.is_main_process:
        handlers.append(logging.FileHandler(output / f"{stage}.log"))
    logging.basicConfig(
        level=logging.INFO if accelerator.is_main_process else logging.WARNING,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=handlers,
        force=True,
    )
    logging.info("stage=%s device=%s processes=%d", stage, accelerator.device, accelerator.num_processes)
    if training:
        logging.info(
            "global_batch_size=%d per_process_micro_batch_size=%d gradient_accumulation_steps=%d",
            cfg.train.batch_size, local_batch, cfg.train.gradient_accumulation_steps,
        )
    return accelerator


def log_metrics(accelerator: Accelerator, output: str | Path, values: dict) -> None:
    if accelerator.is_main_process:
        logging.info("%s", values)
        with (Path(output) / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(values, allow_nan=False) + "\n")


def require_finite(value: torch.Tensor, description: str) -> None:
    if not torch.isfinite(value).all():
        raise FloatingPointError(f"Non-finite {description}")
