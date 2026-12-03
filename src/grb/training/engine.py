"""Shared supervised loop and complete optimizer/RNG checkpoint state."""

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from accelerate.utils import set_seed
from accelerate.utils.operations import find_batch_size

from grb.outputs import read_json, write_json
from grb.config import resolve_defaults
from grb.runtime import log_metrics, require_finite


@dataclass
class TrainState:
    epoch: int = 0
    next_batch: int = 0
    step: int = 0
    best_score: float | None = None
    bad_evaluations: int = 0
    rollout_update: int = 0


def optimizer_and_scheduler(model, cfg, total_steps):
    resolve_defaults(cfg)
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (no_decay if parameter.ndim < 2 or name.endswith("bias") else decay).append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg.train.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg.train.learning_rate,
    )
    warmup = int(total_steps * cfg.train.warmup_ratio)

    def scale(step):
        if cfg.train.scheduler == "constant":
            return 1.0
        if warmup and step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, max(0.0, (step - warmup) / max(1, total_steps - warmup)))
        if cfg.train.scheduler == "linear":
            return 1.0 - progress
        return 0.5 * (1 + math.cos(math.pi * progress))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def save_state(accelerator, output, state, signature):
    checkpoint = Path(output) / "state"
    accelerator.save_state(str(checkpoint), safe_serialization=False)
    write_json(checkpoint / f"progress-{accelerator.process_index}.json", asdict(state))
    if accelerator.is_main_process:
        write_json(
            checkpoint / "progress.json",
            {"signature": signature, "progress": asdict(state), "world_size": accelerator.num_processes},
        )
    accelerator.wait_for_everyone()


def restore_state(accelerator, resume, signature):
    if not resume:
        return TrainState()
    metadata = read_json(Path(resume) / "progress.json")
    if metadata["signature"] != signature or metadata["world_size"] != accelerator.num_processes:
        raise ValueError("Resume requires matching data/model/training settings and process count")
    accelerator.load_state(str(resume))
    return TrainState(**read_json(Path(resume) / f"progress-{accelerator.process_index}.json"))


def fit_supervised(
    model, loader, cfg, accelerator, loss_fn, evaluate_fn, save_fn, signature, metric=None, epoch_start=None,
    loss_weight_fn=None,
):
    # Scheduler horizon depends on the intended epochs, not the optional interruption limit.
    steps_per_epoch = math.ceil(
        math.ceil(len(loader) / accelerator.num_processes) / cfg.train.gradient_accumulation_steps
    )
    micro_batch_size = loader.batch_size
    dataset_size = len(loader.dataset)
    optimizer, scheduler = optimizer_and_scheduler(model, cfg, steps_per_epoch * cfg.train.epochs)
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)
    # Accelerate pads distributed tails to equal microbatches; single-process tails stay partial.
    local_examples = len(loader) * micro_batch_size if accelerator.num_processes > 1 else dataset_size
    accelerator.register_for_checkpointing(scheduler)
    set_seed(cfg.runtime.seed, device_specific=True)
    state = restore_state(accelerator, cfg.outputs.resume, signature)
    metric = metric or cfg.train.metric
    output = Path(cfg.outputs.output_dir)
    if cfg.outputs.resume and accelerator.is_main_process:
        write_json(output / f"config-resume-{state.step}.json", asdict(cfg))
    optimizer.zero_grad()
    accumulated_weight = 0.0
    while state.epoch < cfg.train.epochs and (
        cfg.train.max_steps is None or state.step < cfg.train.max_steps
    ):
        loader.set_epoch(state.epoch)
        if epoch_start and state.next_batch == 0:
            epoch_start(accelerator.unwrap_model(model), state.epoch)
        start_batch = state.next_batch
        epoch_loss, examples = 0.0, 0
        active_loader = accelerator.skip_first_batches(loader, start_batch) if start_batch else loader
        active_loader.set_epoch(state.epoch)
        model.train()
        for offset, batch in enumerate(active_loader, start_batch):
            batch_examples = find_batch_size(batch)
            loss_weight = float(loss_weight_fn(batch)) if loss_weight_fn else batch_examples
            with accelerator.accumulate(model):
                with accelerator.autocast():
                    loss = loss_fn(model, batch)
                require_finite(loss, "training loss")
                window_start = (
                    offset // cfg.train.gradient_accumulation_steps
                ) * cfg.train.gradient_accumulation_steps
                window_examples = min(
                    cfg.train.gradient_accumulation_steps * micro_batch_size,
                    local_examples - window_start * micro_batch_size,
                )
                weight = loss_weight / (cfg.train.batch_size if loss_weight_fn else window_examples)
                accelerator.backward(loss * cfg.train.gradient_accumulation_steps * weight)
                if loss_weight_fn:
                    accumulated_weight += loss_weight
                    if accelerator.sync_gradients:
                        total_weight = accelerator.reduce(
                            torch.tensor(accumulated_weight, device=accelerator.device, dtype=torch.float64),
                            reduction="sum",
                        )
                        scale = accelerator.num_processes * cfg.train.batch_size / total_weight
                        for parameter in model.parameters():
                            if parameter.grad is not None:
                                parameter.grad.mul_(scale)
                        accumulated_weight = 0.0
                if accelerator.sync_gradients and cfg.train.max_grad_norm:
                    norm = accelerator.clip_grad_norm_(model.parameters(), cfg.train.max_grad_norm)
                    require_finite(norm, "gradient norm")
                optimizer.step()
                if accelerator.sync_gradients:
                    scheduler.step()
                    state.step += 1
                optimizer.zero_grad()
            epoch_loss += float(loss.detach()) * loss_weight
            examples += loss_weight
            state.next_batch = offset + 1
            if cfg.train.max_steps is not None and state.step >= cfg.train.max_steps:
                break
        completed_epoch = state.next_batch >= len(loader)
        if completed_epoch:
            state.epoch += 1
            state.next_batch = 0
        should_evaluate = (
            completed_epoch and state.epoch % cfg.train.evaluate_every == 0
        ) or state.epoch == cfg.train.epochs
        totals = accelerator.reduce(
            torch.tensor([epoch_loss, examples], device=accelerator.device), reduction="sum"
        )
        values = {
            "step": state.step,
            "epoch": state.epoch,
            "train_loss": float(totals[0] / totals[1].clamp_min(1)),
        }
        if should_evaluate:
            model.eval()
            metrics = evaluate_fn(accelerator.unwrap_model(model))
            values.update({f"valid_{k}": v for k, v in metrics.items()})
            score = metrics[metric]
            if state.best_score is None or score > state.best_score:
                state.best_score, state.bad_evaluations = score, 0
                if accelerator.is_main_process:
                    save_fn(accelerator.unwrap_model(model), output / "best")
            else:
                state.bad_evaluations += 1
        if accelerator.is_main_process:
            save_fn(accelerator.unwrap_model(model), output / "last")
        log_metrics(accelerator, output, values)
        save_state(accelerator, output, state, signature)
        if cfg.train.early_stopping_patience and state.bad_evaluations >= cfg.train.early_stopping_patience:
            break
    return accelerator.unwrap_model(model), state
