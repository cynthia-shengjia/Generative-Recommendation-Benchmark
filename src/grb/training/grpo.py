"""Shared GRPO/GSPO/DAPO runner with frozen rollout likelihoods and real repeated updates."""

import math
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch
from accelerate.utils import set_seed

from grb.outputs import file_digest, write_json
from grb.generation import token_logps
from grb.models import load_model, validate_training_backbone
from grb.runtime import log_metrics, require_finite

from .engine import optimizer_and_scheduler, restore_state, save_state
from .evaluation import evaluate
from .objectives import policy_objective
from .pretrain import recommendation_data, training_signature
from .rollouts import BatchStream, Rollout, collect_rollout


def train_policy(cfg, accelerator):
    if not cfg.outputs.checkpoint:
        raise ValueError("RL requires outputs.checkpoint pointing to a pretrained recommendation model")
    if cfg.train.gradient_accumulation_steps != 1:
        raise ValueError(
            "For RL set gradient_accumulation_steps=1 and use rl.mini_batch_size to accumulate a rollout"
        )
    _, index, loader, valid, test = recommendation_data(cfg, accelerator)
    model = load_model(cfg.outputs.checkpoint, index)
    validate_training_backbone(cfg, model)
    if getattr(model.config, "use_user_tokens", False) != cfg.model.use_user_tokens:
        raise ValueError("RL user-token setting must match the pretrained checkpoint")
    reference = (
        load_model(cfg.outputs.checkpoint, index).to(accelerator.device).eval() if cfg.rl.beta else None
    )
    if reference is not None:
        reference.requires_grad_(False)
    total_steps = (
        cfg.train.epochs * math.ceil(len(loader) / accelerator.num_processes) * cfg.rl.updates_per_rollout
    )
    optimizer, scheduler = optimizer_and_scheduler(model, cfg, total_steps)
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)
    accelerator.register_for_checkpointing(scheduler)
    set_seed(cfg.runtime.seed, device_specific=True)
    signature = training_signature(
        cfg,
        "rl",
        {
            "index": index.fingerprint,
            "checkpoint": file_digest(Path(cfg.outputs.checkpoint) / "model.safetensors"),
        },
    )
    state = restore_state(accelerator, cfg.outputs.resume, signature)
    stream = BatchStream(loader, accelerator, state)
    output = Path(cfg.outputs.output_dir)
    if cfg.outputs.resume and accelerator.is_main_process:
        write_json(output / f"config-resume-{state.step}.json", asdict(cfg))
    rollout = None
    if state.rollout_update:
        rollout = Rollout.load(
            Path(cfg.outputs.resume) / f"rollout-{accelerator.process_index}.pt", accelerator.device
        )
    limit = min(total_steps, cfg.train.max_steps) if cfg.train.max_steps else total_steps
    optimizer.zero_grad()
    while state.step < limit:
        actor = accelerator.unwrap_model(model)
        if rollout is None:
            rollout, rollout_metrics = collect_rollout(actor, reference, stream, index, cfg, accelerator)
        else:
            rollout_metrics = {"reward": float(rollout.rewards.mean()), "resumed_rollout": True}
        model.eval()  # eval mode still permits gradients, and matches the behavior distribution.
        rc = cfg.rl
        local_denom = (
            rollout.mask.sum()
            if rc.algorithm == "dapo"
            else torch.tensor(len(rollout), device=accelerator.device)
        )
        global_denom = accelerator.reduce(local_denom.detach(), reduction="sum")
        values = {}
        for update in range(state.rollout_update, rc.updates_per_rollout):
            mean_loss, metrics_sums = 0.0, {}
            for start in range(0, len(rollout), rc.mini_batch_size):
                end = min(start + rc.mini_batch_size, len(rollout))
                batch = rollout.batch(start, end)
                sync = nullcontext() if end == len(rollout) else accelerator.no_sync(model)
                with sync:
                    with accelerator.autocast():
                        new_logps, mask = token_logps(
                            model, batch, batch["completions"], index, rc.temperature, rc.constraint
                        )
                        numer, _, metrics = policy_objective(
                            new_logps,
                            batch["old_logps"],
                            batch["advantages"],
                            mask,
                            rc.algorithm,
                            rc.clip_low,
                            rc.clip_high,
                            batch["ref_logps"],
                            rc.beta,
                        )
                        loss = numer * accelerator.num_processes / global_denom
                    require_finite(loss, "policy loss")
                    accelerator.backward(loss)
                mean_loss += float(loss.detach())
                for key, value in metrics.items():
                    metrics_sums[key] = metrics_sums.get(key, 0.0) + float(value) * (end - start) / len(
                        rollout
                    )
            if cfg.train.max_grad_norm:
                norm = accelerator.clip_grad_norm_(model.parameters(), cfg.train.max_grad_norm)
                require_finite(norm, "policy gradient norm")
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            state.step += 1
            state.rollout_update = update + 1
            values = {
                "step": state.step,
                "algorithm": rc.algorithm,
                "policy_loss": mean_loss,
                "rollout_update": update + 1,
                **rollout_metrics,
                **metrics_sums,
            }
            mean_keys = [
                key
                for key in (
                    "policy_loss",
                    "reward",
                    "active_group_fraction",
                    "kl",
                    "clip_fraction",
                    "ratio_mean",
                )
                if key in values
            ]
            means = accelerator.reduce(
                torch.tensor([values[key] for key in mean_keys], device=accelerator.device), reduction="mean"
            )
            values.update(dict(zip(mean_keys, means.tolist())))
            count_keys = [key for key in ("accepted_prompts", "sampled_prompts") if key in values]
            if count_keys:
                counts = accelerator.reduce(
                    torch.tensor([values[key] for key in count_keys], device=accelerator.device),
                    reduction="sum",
                )
                values.update(dict(zip(count_keys, counts.tolist())))
            log_metrics(accelerator, output, values)
            if state.step % cfg.train.evaluate_every == 0 or state.best_score is None:
                metrics = evaluate(actor, valid, cfg, accelerator, index)
                score = metrics[cfg.train.metric]
                if state.best_score is None or score > state.best_score:
                    state.best_score, state.bad_evaluations = score, 0
                    if accelerator.is_main_process:
                        actor.save_pretrained(output / "best")
                        index.save(output / "best/mapping.json")
                else:
                    state.bad_evaluations += 1
                log_metrics(
                    accelerator, output, {"step": state.step, **{f"valid_{k}": v for k, v in metrics.items()}}
                )
            if state.step >= limit or (
                cfg.train.early_stopping_patience
                and state.bad_evaluations >= cfg.train.early_stopping_patience
            ):
                break
        finished_rollout = state.rollout_update == rc.updates_per_rollout
        if finished_rollout:
            state.rollout_update = 0
        if accelerator.is_main_process:
            actor.save_pretrained(output / "last")
            index.save(output / "last/mapping.json")
        save_state(accelerator, output, state, signature)
        if state.rollout_update:
            rollout.save(output / "state" / f"rollout-{accelerator.process_index}.pt")
        accelerator.wait_for_everyone()
        if finished_rollout:
            rollout = None
        if cfg.train.early_stopping_patience and state.bad_evaluations >= cfg.train.early_stopping_patience:
            break
    best = load_model(output / "best", index).to(accelerator.device)
    metrics = evaluate(best, test, cfg, accelerator, index)
    if accelerator.is_main_process:
        write_json(output / "test_metrics.json", metrics)
    return metrics
