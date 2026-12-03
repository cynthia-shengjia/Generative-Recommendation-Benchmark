"""Each command runs one stage with explicit input files and stage-specific outputs."""

import argparse
import json
from pathlib import Path

from .config import load_config
from .runtime import start_runtime


def main(argv=None):
    parser = argparse.ArgumentParser(prog="grb")
    parser.add_argument(
        "stage",
        choices=["embed", "tokenize", "pretrain", "rl", "sequential", "evaluate"],
        type=lambda value: "sequential" if value == "baseline" else value,
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", help="Override outputs.checkpoint")
    parser.add_argument("--resume", help="Override outputs.resume (a complete state/ directory)")
    parser.add_argument(
        "--sequential", action="store_true", help="Evaluate a sequential recommendation model"
    )
    parser.add_argument("--baseline", dest="sequential", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--print-config", action="store_true")
    parser.add_argument("overrides", nargs="*", help="Typed key=value configuration overrides")
    args, extra = parser.parse_known_args(argv)
    overrides = [*args.overrides, *extra]
    if any("=" not in value or value.startswith("--") for value in overrides):
        parser.error("Extra arguments must be key=value overrides")
    if args.checkpoint:
        overrides.append(f"outputs.checkpoint={str(Path(args.checkpoint).resolve())}")
    if args.resume:
        overrides.append(f"outputs.resume={str(Path(args.resume).resolve())}")
    cfg = load_config(args.config, overrides, stage=args.stage, sequential=args.sequential)
    if args.print_config:
        from dataclasses import asdict

        print(json.dumps(asdict(cfg), indent=2))
        return
    accelerator = start_runtime(cfg, args.stage)
    try:
        if args.stage == "embed":
            from .tokenization.embeddings import embed_catalog

            result = embed_catalog(cfg, accelerator)
        elif args.stage == "tokenize":
            from .training.quantizer import train_quantizer

            result = train_quantizer(cfg, accelerator).metadata
        elif args.stage in {"pretrain", "sequential"}:
            from .training.pretrain import train_recommender

            result = train_recommender(cfg, accelerator, sequential=args.stage == "sequential")
        elif args.stage == "rl":
            from .training.grpo import train_policy

            result = train_policy(cfg, accelerator)
        else:
            result = evaluate_checkpoint(cfg, accelerator, args.sequential)
        if accelerator.is_main_process:
            print(
                json.dumps(
                    {
                        "stage": args.stage,
                        "status": "complete",
                        "result": str(result) if isinstance(result, Path) else result,
                    },
                    indent=2,
                )
            )
    finally:
        accelerator.end_training()


def evaluate_checkpoint(cfg, accelerator, sequential=False):
    from .outputs import write_json
    from .models import load_model
    from .sequential.model import SequentialRecommender
    from .training.evaluation import evaluate
    from .training.pretrain import recommendation_data

    if not cfg.outputs.checkpoint:
        raise ValueError("evaluate requires --checkpoint")
    catalog, index, _, _, test = recommendation_data(cfg, accelerator, sequential, training=False)
    model = (
        SequentialRecommender.load(cfg.outputs.checkpoint, catalog.item_ids, cfg.sequential, cfg.data.max_history)
        if sequential
        else load_model(cfg.outputs.checkpoint, index)
    ).to(accelerator.device)
    if index and getattr(model.config, "use_user_tokens", False) != cfg.model.use_user_tokens:
        raise ValueError("Evaluation user-token setting must match checkpoint")
    metrics = evaluate(model, test, cfg, accelerator, index)
    if accelerator.is_main_process:
        write_json(Path(cfg.outputs.output_dir) / "test_metrics.json", metrics)
    return metrics
