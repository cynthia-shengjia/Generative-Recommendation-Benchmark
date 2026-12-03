import torch

from grb.generation import decode_candidates, generate
from grb.metrics import filter_seen, ranking_metrics


@torch.no_grad()
def evaluate(model, loader, cfg, accelerator, index=None):
    model.eval()
    all_predictions, all_targets = [], []
    count = max(cfg.evaluation.k)
    for batch in loader:
        if index is not None:
            n = count + (cfg.data.max_history if cfg.evaluation.exclude_history else 0)
            if cfg.evaluation.constraint == "trie":
                n = min(n, len(index.item_ids))
            tokens = generate(
                model, batch, index, n, num_beams=max(n, cfg.evaluation.num_beams),
                beam_backend=cfg.evaluation.beam_backend, constraint=cfg.evaluation.constraint,
            )
            predictions = decode_candidates(tokens, index, len(batch["target_item_ids"]), n)
        else:
            hidden = model(batch["input_ids"], batch["attention_mask"], batch["timestamps"])
            scores = model.scores(hidden)
            if cfg.evaluation.exclude_history:
                target_scores = scores.gather(1, batch["target_item_ids"][:, None]).clone()
                scores.scatter_(1, batch["history_item_ids"], -torch.inf)
                scores.scatter_(1, batch["target_item_ids"][:, None], target_scores)
            top = scores.topk(min(count, len(model.item_ids)), dim=-1)
            predictions = top.indices.masked_fill(~torch.isfinite(top.values), -1)
        if cfg.evaluation.exclude_history and index is not None:
            predictions = filter_seen(predictions, batch["history_item_ids"], batch["target_item_ids"])
        predictions, targets = accelerator.gather_for_metrics((predictions, batch["target_item_ids"]))
        all_predictions.extend(predictions.cpu().tolist())
        all_targets.extend(targets.cpu().tolist())
    return ranking_metrics(
        all_predictions, all_targets, cfg.evaluation.k, keep_invalid_ranks=index is not None
    )
