import math

import torch


def ranking_metrics(predictions, targets, cutoffs, *, keep_invalid_ranks=False):
    if len(predictions) != len(targets) or not len(targets):
        raise ValueError("Predictions and item-ID targets must have the same nonzero batch size")
    metrics = {f"{name}@{k}": 0.0 for name in ("hit", "ndcg") for k in cutoffs}
    for candidates, target in zip(predictions, targets):
        if int(target) <= 0:
            raise ValueError("Evaluation target must be a valid internal item ID")
        seen, position, rank = set(), 0, None
        for item in map(int, candidates):
            if item <= 0:
                position += int(keep_invalid_ranks and item < 0)
            elif item not in seen:
                position += 1
                seen.add(item)
                if item == int(target):
                    rank = position
                    break
        for k in cutoffs:
            if rank is not None and rank <= k:
                metrics[f"hit@{k}"] += 1.0
                metrics[f"ndcg@{k}"] += 1.0 / math.log2(rank + 1)
    return {name: value / len(targets) for name, value in metrics.items()}


def filter_seen(predictions: torch.Tensor, histories: torch.Tensor, targets: torch.Tensor):
    # Repeated purchases remain eligible: never mask the current target.
    seen = (predictions[:, :, None] == histories[:, None, :]).any(-1)
    seen &= predictions.ne(targets[:, None])
    # Zero marks an explicitly filtered item; negative IDs mark invalid generated candidates.
    return predictions.masked_fill(seen, 0)
