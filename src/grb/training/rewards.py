import math

import torch


def item_rewards(items, targets, kind="match", ndcg_weight=0.5):
    """items: [prompts, group]; targets: [prompts]. Invalid IDs never receive positive rewards."""
    if items.ndim != 2 or targets.shape != items.shape[:1] or (targets <= 0).any():
        raise ValueError("Rewards require grouped item IDs and valid scalar targets")
    matches = items.eq(targets[:, None]) & items.gt(0)
    if kind == "match":
        return matches.float()
    if kind != "ndcg" or not 0 <= ndcg_weight <= 1:
        raise ValueError("Unknown reward or invalid NDCG weight")
    # Rank is score order for beam search, draw order for sampling.
    penalties = torch.tensor([1 / math.log2(i + 2) for i in range(items.shape[1])], device=items.device)
    penalties /= penalties.sum()
    return torch.where(matches, 1 - ndcg_weight, -ndcg_weight * penalties[None])


def group_advantages(rewards, epsilon=1e-6, correction=0):
    if rewards.ndim != 2 or rewards.shape[1] < 2 or not torch.isfinite(rewards).all():
        raise ValueError("Group rewards must be finite with at least two completions")
    # DAPO follows the released estimator's sample std; GRPO and GSPO retain population std.
    return (
        (rewards - rewards.mean(-1, keepdim=True))
        / (rewards.std(-1, correction=correction, keepdim=True) + epsilon)
    ).detach()
