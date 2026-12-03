"""GRPO token clipping, GSPO sequence clipping, and DAPO token-weighted asymmetric clipping."""

import torch


def policy_objective(
    new_logps, old_logps, advantages, mask, algorithm, clip_low, clip_high, ref_logps=None, beta=0.0
):
    if new_logps.shape != old_logps.shape or mask.shape != new_logps.shape:
        raise ValueError("Log probabilities and completion mask must have equal shapes")
    if advantages.shape != new_logps.shape[:1] or not mask.any(-1).all():
        raise ValueError("Every completion needs an advantage and at least one valid token")
    old_logps, advantages = old_logps.detach(), advantages.detach()
    mask = mask.to(new_logps.dtype)
    lengths = mask.sum(-1)
    delta = (new_logps - old_logps) * mask
    if algorithm == "gspo":
        ratio = (delta.sum(-1) / lengths).exp()
        surrogate = torch.minimum(ratio * advantages, ratio.clamp(1 - clip_low, 1 + clip_high) * advantages)
        numer = -surrogate.sum()
        denom = new_logps.new_tensor(len(advantages))
    elif algorithm in {"grpo", "dapo"}:
        ratio = delta.exp()
        surrogate = torch.minimum(
            ratio * advantages[:, None], ratio.clamp(1 - clip_low, 1 + clip_high) * advantages[:, None]
        )
        per_token = -surrogate * mask
        numer = per_token.sum() if algorithm == "dapo" else (per_token.sum(-1) / lengths).sum()
        denom = lengths.sum() if algorithm == "dapo" else new_logps.new_tensor(len(advantages))
    else:
        raise ValueError(f"Unsupported policy objective: {algorithm}")
    kl = torch.zeros_like(new_logps)
    if beta:
        if ref_logps is None:
            raise ValueError("A frozen reference is required when beta > 0")
        log_ratio = (ref_logps.detach() - new_logps) * mask
        kl = (log_ratio.exp() - log_ratio - 1) * mask
        kl_numer = kl.sum() if algorithm == "dapo" else (kl.sum(-1) / lengths).sum()
        numer = numer + beta * kl_numer
    clipped = ratio.lt(1 - clip_low) | ratio.gt(1 + clip_high)
    clip_fraction = clipped.float().mean() if algorithm == "gspo" else (clipped * mask).sum() / mask.sum()
    if not torch.isfinite(numer):
        raise FloatingPointError("Non-finite policy objective; inspect ratio, temperature, and learning rate")
    return (
        numer,
        denom.detach(),
        {
            "kl": (kl.sum(-1) / lengths).mean().detach(),
            "clip_fraction": clip_fraction.detach(),
            "ratio_mean": (
                ratio.mean() if algorithm == "gspo" else (ratio * mask).sum() / mask.sum()
            ).detach(),
        },
    )
