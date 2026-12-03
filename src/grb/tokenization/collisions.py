"""Catalog-wide Sinkhorn assignment and fixed-length collision resolution."""

import math
from collections import Counter, defaultdict

import numpy as np
import torch


@torch.no_grad()
def sinkhorn_assign(distances, epsilon, iterations):
    if distances.ndim != 2 or min(distances.shape) < 1 or not torch.isfinite(distances).all():
        raise ValueError("Sinkhorn requires a nonempty finite distance matrix")
    if not math.isfinite(epsilon) or epsilon <= 0 or iterations < 1:
        raise ValueError("Sinkhorn epsilon and iterations must be positive")
    distances = distances.double()
    midpoint = (distances.max() + distances.min()) / 2
    amplitude = distances.max() - midpoint + 1e-5
    log_q = -(distances - midpoint) / amplitude / epsilon
    log_q -= torch.logsumexp(log_q.flatten(), dim=0)
    # Match the original row/column marginals without exponentiating extreme distances.
    for _ in range(iterations):
        log_q -= torch.logsumexp(log_q, dim=1, keepdim=True) + math.log(distances.shape[0])
        log_q -= torch.logsumexp(log_q, dim=0, keepdim=True) + math.log(distances.shape[1])
    if not torch.isfinite(log_q).all():
        raise FloatingPointError("Non-finite Sinkhorn scores; increase sinkhorn_epsilon")
    return log_q.argmax(-1)


def collision_count(codes):
    return len(codes) - len(np.unique(codes, axis=0))


def assign_catalog(codes, distances, config, resolve=True):
    codes = np.asarray(codes, dtype=np.int64).copy()
    nearest_collisions = collision_count(codes)
    metrics = {"nearest_collisions": nearest_collisions, "sk_initial_collisions": None, "sk_rounds": 0}
    if config.collision_policy == "sk":
        distances = torch.as_tensor(distances, device="cpu")
        if distances.shape != (len(codes), config.codebook_size):
            raise ValueError("Catalog distances must align with items and the final codebook")
        codes[:, -1] = sinkhorn_assign(
            distances, config.sinkhorn_epsilon, config.sinkhorn_iterations
        ).numpy()
        metrics["sk_initial_collisions"] = collision_count(codes)
        best, best_count = codes.copy(), metrics["sk_initial_collisions"]
        for _ in range(config.collision_resolve_rounds if resolve else 0):
            if best_count == 0:
                break
            groups = defaultdict(list)
            for row, code in enumerate(codes):
                groups[tuple(code)].append(row)
            previous = codes.copy()
            for rows in groups.values():
                if len(rows) > 1:
                    codes[rows, -1] = sinkhorn_assign(
                        distances[rows], config.sinkhorn_epsilon, config.sinkhorn_iterations
                    ).numpy()
            metrics["sk_rounds"] += 1
            remaining = collision_count(codes)
            if remaining < best_count:
                best, best_count = codes.copy(), remaining
            if np.array_equal(codes, previous):
                break
        codes = best
    prefixes = Counter(map(tuple, codes[:, :-1]))
    metrics.update(
        assignment_collisions=collision_count(codes),
        remaining_collisions=collision_count(codes) if config.collision_policy == "sk" else 0,
        largest_prefix_group=max(prefixes.values()),
    )
    return codes, metrics


@torch.no_grad()
def catalog_codes(model, embeddings, config, batch_size, device="cpu", resolve=True):
    """Chunk neural inference, then assign SK jointly across the complete ordered catalog."""
    codes, distances = [], []
    for start in range(0, len(embeddings), batch_size):
        values = embeddings[start:start + batch_size]
        if isinstance(model, torch.nn.Module):
            values = torch.as_tensor(values, device=device)
        selected, last_distances = model.assignment_inputs(values)
        codes.append(torch.as_tensor(selected).cpu().numpy())
        if config.collision_policy == "sk":
            distances.append(torch.as_tensor(last_distances).cpu())
    return assign_catalog(
        np.concatenate(codes), torch.cat(distances) if distances else None, config, resolve
    )
