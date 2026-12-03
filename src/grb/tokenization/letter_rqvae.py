"""LETTER-specific constrained initialization, diversity and collaborative alignment."""

import numpy as np
import torch
from torch.nn import functional as F

from .tiger_rqvae import RQVAE


class LetterRQVAE(RQVAE):
    def __init__(self, input_dim, config, seed=42):
        super().__init__(input_dim, config, seed)
        self.register_buffer(
            "cluster_labels", torch.zeros(config.levels, config.codebook_size, dtype=torch.long)
        )

    def _cluster(self, values, clusters, seed):
        from k_means_constrained import KMeansConstrained

        if clusters > len(values):
            raise ValueError("LETTER diversity_clusters cannot exceed the codebook size")
        minimum = max(1, len(values) // (2 * clusters))
        result = KMeansConstrained(
            n_clusters=clusters,
            size_min=minimum,
            size_max=max(minimum, int(np.ceil(len(values) / clusters)) * 2),
            max_iter=self.config.kmeans_iterations or 10,
            n_init=3,
            random_state=seed,
            n_jobs=1,
        ).fit(values)
        return result.cluster_centers_, result.labels_

    def _centers(self, values, level):
        return self._cluster(values, self.config.codebook_size, self.seed + level)[0]

    @torch.no_grad()
    def refresh_clusters(self, epoch):
        for i, codebook in enumerate(self.codebooks):
            _, labels = self._cluster(
                codebook.detach().cpu().numpy(), self.config.diversity_clusters, self.seed + epoch + i
            )
            self.cluster_labels[i].copy_(torch.as_tensor(labels, device=codebook.device))

    def _extra_loss(self, quantized, codes, cf_embeddings):
        if cf_embeddings is None or cf_embeddings.shape != quantized.shape:
            raise ValueError("LETTER requires item-aligned CF embeddings with dimension tokenizer.latent_dim")
        cf_loss = F.cross_entropy(
            quantized @ cf_embeddings.T, torch.arange(len(quantized), device=quantized.device)
        )
        diversity_losses = []
        for level, codebook in enumerate(self.codebooks):
            chosen = codes[:, level]
            labels = self.cluster_labels[level]
            positives = labels[chosen, None].eq(labels[None, :])
            positives.scatter_(1, chosen[:, None], False)
            valid = positives.any(-1)
            if valid.any():
                selected = chosen[valid]
                targets = torch.multinomial(positives[valid].float(), 1).squeeze(-1)
                scores = F.embedding(selected, codebook) @ codebook.T
                scores = scores.scatter(1, selected[:, None], -1e9)
                diversity_losses.append(F.cross_entropy(scores, targets))
        diversity = torch.stack(diversity_losses).mean() if diversity_losses else quantized.sum() * 0
        return (
            self.config.cf_weight * cf_loss
            + self.config.quant_weight * self.config.diversity_weight * diversity,
            {"cf": cf_loss.detach(), "diversity": diversity.detach()},
        )
