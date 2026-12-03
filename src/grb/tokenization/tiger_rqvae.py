"""TIGER RQ-VAE with nearest-code or final-level Sinkhorn assignment."""

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.cluster import KMeans
from torch import nn
from torch.nn import functional as F

from .collisions import sinkhorn_assign


@dataclass
class QuantizerOutput:
    loss: torch.Tensor
    codes: torch.Tensor
    reconstruction: torch.Tensor
    quantized: torch.Tensor
    components: dict


def mlp(dimensions, dropout=0.0):
    layers = []
    for i, (left, right) in enumerate(zip(dimensions, dimensions[1:])):
        if dropout:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(left, right))
        if i < len(dimensions) - 2:
            layers.append(nn.ReLU())
    network = nn.Sequential(*layers)
    for layer in network.modules():
        if isinstance(layer, nn.Linear):
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)
    return network


class RQVAE(nn.Module):
    def __init__(self, input_dim, config, seed=42):
        super().__init__()
        self.config, self.seed = config, seed
        dims = [input_dim, *config.hidden_dims, config.latent_dim]
        self.encoder = mlp(dims, config.dropout)
        self.decoder = mlp(dims[::-1], config.dropout)
        self.codebooks = nn.ParameterList(
            [nn.Parameter(torch.zeros(config.codebook_size, config.latent_dim)) for _ in range(config.levels)]
        )
        self.register_buffer("initialized", torch.tensor(False))

    def _centers(self, values, level):
        return (
            KMeans(
                n_clusters=self.config.codebook_size,
                n_init=10,
                max_iter=self.config.kmeans_iterations or 10,
            )
            .fit(values)
            .cluster_centers_
        )

    @torch.no_grad()
    def initialize(self, embeddings):
        if len(embeddings) < self.config.codebook_size:
            raise ValueError("codebook_size cannot exceed the number of items")
        residual = self.encoder(embeddings).detach()
        for level, codebook in enumerate(self.codebooks):
            centers = torch.from_numpy(
                np.asarray(self._centers(residual.cpu().numpy(), level), dtype=np.float32)
            )
            codebook.copy_(centers.to(codebook.device))
            indices = torch.cdist(residual.float(), codebook.float()).argmin(-1)
            residual -= F.embedding(indices, codebook)
        self.initialized.fill_(True)

    def _extra_loss(self, quantized, codes, cf_embeddings):
        return quantized.sum() * 0.0, {}

    def _quantize(self, embeddings, balanced):
        if not self.initialized.item():
            raise RuntimeError("Quantizer codebooks have not been initialized")
        latent = self.encoder(embeddings)
        residual, total, losses, codes = latent, torch.zeros_like(latent), [], []
        for level, codebook in enumerate(self.codebooks):
            distances = (
                residual.square().sum(-1, keepdim=True)
                + codebook.square().sum(-1)[None]
                - 2 * residual @ codebook.T
            )
            if balanced and level == len(self.codebooks) - 1 and self.config.sinkhorn_epsilon > 0:
                indices = sinkhorn_assign(
                    distances.detach(), self.config.sinkhorn_epsilon, self.config.sinkhorn_iterations
                )
            else:
                indices = distances.argmin(-1)
            quantized = F.embedding(indices, codebook)
            losses.append(
                F.mse_loss(quantized, residual.detach())
                + self.config.commitment_beta * F.mse_loss(residual, quantized.detach())
            )
            straight_through = residual + (quantized - residual).detach()
            total = total + straight_through
            residual = residual - straight_through
            codes.append(indices)
        return total, torch.stack(codes, -1), torch.stack(losses).mean(), distances

    def forward(self, embeddings, cf_embeddings=None):
        quantized, codes, quant_loss, _ = self._quantize(
            embeddings, balanced=self.config.collision_policy == "sk"
        )
        reconstruction = self.decoder(quantized)
        reconstruction_loss = (F.l1_loss if self.config.loss == "l1" else F.mse_loss)(
            reconstruction, embeddings
        )
        extra_loss, extra = self._extra_loss(quantized, codes, cf_embeddings)
        loss = reconstruction_loss + self.config.quant_weight * quant_loss + extra_loss
        return QuantizerOutput(
            loss,
            codes,
            reconstruction,
            quantized,
            {"reconstruction": reconstruction_loss.detach(), "quantization": quant_loss.detach(), **extra},
        )

    @torch.no_grad()
    def encode(self, embeddings, use_sk=None):
        balanced = self.config.collision_policy == "sk" if use_sk is None else use_sk
        return self._quantize(embeddings, balanced=balanced)[1]

    @torch.no_grad()
    def assignment_inputs(self, embeddings):
        _, codes, _, distances = self._quantize(embeddings, balanced=False)
        return codes, distances
