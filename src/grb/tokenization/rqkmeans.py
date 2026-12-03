import numpy as np
import torch
from sklearn.cluster import KMeans

from .collisions import sinkhorn_assign


class RQKMeans:
    def __init__(self, config, seed=42):
        self.config, self.seed, self.codebooks = config, seed, []

    def fit(self, embeddings):
        if len(embeddings) < self.config.codebook_size:
            raise ValueError("codebook_size cannot exceed the number of items")
        residual = embeddings.copy()
        self.codebooks = []
        for level in range(self.config.levels):
            model = KMeans(
                n_clusters=self.config.codebook_size,
                n_init="auto",
                max_iter=self.config.kmeans_iterations or 10,
                random_state=self.seed,
            ).fit(residual)
            self.codebooks.append(model.cluster_centers_.astype(np.float32))
            residual -= self.codebooks[-1][model.labels_]
        return self

    def assignment_inputs(self, embeddings):
        if len(self.codebooks) != self.config.levels:
            raise RuntimeError("RQ-KMeans has not been fitted")
        residual, codes = embeddings.copy(), []
        for codebook in self.codebooks:
            distances = (
                (residual**2).sum(-1, keepdims=True) + (codebook**2).sum(-1)[None] - 2 * residual @ codebook.T
            )
            selected = distances.argmin(-1)
            codes.append(selected)
            residual -= codebook[selected]
        return np.stack(codes, -1), distances

    def encode(self, embeddings, use_sk=None):
        codes, distances = self.assignment_inputs(embeddings)
        balanced = self.config.collision_policy == "sk" if use_sk is None else use_sk
        if balanced:
            codes[:, -1] = sinkhorn_assign(
                torch.from_numpy(distances), self.config.sinkhorn_epsilon, self.config.sinkhorn_iterations
            ).numpy()
        return codes

    def save(self, path):
        np.savez_compressed(path, codebooks=np.stack(self.codebooks))

    @classmethod
    def load(cls, path, config, seed=42):
        model = cls(config, seed)
        with np.load(path, allow_pickle=False) as data:
            model.codebooks = list(data["codebooks"])
        if len(model.codebooks) != config.levels:
            raise ValueError("Saved RQ-KMeans levels do not match configuration")
        return model
