"""Leave-last-two-out split, with targets always outside the input history."""

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from grb.config import local_train_batch_size

from .io import UserSequence


HISTORY_PROTOCOL = "gr-prefix-window-v1"


@dataclass(frozen=True)
class Sample:
    user_id: str
    history: tuple[int, ...]
    timestamps: tuple[int, ...]
    target: int


class SequenceDataset(Dataset):
    """Shared item histories and targets for generative and sequential models."""

    def __init__(self, sequences: list[UserSequence], split: str, max_history: int):
        if split not in {"train", "valid", "test"}:
            raise ValueError(f"Unknown split {split}")
        self.samples = []
        for seq in sequences:
            n = len(seq.items)
            window_start = max(0, n - 2 - max_history)
            positions = range(window_start + 1, n - 2) if split == "train" else [
                n - 2 if split == "valid" else n - 1
            ]
            for target_pos in positions:
                start = window_start if split == "train" else max(0, target_pos - max_history)
                self.samples.append(
                    Sample(
                        seq.user_id,
                        seq.items[start:target_pos],
                        seq.timestamps[start:target_pos],
                        seq.items[target_pos],
                    )
                )
        if not self.samples:
            raise ValueError(f"Empty {split} dataset; training requires users with >=4 interactions")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


class EpochSampler(Sampler):
    """A reproducible ordering that does not consume the model's RNG stream."""

    def __init__(self, dataset, seed):
        self.size, self.seed, self.epoch = len(dataset), seed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        return iter(torch.randperm(self.size, generator=generator).tolist())

    def __len__(self):
        return self.size


def make_loader(dataset, collate, cfg, training: bool, num_processes: int = 1):
    return DataLoader(
        dataset,
        batch_size=local_train_batch_size(cfg, num_processes) if training else cfg.train.eval_batch_size,
        sampler=EpochSampler(dataset, cfg.runtime.seed) if training else None,
        collate_fn=collate,
        num_workers=cfg.runtime.num_workers,
        generator=torch.Generator().manual_seed(cfg.runtime.seed),
        drop_last=False,
    )
