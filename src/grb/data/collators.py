from dataclasses import dataclass

import torch


@dataclass
class GenerativeCollator:
    index: object
    use_user_tokens: bool = False

    def __call__(self, samples):
        histories = []
        for sample in samples:
            tokens = [token for item in sample.history for token in self.index.codes[item]]
            if self.use_user_tokens:
                tokens.insert(0, self.index.user_token(sample.user_id))
            histories.append(tokens)
        width = max(map(len, histories))
        inputs = torch.tensor([[self.index.pad_id] * (width - len(x)) + x for x in histories])
        labels = torch.tensor([list(self.index.codes[s.target]) + [self.index.eos_id] for s in samples])
        return {
            "input_ids": inputs,
            "attention_mask": inputs.ne(self.index.pad_id).long(),
            "labels": labels,
            "target_item_ids": torch.tensor([s.target for s in samples]),
            "history_item_ids": pad_histories(samples),
        }


def pad_histories(samples, width=None, left=False):
    width = width or max(len(s.history) for s in samples)
    rows = []
    for sample in samples:
        history = list(sample.history)
        padding = [0] * (width - len(history))
        rows.append(padding + history if left else history + padding)
    return torch.tensor(rows)


@dataclass
class SequentialCollator:
    """Benchmark padding and next-item labels at every valid history position."""

    max_length: int | None = None
    padding_side: str = "right"

    def __call__(self, samples):
        left = self.padding_side == "left"
        inputs = pad_histories(samples, self.max_length, left)
        width = inputs.shape[1]
        times, labels = [], []
        for sample in samples:
            size = width - len(sample.history)
            time = list(sample.timestamps)
            target = list(sample.history[1:]) + [sample.target]
            times.append([0] * size + time if left else time + [0] * size)
            labels.append([-100] * size + target if left else target + [-100] * size)
        return {
            "input_ids": inputs,
            "attention_mask": inputs.ne(0).long(),
            "timestamps": torch.tensor(times),
            "sequence_labels": torch.tensor(labels),
            "target_item_ids": torch.tensor([s.target for s in samples]),
            "history_item_ids": inputs.clone(),
        }
