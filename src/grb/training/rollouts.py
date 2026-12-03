"""Generate complete prompt groups and freeze their behavior-policy probabilities."""

from dataclasses import dataclass, fields

import torch
from torch.nn import functional as F

from grb.config import local_train_batch_size
from grb.generation import decode_candidates, generate, token_logps

from .rewards import group_advantages, item_rewards


class BatchStream:
    def __init__(self, loader, accelerator, state):
        self.loader, self.accelerator, self.state = loader, accelerator, state
        self.iterator = None

    def __next__(self):
        while True:
            if self.iterator is None:
                self.loader.set_epoch(self.state.epoch)
                active = (
                    self.accelerator.skip_first_batches(self.loader, self.state.next_batch)
                    if self.state.next_batch
                    else self.loader
                )
                active.set_epoch(self.state.epoch)
                self.iterator = iter(active)
            try:
                batch = next(self.iterator)
                self.state.next_batch += 1
                return batch
            except StopIteration:
                self.state.epoch += 1
                self.state.next_batch = 0
                self.iterator = None


@dataclass
class Rollout:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    completions: torch.Tensor
    mask: torch.Tensor
    old_logps: torch.Tensor
    advantages: torch.Tensor
    rewards: torch.Tensor
    ref_logps: torch.Tensor | None

    def __len__(self):
        return len(self.completions)

    def batch(self, start, end):
        return {
            field.name: (
                getattr(self, field.name)[start:end] if getattr(self, field.name) is not None else None
            )
            for field in fields(self)
        }

    def save(self, path):
        torch.save(
            {
                field.name: getattr(self, field.name).detach().cpu()
                if getattr(self, field.name) is not None
                else None
                for field in fields(self)
            },
            path,
        )

    @classmethod
    def load(cls, path, device):
        location = "cpu" if torch.device(device).type == "cpu" else device
        return cls(**torch.load(path, map_location=location, weights_only=True))


@torch.no_grad()
def collect_rollout(model, reference, stream, index, cfg, accelerator):
    model.eval()  # Dropout must not create a different policy during likelihood recomputation.
    rc = cfg.rl
    needed = local_train_batch_size(cfg, accelerator.num_processes)
    chunks, accepted, attempted = [], 0, 0
    max_batches = rc.max_sampling_batches if rc.algorithm == "dapo" else max(2, needed)
    for _ in range(max_batches):
        batch = next(stream)
        group, batch_size = rc.group_size, len(batch["target_item_ids"])
        count = group - int(rc.inject_ground_truth)
        generated = generate(
            model, batch, index, count, rc.generation, rc.temperature, rc.num_beams,
            beam_backend=rc.beam_backend, constraint=rc.constraint,
        )
        generated = generated.reshape(batch_size, count, -1)
        if rc.inject_ground_truth:
            generated = torch.cat([generated, batch["labels"][:, None, :]], dim=1)
        items = decode_candidates(generated.reshape(batch_size * group, -1), index, batch_size, group)
        rewards = item_rewards(items, batch["target_item_ids"], rc.reward, rc.ndcg_weight)
        if rc.algorithm == "dapo" and rc.reward == "match":
            rewards = 2 * rewards - 1
        keep = torch.ones(batch_size, dtype=torch.bool, device=items.device)
        if rc.algorithm == "dapo":
            # Keep groups with a learning signal under the selected reward.
            keep = rewards.amax(-1) > rewards.amin(-1)
        attempted += batch_size
        selected = keep.nonzero().flatten()[: needed - accepted]
        if len(selected):
            chunks.append(
                (
                    batch["input_ids"][selected],
                    batch["attention_mask"][selected],
                    generated[selected],
                    rewards[selected],
                )
            )
            accepted += len(selected)
        if accepted == needed:
            break
    # All ranks reach this collective, even if one rank could not find eligible DAPO groups.
    success = torch.tensor(int(accepted == needed), device=accelerator.device)
    if accelerator.reduce(success, reduction="sum").item() != accelerator.num_processes:
        raise RuntimeError(
            f"Could not collect a full effective rollout batch ({accepted}/{needed} locally after "
            f"{attempted} prompts). Increase rl.max_sampling_batches/group_size, improve pretraining, "
            "or explicitly enable truth injection. No partial/empty DAPO update was performed."
        )
    width = max(chunk[0].shape[1] for chunk in chunks)
    inputs = torch.cat(
        [F.pad(chunk[0], (width - chunk[0].shape[1], 0), value=index.pad_id) for chunk in chunks]
    )
    attention = torch.cat([F.pad(chunk[1], (width - chunk[1].shape[1], 0)) for chunk in chunks])
    completions = torch.cat([chunk[2] for chunk in chunks]).flatten(0, 1)
    rewards = torch.cat([chunk[3] for chunk in chunks])
    expanded = {
        "input_ids": inputs.repeat_interleave(rc.group_size, 0),
        "attention_mask": attention.repeat_interleave(rc.group_size, 0),
    }
    old_logps, masks, ref_logps = [], [], []
    for start in range(0, len(completions), rc.mini_batch_size):
        stop = start + rc.mini_batch_size
        local = {key: value[start:stop] for key, value in expanded.items()}
        logps, mask = token_logps(
            model, local, completions[start:stop], index, rc.temperature, rc.constraint
        )
        old_logps.append(logps.detach())
        masks.append(mask)
        if reference is not None:
            ref_logps.append(token_logps(
                reference, local, completions[start:stop], index, rc.temperature, rc.constraint
            )[0])
    rollout = Rollout(
        **expanded,
        completions=completions,
        mask=torch.cat(masks),
        old_logps=torch.cat(old_logps),
        advantages=group_advantages(
            rewards, rc.advantage_epsilon, correction=int(rc.algorithm == "dapo")
        ).flatten(),
        rewards=rewards.flatten(),
        ref_logps=torch.cat(ref_logps) if ref_logps else None,
    )
    return rollout, {
        "reward": float(rewards.mean()),
        "active_group_fraction": float(rewards.std(-1, correction=0).gt(0).float().mean()),
        "accepted_prompts": accepted,
        "sampled_prompts": attempted,
    }
