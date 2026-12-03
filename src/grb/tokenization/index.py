import hashlib
from collections import Counter
from dataclasses import dataclass

import numpy as np

from grb.outputs import FORMAT_VERSION, digest, read_json, write_json


@dataclass
class SemanticIndex:
    item_ids: list[str]
    codes: dict[int, tuple[int, ...]]
    user_buckets: int = 2000
    pad_id: int = 0
    eos_id: int = 1
    metadata: dict | None = None
    vocabulary_size: int | None = None

    def __post_init__(self):
        if set(self.codes) != set(range(1, len(self.item_ids) + 1)):
            raise ValueError("Index must cover the entire catalog in its recorded order")
        if len(set(self.item_ids)) != len(self.item_ids) or not self.codes:
            raise ValueError("Index has no items or duplicate item IDs")
        lengths = {len(code) for code in self.codes.values()}
        if len(lengths) != 1 or min(lengths) == 0:
            raise ValueError("All semantic codes must have the same positive length")
        if len(set(self.codes.values())) != len(self.codes):
            raise ValueError("Semantic token collision: rebuild with collision_policy=append")
        if any(token < 2 for code in self.codes.values() for token in code):
            raise ValueError("Semantic codes overlap reserved padding/EOS IDs")
        self.code_length = next(iter(lengths))
        self.tokens_to_item = {code: item for item, code in self.codes.items()}
        minimum_vocab = max(max(code) for code in self.codes.values()) + 1
        self.user_start = self.vocabulary_size or minimum_vocab
        if self.user_start < minimum_vocab:
            raise ValueError("Recorded vocabulary is too small for the semantic codes")

    def vocab_size(self, use_user_tokens=False):
        return self.user_start + (self.user_buckets if use_user_tokens else 0)

    def user_token(self, user: str) -> int:
        if self.user_buckets <= 0:
            raise ValueError("User tokens are disabled in this index")
        return self.user_start + int(hashlib.md5(user.encode()).hexdigest(), 16) % self.user_buckets

    def decode(self, tokens) -> int:
        clean = []
        for token in tokens:
            if token == self.eos_id:
                break
            if token != self.pad_id:
                clean.append(int(token))
        return self.tokens_to_item.get(tuple(clean), -1)

    @property
    def fingerprint(self):
        return digest(self.to_dict())

    def to_dict(self):
        data = {
            "format_version": FORMAT_VERSION,
            "item_ids": self.item_ids,
            "codes": [list(self.codes[i]) for i in range(1, len(self.item_ids) + 1)],
            "pad_id": self.pad_id,
            "eos_id": self.eos_id,
            "user_buckets": self.user_buckets,
            "user_start": self.user_start,
            "metadata": self.metadata or {},
        }
        if self.vocabulary_size is not None:
            data["vocabulary_size"] = self.vocabulary_size
        return data

    def save(self, path):
        write_json(path, self.to_dict())

    @classmethod
    def load(cls, path):
        data = read_json(path)
        if data.get("format_version") != FORMAT_VERSION:
            raise ValueError("Unsupported SID mapping version; convert the legacy mapping explicitly")
        obj = cls(
            data["item_ids"],
            {i + 1: tuple(code) for i, code in enumerate(data["codes"])},
            data["user_buckets"],
            data["pad_id"],
            data["eos_id"],
            data.get("metadata"),
            data.get("vocabulary_size"),
        )
        if obj.user_start != data["user_start"]:
            raise ValueError("Index vocabulary metadata is inconsistent")
        return obj

    @classmethod
    def from_codes(
        cls, item_ids, raw_codes, codebook_size, collision_policy="append", metadata=None, *, sid_length=None
    ):
        raw_codes = np.asarray(raw_codes)
        if (
            raw_codes.ndim != 2
            or len(raw_codes) != len(item_ids)
            or not np.issubdtype(raw_codes.dtype, np.integer)
        ):
            raise ValueError("Expected integer codes with shape [items, levels]")
        if raw_codes.min() < 0 or raw_codes.max() >= codebook_size:
            raise ValueError("Raw code outside codebook range")
        counts = Counter(map(tuple, raw_codes.tolist()))
        collisions = sum(count - 1 for count in counts.values())
        if collisions and collision_policy in {"error", "sk"}:
            raise ValueError(f"Found {collisions} semantic code collisions")
        if collision_policy not in {"error", "append", "sk"}:
            raise ValueError("Unknown collision policy")
        length = raw_codes.shape[1] + int(collision_policy == "append")
        if sid_length is not None and length != sid_length:
            raise ValueError(f"Final SID length {length} does not match tokenizer.sid_length={sid_length}")
        seen, codes = Counter(), {}
        for item, code in enumerate(raw_codes.tolist(), 1):
            tokens = [2 + level * codebook_size + value for level, value in enumerate(code)]
            if collision_policy == "append":
                tokens.append(2 + raw_codes.shape[1] * codebook_size + seen[tuple(code)])
                seen[tuple(code)] += 1
            codes[item] = tuple(tokens)
        return cls(
            list(item_ids),
            codes,
            metadata={
                **(metadata or {}), "raw_collisions": collisions, "collision_policy": collision_policy,
                "sid_length": length, "quantizer_levels": raw_codes.shape[1],
            },
        )
