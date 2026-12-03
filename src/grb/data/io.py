import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from grb.outputs import digest


def canonical_id(value) -> str:
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, str) and value:
        return value
    raise ValueError(f"IDs must be nonempty strings or integers; got {value!r}")


def read_records(path: str) -> list[dict]:
    path = Path(path)
    if path.suffix in {".pkl", ".pickle"}:
        frame = pd.read_pickle(path)
        if not isinstance(frame, pd.DataFrame):
            raise ValueError(f"Expected a pandas DataFrame in {path}")
        return frame.to_dict("records")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    raise ValueError("Data must be .pkl DataFrames or .jsonl records")


@dataclass
class Catalog:
    item_ids: list[str]
    texts: list[str]

    def __post_init__(self):
        if not self.item_ids or len(set(self.item_ids)) != len(self.item_ids):
            raise ValueError("Catalog must contain unique items")
        if len(self.texts) != len(self.item_ids):
            raise ValueError("Catalog text and item counts differ")
        self.to_internal = {item: i + 1 for i, item in enumerate(self.item_ids)}

    @property
    def fingerprint(self) -> str:
        return digest(self.item_ids)

    @classmethod
    def load(cls, path: str, include_description=False):
        pairs = []
        for row in read_records(path):
            item = canonical_id(row.get("ItemID", row.get("item_id")))
            parts = []
            fields = ["Title", "Categories", "Brand", "Year", "Genres", "text"]
            if include_description:
                fields.append("Description")
            for name in fields:
                value = row.get(name)
                if isinstance(value, list):
                    value = ", ".join(map(str, value))
                if value is not None and str(value).strip() and str(value).lower() != "nan":
                    parts.append(f"{name}: {value}")
            pairs.append((item, ", ".join(parts) or "Item"))
        pairs.sort(key=lambda pair: pair[0])
        return cls([p[0] for p in pairs], [p[1] for p in pairs])


@dataclass(frozen=True)
class UserSequence:
    user_id: str
    items: tuple[int, ...]
    timestamps: tuple[int, ...]


def load_sequences(path: str, catalog: Catalog) -> list[UserSequence]:
    sequences = []
    users = set()
    for row in read_records(path):
        user = canonical_id(row.get("UserID", row.get("user_id")))
        if user in users:
            raise ValueError(f"Duplicate user sequence: {user}")
        users.add(user)
        raw_items = row.get("ItemID", row.get("item_ids"))
        if not isinstance(raw_items, (list, tuple, np.ndarray)):
            raise ValueError(f"Missing item sequence for {user}")
        try:
            items = tuple(catalog.to_internal[canonical_id(i)] for i in raw_items)
        except KeyError as exc:
            raise ValueError(f"User {user} references an item missing from the catalog: {exc}") from exc
        times = row.get("Timestamp", row.get("timestamps"))
        if times is None:
            # Explicit ordinal-time fallback, shared across models; never infer real timestamps.
            times = range(len(items))
        times = tuple(int(t) for t in times)
        if len(times) != len(items) or any(a > b for a, b in zip(times, times[1:])):
            raise ValueError(f"Timestamps for {user} must align with items and be chronological")
        if len(items) >= 3:
            sequences.append(UserSequence(user, items, times))
    if not sequences:
        raise ValueError("No users have at least three interactions for train/validation/test")
    return sorted(sequences, key=lambda seq: seq.user_id)


def load_embeddings(path: str, item_ids: list[str]) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        source_ids = data["item_ids"].astype(str).tolist()
        values = data["embeddings"].astype(np.float32)
    if values.ndim != 2 or len(source_ids) != len(values) or len(set(source_ids)) != len(source_ids):
        raise ValueError("Invalid embedding dimensions or duplicate item IDs")
    if set(source_ids) != set(item_ids) or not np.isfinite(values).all():
        raise ValueError("Embedding file must contain finite vectors for exactly this catalog")
    offsets = {item: i for i, item in enumerate(source_ids)}
    return values[[offsets[item] for item in item_ids]]


def save_embeddings(path: str | Path, item_ids: list[str], values: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        np.savez_compressed(
            stream, item_ids=np.asarray(item_ids), embeddings=np.asarray(values, dtype=np.float32)
        )
