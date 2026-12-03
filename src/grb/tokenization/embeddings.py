import re
from pathlib import Path

import numpy as np

from grb.outputs import digest, file_digest, read_json, write_json
from grb.data.io import Catalog, load_embeddings, save_embeddings


def embed_catalog(cfg, accelerator):
    catalog = Catalog.load(cfg.data.items, include_description=cfg.embedding.include_description)
    output = Path(cfg.outputs.embeddings)
    local_model = Path(cfg.embedding.model)
    identity = {"model": cfg.embedding.model, "revision": cfg.embedding.revision}
    reusable = bool(re.fullmatch(r"[0-9a-f]{40}", cfg.embedding.revision or ""))
    if local_model.is_dir():
        identity["files"] = {
            str(path.relative_to(local_model)): file_digest(path)
            for path in sorted(local_model.rglob("*"))
            if path.is_file() and path.suffix in {".safetensors", ".bin", ".json", ".txt", ".model"}
        }
        reusable = True
    fingerprint = digest(
        {
            "items": catalog.item_ids,
            "texts": catalog.texts,
            "encoder": identity,
            "backend": "sentence_transformers",
            "max_length": cfg.embedding.max_length,
        }
    )
    metadata_path = output.with_suffix(".json")
    if accelerator.is_main_process:
        if (
            reusable
            and output.exists()
            and metadata_path.exists()
            and read_json(metadata_path).get("fingerprint") == fingerprint
        ):
            load_embeddings(str(output), catalog.item_ids)
        else:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(
                cfg.embedding.model, device=str(accelerator.device), revision=cfg.embedding.revision
            )
            model.max_seq_length = cfg.embedding.max_length
            vectors = model.encode(
                catalog.texts,
                batch_size=cfg.embedding.batch_size,
                show_progress_bar=True,
                convert_to_numpy=True,
            )
            if vectors.ndim != 2 or not np.isfinite(vectors).all():
                raise ValueError("Encoder produced invalid vectors")
            save_embeddings(output, catalog.item_ids, vectors)
            write_json(metadata_path, {"fingerprint": fingerprint, "shape": list(vectors.shape)})
    accelerator.wait_for_everyone()
    return output
