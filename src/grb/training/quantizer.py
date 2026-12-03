from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import Dataset

from grb.outputs import digest, file_digest, write_json
from grb.data.io import Catalog, load_embeddings
from grb.data.sequences import make_loader
from grb.tokenization.collisions import catalog_codes
from grb.tokenization.index import SemanticIndex
from grb.tokenization.letter_rqvae import LetterRQVAE
from grb.tokenization.rqkmeans import RQKMeans
from grb.tokenization.tiger_rqvae import RQVAE

from .engine import fit_supervised


class EmbeddingDataset(Dataset):
    def __init__(self, embeddings, cf=None):
        self.embeddings = torch.from_numpy(embeddings)
        self.cf = torch.from_numpy(cf) if cf is not None else None

    def __len__(self):
        return len(self.embeddings)

    def __getitem__(self, item):
        record = {"embeddings": self.embeddings[item]}
        if self.cf is not None:
            record["cf_embeddings"] = self.cf[item]
        return record


def train_quantizer(cfg, accelerator):
    catalog = Catalog.load(cfg.data.items)
    embeddings = load_embeddings(cfg.outputs.embeddings, catalog.item_ids)
    output = Path(cfg.outputs.output_dir)
    metadata = {
        "method": cfg.tokenizer.method,
        "config": asdict(cfg.tokenizer),
        "input_dim": embeddings.shape[1],
        "embeddings_sha256": file_digest(cfg.outputs.embeddings),
        "sid_length": cfg.tokenizer.sid_length,
        "quantizer_levels": cfg.tokenizer.levels,
    }
    if cfg.tokenizer.method == "rqkmeans":
        if cfg.outputs.resume:
            raise ValueError(
                "RQ-KMeans has no optimizer resume state; reload its saved codebooks for encoding"
            )
        if accelerator.is_main_process:
            model = RQKMeans(cfg.tokenizer, cfg.runtime.seed).fit(embeddings)
            model.save(output / "codebooks.npz")
        accelerator.wait_for_everyone()
        if not accelerator.is_main_process:
            model = RQKMeans.load(output / "codebooks.npz", cfg.tokenizer)
    else:
        cf = None
        if cfg.tokenizer.method == "letter_rqvae":
            if not cfg.outputs.cf_embeddings:
                raise ValueError(
                    "LETTER requires outputs.cf_embeddings, e.g. SASRec best/item_embeddings.npz"
                )
            cf = load_embeddings(cfg.outputs.cf_embeddings, catalog.item_ids)
            if cf.shape[1] != cfg.tokenizer.latent_dim:
                raise ValueError("CF embedding dimension must equal tokenizer.latent_dim")
        model = (LetterRQVAE if cf is not None else RQVAE)(
            embeddings.shape[1], cfg.tokenizer, cfg.runtime.seed
        )
        model.initialize(torch.from_numpy(embeddings))
        dataset = EmbeddingDataset(embeddings, cf)
        loader = make_loader(dataset, None, cfg, True, accelerator.num_processes)

        @torch.no_grad()
        def evaluate(model):
            # Evaluate raw quantizer collisions before suffixing or collision-group retries.
            _, diagnostics = catalog_codes(
                model, embeddings, cfg.tokenizer, cfg.train.eval_batch_size, accelerator.device,
                resolve=False,
            )
            collisions = accelerator.reduce(
                torch.tensor(float(diagnostics["assignment_collisions"]), device=accelerator.device),
                reduction="mean",
            )
            collision = float(collisions) / len(embeddings)
            return {"score": -collision, "collision_rate": collision}

        def save(model, path):
            path.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), path / "quantizer.pt")
            write_json(path / "quantizer.json", metadata)

        train_options = asdict(cfg.train)
        train_options.pop("max_steps")
        signature = digest(
            {
                "metadata": metadata,
                "batch_size_scope": "global",
                "train": train_options,
                "seed": cfg.runtime.seed,
                "cf": file_digest(cfg.outputs.cf_embeddings) if cf is not None else None,
            }
        )
        model, _ = fit_supervised(
            model,
            loader,
            cfg,
            accelerator,
            lambda m, b: m(**b).loss,
            evaluate,
            save,
            signature,
            metric="score",
            epoch_start=(lambda m, e: m.refresh_clusters(e)) if cf is not None else None,
        )
        chosen = output / "best/quantizer.pt"
        if not chosen.exists():
            chosen = output / "last/quantizer.pt"
        model.load_state_dict(torch.load(chosen, map_location="cpu", weights_only=True))
        model.eval()
    codes, diagnostics = catalog_codes(
        model, embeddings, cfg.tokenizer, cfg.train.eval_batch_size, accelerator.device
    )
    metrics = {
        "items": len(catalog.item_ids),
        "collision_policy": cfg.tokenizer.collision_policy,
        "sid_length": cfg.tokenizer.sid_length,
        "quantizer_levels": cfg.tokenizer.levels,
        **diagnostics,
    }
    failures = accelerator.gather(torch.tensor([
        [diagnostics["remaining_collisions"], diagnostics["largest_prefix_group"], diagnostics["sk_rounds"]]
    ], device=accelerator.device))
    remaining, largest, rounds = failures.max(0).values.tolist()
    if remaining:
        if accelerator.is_main_process:
            write_json(output / "quantization_metrics.json", {
                **metrics, "status": "collision_error", "remaining_collisions": remaining,
                "process_collisions": failures[:, 0].tolist(),
            })
        accelerator.wait_for_everyone()
        raise ValueError(
            f"SK left {remaining} collisions after {rounds} retry rounds. Largest prefix group: "
            f"{largest}; final codebook capacity: {cfg.tokenizer.codebook_size}. "
            "No SID mapping was written. Increase codebook_size/sid_length or select collision_policy=append."
        )
    index = SemanticIndex.from_codes(
        catalog.item_ids, codes, cfg.tokenizer.codebook_size, cfg.tokenizer.collision_policy,
        {**metadata, **diagnostics}, sid_length=cfg.tokenizer.sid_length,
    )
    if accelerator.is_main_process:
        index.save(cfg.mapping)
        index.save(output / "mapping.json")
        write_json(
            output / "quantization_metrics.json",
            {
                **metrics,
                "status": "complete",
                "raw_collisions": index.metadata["raw_collisions"],
                "code_length": index.code_length,
                "vocab_size": index.vocab_size(),
            },
        )
    accelerator.wait_for_everyone()
    return index
