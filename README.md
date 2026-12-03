# Generative Recommendation Benchmark

## Introduction

A shared framework for training and evaluating generative and sequential recommendation models.

| Backbone | Paper |
| --- | --- |
| TIGER | [Recommender Systems with Generative Retrieval](https://arxiv.org/abs/2305.05065) |
| LETTER | [Learnable Item Tokenization for Generative Recommendation](https://arxiv.org/abs/2405.07314) |
| TrieRec | [Trie-Aware Transformers for Generative Recommendation](https://arxiv.org/abs/2602.21677) |

The framework also supports **SASRec** and **HSTU** for sequential recommendation,
**TIGER RQ-VAE**, **LETTER RQ-VAE**, and **RQ-KMeans** for item tokenization,
and **GRPO**, **GSPO**, and **DAPO** for reinforcement learning.

## How to run

**1. Install dependencies**

Use Python 3.11 with CUDA or CPU. From the repository root:

```bash
python -m pip install -r requirements.txt
```

**2. Prepare data and configuration**

The repository includes a ready-to-use Beauty dataset and corresponding LETTER SIDs
under `data/Beauty/`. Use `configs/trierec.yaml` to train with them directly.

For other datasets, set `data.items` and `data.interactions` in YAML.
Both pandas pickle and JSONL files are supported. Generative and sequential recommendation
use the same chronological data split and history construction.

Set model choices, hyperparameters, and file paths in `configs/*.yaml`.
`configs/pretrain.yaml` provides a generative training preset with TIGER selected.
See [CONFIG_OPTIONS.txt](CONFIG_OPTIONS.txt) for configuration choices and data formats.
Paths in YAML are relative to the YAML file; `--checkpoint` and `--resume` paths are relative
to the current working directory. Add `--print-config` to a command to inspect all resolved parameters.

**3. Train**

TrieRec pretraining and GRPO post-training with the bundled Beauty SIDs:

```bash
grb pretrain --config configs/trierec.yaml
grb rl --config configs/trierec.yaml --checkpoint outputs/beauty/pretrain/trierec/best
```

Validation runs automatically during training, and the best checkpoint is saved in `best/`.

For sequential recommendation, choose `sasrec` or `hstu` in `configs/sequential.yaml`:

```bash
grb sequential --config configs/sequential.yaml
```

To generate new SIDs, choose the tokenizer in `configs/tokenizer.yaml` and run:

```bash
grb embed --config configs/tokenizer.yaml
grb tokenize --config configs/tokenizer.yaml
```

Then set `mapping` in the recommendation YAML to the generated item-to-SID mapping:

```yaml
mapping: ../outputs/beauty/tokenize/tiger_rqvae/mapping.json
```

Use the same mapping for pretraining, RL, and generative evaluation.

**4. Evaluate**

```bash
grb evaluate --config configs/trierec.yaml --checkpoint outputs/beauty/rl/trierec/grpo/best
grb evaluate --sequential --config configs/sequential.yaml --checkpoint outputs/beauty/sequential/sasrec/best
```

Choose the matching model in YAML and its checkpoint path. Evaluation writes test-set
Hit@K and NDCG@K to `test_metrics.json`. Set `outputs.checkpoint` in YAML to omit `--checkpoint`.

## Outputs

The provided configurations save results under `outputs/beauty/`, grouped by stage:

| Stage | Directory |
| --- | --- |
| `embed` | `embed/` |
| `tokenize` | `tokenize/<tokenizer.method>/` |
| `pretrain` | `pretrain/<model.name>/` |
| `rl` | `rl/<model.name>/<rl.algorithm>/` |
| `sequential` | `sequential/<sequential.name>/` |
| `evaluate` | `evaluate/<model.name>/` or `evaluate/<sequential.name>/` |

Each directory contains the stage's generated files, configuration, logs, and metrics.
Set a separate `outputs.root` in YAML for each experiment.
