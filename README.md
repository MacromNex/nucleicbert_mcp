# NucleicBERT MCP

Local RNA analysis and fine-tuning tools built on the official
[KIT-MBS/NucleicBERT](https://github.com/KIT-MBS/NucleicBERT) implementation,
plus an MCP server for Claude Code and Gemini CLI.

## Quick Start with Docker

### Approach 1: Pull Pre-built Image from GitHub
```bash
docker pull ghcr.io/macromnex/nucleicbert_mcp:latest
claude mcp add nucleicbert -- docker run -i --rm --user `id -u`:`id -g` -v `pwd`:`pwd` ghcr.io/macromnex/nucleicbert_mcp:latest
```

### Approach 2: Build Docker Image Locally
```bash
git clone https://github.com/MacromNex/nucleicbert_mcp.git
cd nucleicbert_mcp
docker build -t nucleicbert_mcp:latest .
claude mcp add nucleicbert -- docker run -i --rm --user `id -u`:`id -g` -v `pwd`:`pwd` nucleicbert_mcp:latest
```

**Note:** Run from your project directory; `` `pwd` `` is mounted so the server can read your inputs and write outputs.
Use absolute paths under that directory for input and output files.

**Model checkpoints are not bundled.** Every model tool takes a `model_file` argument. Download the NucleicBERT
weights from [Zenodo](https://doi.org/10.5281/zenodo.16989562), put them under your project directory, and pass the
absolute path. The image runs on CPU (all scripts use `device: cpu`), so no GPU flags are needed.

## Features

- Masked-language-model inference with the official pretrained checkpoint.
- RNA secondary-structure prediction.
- Contact-map prediction.
- Gradient, integrated-gradient, and attention saliency analysis.
- Background jobs for training and batch analysis.
- MCP stdio server with synchronous and asynchronous tools.
- CPU and CUDA execution.

## Requirements

- Linux x86_64.
- Python 3.10.
- 8 GB RAM for inference; more for training.
- Optional NVIDIA GPU with CUDA 13.0 driver support.

## Install

```bash
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The default requirements install CPU PyTorch. For a T4-compatible CUDA build
with Python 3.10:

```bash
python -m pip install --upgrade "https://download.pytorch.org/whl/cu130/torch-2.14.1%2Bcu130-cp310-cp310-manylinux_2_28_x86_64.whl"
```

Clone the upstream source once:

```bash
git clone --branch v1.0.0 --depth 1 https://github.com/KIT-MBS/NucleicBERT.git "$HOME/NucleicBERT"
export NUCLEICBERT_REPO="$HOME/NucleicBERT"
```

## Official Models

Download the files needed by the commands below from Zenodo record
`10.5281/zenodo.16989562`:

```bash
mkdir -p models
for name in pretrained.pt secstr.ckpt contactmap.ckpt fitness.ckpt shuffle.ckpt; do
  curl -L --retry 3 --output "models/$name" "https://zenodo.org/api/records/16989562/files/$name/content"
done
```

Published MD5 values:

| File | MD5 |
|---|---|
| `pretrained.pt` | `170a248d9e82dc9707c00ee7b4e0ac8d` |
| `secstr.ckpt` | `b5b3d40fa07adc3cc8c1942e6ebfe1a5` |
| `contactmap.ckpt` | `e9374ba82c4fc773e276cc282fe6ba16` |
| `fitness.ckpt` | `f13a46029a02d37077b5360e6a7dadc6` |
| `shuffle.ckpt` | `b6ac42b9e50ca5acc7b5578ef2728144` |

Export the paths used by the examples:

```bash
export PRETRAINED_MODEL="$PWD/models/pretrained.pt"
export SECSTR_MODEL="$PWD/models/secstr.ckpt"
export CONTACTMAP_MODEL="$PWD/models/contactmap.ckpt"
export TOKENIZER="$PWD/examples/data/noncoding_seqs.json"
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
export TOKENIZERS_PARALLELISM=false
```

## Verify The Environment

```bash
python -c "import torch, transformers, fastmcp; print(torch.__version__)"
python -c "from src.server import mcp; print('MCP server OK')"
python scripts/general_inference.py --help
python scripts/saliency_analysis.py --help
python scripts/predict_secondary_structure.py --help
python scripts/pretrain_model.py --help
```

## General Inference

Single sequence:

```bash
python scripts/general_inference.py \
  --model "$PRETRAINED_MODEL" \
  --sequence GGGGAAAACCCC \
  --device cpu \
  --output results/general.json
```

Batch file:

```bash
python scripts/general_inference.py \
  --model "$PRETRAINED_MODEL" \
  --sequence_file examples/data/sample_sequences.txt \
  --device cpu \
  --output results/general-batch.json
```

## Saliency

```bash
python scripts/saliency_analysis.py \
  --model "$PRETRAINED_MODEL" \
  --sequence GGGGAAAACCCC \
  --methods gradient attention \
  --device cpu \
  --output results/saliency.json
```

## Secondary Structure

```bash
python scripts/predict_secondary_structure.py \
  --input GCGCAAAAGCGC \
  --predict GCGCAAAAGCGC \
  --model "$SECSTR_MODEL" \
  --output results/secstr.csv
```

The output CSV contains `sequence`, `predicted_structure`, and `length`.

## Contact Map

```bash
python examples/use_case_3_contact_map.py \
  --model "$CONTACTMAP_MODEL" \
  --sequence GGCTAGCTAGCTAGCTAGCTAGCTAGCTAGC \
  --device cpu \
  --output-dir results/contactmap
```

Outputs are `contact_map.json`, `contact_map.npy`, and `contact_map.png`.

## Training

Dry-run the documented training entrypoints:

```bash
python scripts/pretrain_model.py --input examples/data/train_data --dry_run
python scripts/predict_secondary_structure.py --input examples/data/secstr_data.csv --dry_run
```

Fixture-scale CUDA training:

```bash
python scripts/pretrain_model.py \
  --input examples/data/train_data \
  --output results/pretrain-fixture.pt \
  --config configs/pretrain_fixture_gpu.json \
  --epochs 1 --batch_size 1
```

```bash
python scripts/predict_secondary_structure.py \
  --input examples/data/secstr_data.csv \
  --output results/secstr-fixture.ckpt \
  --config configs/secstr_fixture_gpu.json \
  --epochs 1 --batch_size 1
```

These fixture commands validate the full training path. A paper-scale
reproduction additionally requires the authors' processed benchmark datasets
and exact train/validation splits.

## MCP Server

Run the server directly:

```bash
python src/server.py
```

Register with Claude Code:

```bash
claude mcp add --scope user NucleicBERT \
  -e NUCLEICBERT_REPO="$NUCLEICBERT_REPO" \
  -- "$PWD/.venv/bin/python" "$PWD/src/server.py"
```

Register in an isolated Gemini project workspace:

```bash
GEMINI_CLI_TRUST_WORKSPACE=true gemini mcp add --scope project --trust \
  -e NUCLEICBERT_REPO="$NUCLEICBERT_REPO" \
  -e MPLCONFIGDIR="$MPLCONFIGDIR" \
  nucleicbert_mcp "$PWD/.venv/bin/python" "$PWD/src/server.py"
```

Client registration is optional. It does not change the model path variables
inside an already-running server.

## MCP Tools

### Synchronous

| Tool | Purpose |
|---|---|
| `analyze_rna_sequence` | Embeddings, attention, composition, and sequence summary |
| `generate_saliency_map` | Gradient, integrated-gradient, and attention saliency |
| `predict_structure_single` | Secondary-structure prediction |
| `validate_rna_sequence` | RNA alphabet and composition validation |
| `list_available_configs` | List bundled configuration files |

`analyze_rna_sequence` honors `include_embeddings`, `include_attention`, and
`include_composition` independently.

### Asynchronous

| Tool | Purpose |
|---|---|
| `submit_pretrain_model` | Submit masked-language-model training |
| `submit_train_structure_model` | Submit secondary-structure fine-tuning |
| `submit_batch_analysis` | Submit batch inference |
| `get_job_status` | Read job state |
| `get_job_result` | Read a validated result artifact |
| `get_job_log` | Read a bounded log tail |
| `cancel_job` | Cancel a pending or running job |
| `list_jobs` | List jobs |

## Tests

```bash
python -m pytest -q
```

## Troubleshooting

If the upstream source is not found:

```bash
export NUCLEICBERT_REPO="/absolute/path/to/NucleicBERT"
python -c "from scripts.lib.model_config import resolve_upstream_repo; print(resolve_upstream_repo())"
```

If CUDA is not available:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

If a model file cannot be loaded, verify its size and MD5 against the table
above before changing loader behavior.

## Data And Licensing

- Upstream code: Apache-2.0.
- Model weights: Zenodo record `10.5281/zenodo.16989562`, Apache-2.0.
- Pretraining and benchmark data are external resources; processed benchmark
  datasets and exact splits are not part of this repository.
