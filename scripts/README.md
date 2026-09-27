# NucleicBERT MCP Scripts

Clean, self-contained scripts extracted from use cases for MCP tool wrapping.

## Design Principles

1. **Minimal Dependencies**: Only essential packages imported (torch, transformers, pytorch_lightning, etc.)
2. **Self-Contained**: Functions inlined where possible, repo dependencies are optional with fallbacks
3. **Configurable**: Parameters in config files, not hardcoded
4. **MCP-Ready**: Each script has a main function ready for MCP wrapping

## Scripts Overview

| Script | Description | Repo Dependent | Config | MCP Priority |
|--------|-------------|----------------|--------|--------------|
| `general_inference.py` | Analyze sequences with NucleicBERT | No (fallback) | `configs/inference_config.json` | 🔥 High |
| `saliency_analysis.py` | Generate interpretability analysis | No (fallback) | `configs/saliency_config.json` | 🔥 High |
| `predict_secondary_structure.py` | Predict RNA structure | Yes (fallback) | `configs/secondary_structure_config.json` | ⚠️ Medium |
| `pretrain_model.py` | Train NucleicBERT models | Yes (fallback) | `configs/pretrain_config.json` | ⚠️ Lower |

## Quick Start

### Prerequisites

```bash
# Activate environment (prefer mamba over conda)
mamba activate ./env  # or: conda activate ./env
```

### Running Scripts

#### 1. General Inference (Most MCP-Ready)

```bash
# Analyze single sequence
python scripts/general_inference.py \
  --model models/nucleicbert.pt \
  --sequence GGGGAAAACCCC \
  --output results/analysis.json

# Analyze sequences from file
python scripts/general_inference.py \
  --model models/nucleicbert.pt \
  --sequence_file examples/data/sample_sequences.txt \
  --output results/batch_analysis.json
```

#### 2. Saliency Analysis (Interpretability)

```bash
# Basic saliency analysis
python scripts/saliency_analysis.py \
  --model models/nucleicbert.pt \
  --sequence GGGGAAAACCCC \
  --output results/saliency.json

# With visualizations
python scripts/saliency_analysis.py \
  --model models/nucleicbert.pt \
  --sequence GGGGAAAACCCC \
  --visualize \
  --output results/saliency.json
```

#### 3. Secondary Structure Prediction

```bash
# Train a model
python scripts/predict_secondary_structure.py \
  --input examples/data/secstr_data.csv \
  --output models/secstr_model.pt \
  --epochs 5

# Predict single sequence
python scripts/predict_secondary_structure.py \
  --predict GGGGAAAACCCC \
  --model models/secstr_model.pt \
  --output results/prediction.csv
```

#### 4. Model Pre-training

```bash
# Train a model
python scripts/pretrain_model.py \
  --input examples/data/train_data \
  --output models/pretrained.pt \
  --epochs 10 \
  --batch_size 8
```

## Configuration

### Using Configuration Files

```bash
# Use specific config file
python scripts/general_inference.py \
  --model models/nucleicbert.pt \
  --sequence GGGGAAAACCCC \
  --config configs/inference_config.json

# Override specific parameters
python scripts/pretrain_model.py \
  --input examples/data/train_data \
  --config configs/pretrain_config.json \
  --epochs 5 \
  --batch_size 4
```

### Available Config Files

- `configs/inference_config.json` - General inference settings
- `configs/saliency_config.json` - Saliency analysis parameters
- `configs/secondary_structure_config.json` - Structure prediction setup
- `configs/pretrain_config.json` - Model training configuration
- `configs/default_config.json` - Global defaults

## For MCP Integration

Each script exports a main function that can be wrapped as an MCP tool:

```python
# Import the main functions
from scripts.general_inference import run_general_inference
from scripts.saliency_analysis import run_saliency_analysis
from scripts.predict_secondary_structure import run_predict_secondary_structure

# MCP tool wrapper examples
@mcp.tool()
def analyze_rna_sequence(model_path: str, sequence: str, output_file: str = None):
    """Analyze RNA sequence with NucleicBERT."""
    return run_general_inference(model_path, sequence=sequence, output_file=output_file)

@mcp.tool()
def generate_saliency_map(model_path: str, sequence: str, methods: list = None, visualize: bool = False):
    """Generate saliency analysis for RNA sequence interpretability."""
    return run_saliency_analysis(model_path, sequence=sequence, methods=methods, visualize=visualize)

@mcp.tool()
def predict_structure(model_path: str, sequence: str):
    """Predict RNA secondary structure."""
    return run_predict_secondary_structure(model_file=model_path, predict_sequence=sequence)
```

## Shared Library

Common functions are in `scripts/lib/`:

- `lib/io.py` - File loading/saving (JSON, CSV, sequences)
- `lib/utils.py` - General utilities (validation, logging, composition analysis)

```python
# Example usage
from scripts.lib.io import load_sequences, save_json
from scripts.lib.utils import get_nucleotide_composition, validate_sequence

sequences = load_sequences("data/sequences.txt")
comp = get_nucleotide_composition(sequences[0])
save_json(comp, "results/composition.json")
```

## Dependencies

### Essential Packages (Required)
```
torch>=1.9.0
pytorch_lightning>=1.5.0
transformers>=4.15.0
numpy>=1.21.0
pandas>=1.3.0
matplotlib>=3.5.0
seaborn>=0.11.0
```

### Optional Packages (Enhanced Functionality)
```
# For repo integration (better performance)
# Install by placing NucleicBERT repo in repo/NucleicBERT/
```

### Dependency Handling

All scripts include fallback mechanisms:

1. **Repo modules not available**: Use standard transformers models
2. **Optional packages missing**: Skip features gracefully
3. **Model files missing**: Provide clear error messages
4. **Input format issues**: Attempt to parse with fallbacks

## Testing

### Dry Run Mode

Test configuration without running models:

```bash
python scripts/pretrain_model.py --input examples/data/train_data --dry_run
python scripts/predict_secondary_structure.py --input examples/data/secstr_data.csv --dry_run
```

### Smoke Tests

Quick functionality tests:

```bash
# Test CLI parsing
python scripts/general_inference.py --help
python scripts/saliency_analysis.py --help

# Test configuration loading
python scripts/general_inference.py --model fake.pt --sequence AAAA --config configs/inference_config.json --dry_run
```

## Performance Tips

1. **Use CPU for small sequences** (< 500 nucleotides)
2. **Enable CUDA for large batches** (add `--device cuda`)
3. **Reduce batch size if memory issues** (add `--batch_size 2`)
4. **Use dry_run mode** for testing configurations

## Troubleshooting

### Common Issues

1. **ModuleNotFoundError**:
   ```bash
   # Activate the conda environment
   mamba activate ./env
   ```

2. **Model file not found**:
   ```bash
   # Use absolute paths or check file exists
   ls -la models/nucleicbert.pt
   ```

3. **Tokenizer not found**:
   ```bash
   # Check tokenizer file exists
   ls -la examples/data/noncoding_seqs.json
   ```

4. **Memory errors**:
   ```bash
   # Reduce batch size or sequence length
   python scripts/script.py --batch_size 2 --max_length 512
   ```

### Debug Mode

Enable verbose logging:

```bash
export PYTHONPATH="."
python scripts/general_inference.py --model models/nucleicbert.pt --sequence AAAA --config configs/inference_config.json
```

## File Formats

### Supported Input Formats

- **Sequences**: `.txt`, `.fasta`, `.fa`
- **Structures**: `.csv` (sequence,structure columns)
- **Models**: `.pt`, `.pth`, `.ckpt`
- **Configs**: `.json`, `.yaml`, `.yml`

### Output Formats

- **Analysis results**: JSON format
- **Model checkpoints**: PyTorch format
- **Visualizations**: PNG format
- **Predictions**: CSV format

## Script Architecture

Each script follows this pattern:

```python
# 1. Essential imports only
import torch
import transformers
# ...

# 2. Default configuration
DEFAULT_CONFIG = {...}

# 3. Inlined utility functions
def load_data(...): ...
def process_data(...): ...

# 4. Lazy repo module loading with fallbacks
def get_repo_modules(): ...

# 5. Main processing function
def run_<script_name>(...): ...

# 6. CLI interface
def main(): ...
```

This makes each script:
- **Self-contained** - minimal external dependencies
- **Configurable** - JSON config files
- **Testable** - dry run modes
- **MCP-ready** - clean function interfaces

## Next Steps

These scripts are ready for Step 6: MCP tool integration. See `reports/step5_scripts.md` for detailed analysis and MCP wrapping guidance.