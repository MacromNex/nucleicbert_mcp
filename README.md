# NucleicBERT MCP

> RNA sequence analysis and modeling toolkit with NucleicBERT models via MCP (Model Context Protocol)

## Table of Contents
- [Overview](#overview)
- [Installation](#installation)
- [Local Usage (Scripts)](#local-usage-scripts)
- [MCP Server Installation](#mcp-server-installation)
- [Using with Claude Code](#using-with-claude-code)
- [Using with Gemini CLI](#using-with-gemini-cli)
- [Available Tools](#available-tools)
- [Examples](#examples)
- [Troubleshooting](#troubleshooting)

## Overview

NucleicBERT MCP provides comprehensive RNA sequence analysis using BERT-based transformer models specifically trained for nucleic acid sequences. This toolkit enables researchers to perform advanced RNA analysis including sequence modeling, secondary structure prediction, saliency analysis, and model training - all accessible through both command-line scripts and MCP server integration.

### Features
- **RNA Sequence Analysis**: Comprehensive analysis with embeddings, attention patterns, and composition statistics
- **Structure Prediction**: Secondary structure prediction using dot-bracket notation
- **Saliency Analysis**: Model interpretability through gradient-based and attention-based importance scoring
- **Model Training**: Pre-training and fine-tuning of NucleicBERT models on custom datasets
- **Batch Processing**: Efficient processing of multiple sequence files
- **MCP Integration**: Seamless integration with Claude Code and other MCP clients

### Directory Structure
```
./
├── README.md               # This file
├── env/                    # Conda environment (Python 3.10)
├── src/
│   ├── server.py           # MCP server with 13 tools
│   └── jobs/               # Job management system
├── scripts/
│   ├── general_inference.py      # RNA sequence analysis
│   ├── saliency_analysis.py      # Interpretability analysis
│   ├── predict_secondary_structure.py  # Structure prediction
│   ├── pretrain_model.py          # Model training
│   └── lib/                       # Shared utilities
├── examples/
│   └── data/               # Demo sequences and configurations
├── configs/                # JSON configuration files
└── repo/                   # Original NucleicBERT repository
```

---

## Installation

### Prerequisites
- Conda or Mamba (mamba recommended for faster installation)
- Python 3.10+
- 4GB+ RAM for inference, 8GB+ for training
- Optional: CUDA-compatible GPU for training acceleration

### Quick Setup

The easiest way to set up the environment is using the provided setup script:

```bash
cd nucleicbert_mcp
bash quick_setup.sh
```

This will automatically create the environment and install all dependencies.

### Manual Installation (Alternative)

If you prefer manual installation:

```bash
# Create conda environment
mamba create -p ./env python=3.10 -y
mamba activate ./env

# Install core dependencies
pip install -r repo/NucleicBERT/requirements.txt

# Install MCP dependencies
pip install fastmcp loguru --ignore-installed
```

---

## Local Usage (Scripts)

You can use the scripts directly without MCP for local processing.

### Available Scripts

| Script | Description | Estimated Runtime |
|--------|-------------|-------------------|
| `scripts/general_inference.py` | Comprehensive RNA sequence analysis | 1-2 minutes |
| `scripts/saliency_analysis.py` | Interpretability and importance analysis | 2-3 minutes |
| `scripts/predict_secondary_structure.py` | RNA secondary structure prediction | 30 seconds |
| `scripts/pretrain_model.py` | Train custom NucleicBERT models | 30+ minutes |

### Script Examples

#### General RNA Analysis

```bash
# Activate environment
mamba activate ./env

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

**Parameters:**
- `--model, -m`: Path to trained NucleicBERT model (.pt/.pth file) (required)
- `--sequence, -s`: Single RNA sequence (A, U, G, C nucleotides) (optional)
- `--sequence_file, -f`: File with multiple sequences (txt/fasta format) (optional)
- `--output, -o`: Output file path for results (default: stdout)
- `--config, -c`: Configuration file (default: configs/inference_config.json)

#### Saliency Analysis

```bash
# Generate saliency maps for model interpretability
python scripts/saliency_analysis.py \
  --model models/nucleicbert.pt \
  --sequence_file examples/data/sample_sequences.txt \
  --methods gradient attention integrated_gradients \
  --visualize \
  --output results/saliency_analysis.json
```

**Parameters:**
- `--model, -m`: Path to trained NucleicBERT model (required)
- `--sequence, -s`: Single RNA sequence (optional)
- `--sequence_file, -f`: File with multiple sequences (optional)
- `--methods`: Analysis methods ["gradient", "integrated_gradients", "attention"] (default: ["gradient", "attention"])
- `--visualize`: Generate visualization plots (default: False)
- `--output, -o`: Output file path (optional)

#### Secondary Structure Prediction

```bash
# Predict RNA secondary structure
python scripts/predict_secondary_structure.py \
  --model models/structure_model.pt \
  --sequence GUCUAGGUAGUGGUUAGCAGGCUC \
  --output results/structure_prediction.json
```

**Parameters:**
- `--model, -m`: Path to trained structure model (.pt/.pth file) (required)
- `--sequence, -s`: RNA sequence (A, U, G, C nucleotides) (required)
- `--output, -o`: Output file path (optional)

---

## MCP Server Installation

### Option 1: Using fastmcp (Recommended)

```bash
# Install MCP server for Claude Code
fastmcp install src/server.py --name NucleicBERT
```

### Option 2: Manual Installation for Claude Code

```bash
# Add MCP server to Claude Code
claude mcp add NucleicBERT -- $(pwd)/env/bin/python $(pwd)/src/server.py

# Verify installation
claude mcp list
```

### Option 3: Configure in settings.json

Add to `~/.claude/settings.json`:

```json
{
  "mcpServers": {
    "NucleicBERT": {
      "command": "/home/xux/Desktop/NucleicMCP/NucleicMCP/tool-mcps/nucleicbert_mcp/env/bin/python",
      "args": ["/home/xux/Desktop/NucleicMCP/NucleicMCP/tool-mcps/nucleicbert_mcp/src/server.py"]
    }
  }
}
```

---

## Using with Claude Code

After installing the MCP server, you can use it directly in Claude Code.

### Quick Start

```bash
# Start Claude Code
claude
```

### Example Prompts

#### Tool Discovery
```
What NucleicBERT tools are available?
```

#### Basic RNA Analysis
```
Use analyze_rna_sequence with:
- model_file: "models/nucleicbert.pt"
- sequence: "GGGGAAAACCCC"
- include_attention: true
```

#### File-Based Analysis
```
Analyze RNA sequences from @examples/data/sample_sequences.txt using model @models/nucleicbert.pt
```

#### Structure Prediction
```
Predict secondary structure for sequence GUCUAGGUAGUGGUUAGCAGGCUC using model @models/structure_model.pt
```

#### Long-Running Training (Submit API)
```
Submit model training with:
- input_file: @examples/data/sample_sequences.txt
- epochs: 5
- job_name: "test_training"
```

#### Batch Processing
```
Submit batch analysis for files:
- @examples/data/sample_sequences.txt
- @examples/data/secondary_structure_sample.txt
using model @models/nucleicbert.pt
```

### Using @ References

In Claude Code, use `@` to reference files and directories:

| Reference | Description |
|-----------|-------------|
| `@examples/data/sample_sequences.txt` | Reference sample RNA sequences |
| `@configs/default_config.json` | Reference configuration file |
| `@models/nucleicbert.pt` | Reference model file |
| `@results/` | Reference output directory |

---

## Using with Gemini CLI

### Configuration

Add to `~/.gemini/settings.json`:

```json
{
  "mcpServers": {
    "NucleicBERT": {
      "command": "/home/xux/Desktop/NucleicMCP/NucleicMCP/tool-mcps/nucleicbert_mcp/env/bin/python",
      "args": ["/home/xux/Desktop/NucleicMCP/NucleicMCP/tool-mcps/nucleicbert_mcp/src/server.py"]
    }
  }
}
```

### Example Prompts

```bash
# Start Gemini CLI
gemini

# Example prompts (same as Claude Code)
> What tools are available from NucleicBERT?
> Analyze RNA sequence GGGGAAAACCCC with general analysis
> Generate saliency map for sequence in examples/data/sample_sequences.txt
```

---

## Available Tools

### Quick Operations (Sync API)

These tools return results immediately (< 10 minutes):

| Tool | Description | Runtime | Parameters |
|------|-------------|---------|------------|
| `analyze_rna_sequence` | Comprehensive RNA analysis with embeddings and attention | ~2 min | model_file, sequence/sequence_file, include_* flags |
| `generate_saliency_map` | Model interpretability analysis | ~2 min | model_file, sequence/sequence_file, methods, visualize |
| `predict_structure_single` | RNA secondary structure prediction | ~30 sec | model_file, sequence |

### Long-Running Tasks (Submit API)

These tools return a job_id for tracking (> 10 minutes):

| Tool | Description | Runtime | Parameters |
|------|-------------|---------|------------|
| `submit_pretrain_model` | Pre-train NucleicBERT model on custom data | 30+ min | input_file, epochs, batch_size, learning_rate |
| `submit_train_structure_model` | Train structure prediction model | 10+ min | input_file (CSV format), training parameters |
| `submit_batch_analysis` | Process multiple files with chosen analysis | Variable | model_file, input_files, analysis_type |

### Job Management Tools

| Tool | Description |
|------|-------------|
| `get_job_status` | Check job progress and current status |
| `get_job_result` | Retrieve results when job is completed |
| `get_job_log` | View execution logs and debugging info |
| `cancel_job` | Cancel a running job |
| `list_jobs` | List all submitted jobs with status |

### Utility Tools

| Tool | Description |
|------|-------------|
| `validate_rna_sequence` | Validate RNA sequence format and composition |
| `list_available_configs` | Show available configuration files |

---

## Examples

### Example 1: RNA Sequence Analysis

**Goal:** Analyze RNA sequences for embeddings, attention patterns, and composition

**Using Script:**
```bash
python scripts/general_inference.py \
  --model models/nucleicbert.pt \
  --sequence_file examples/data/sample_sequences.txt \
  --output results/analysis.json
```

**Using MCP (in Claude Code):**
```
Use analyze_rna_sequence to process @examples/data/sample_sequences.txt with model @models/nucleicbert.pt, include all analysis types
```

**Expected Output:**
- Sequence embeddings (768-dimensional vectors)
- Attention weights across 12 layers and 12 heads
- Nucleotide composition statistics
- Model confidence scores

### Example 2: Model Interpretability Analysis

**Goal:** Generate saliency maps to understand which nucleotides are important for model predictions

**Using Script:**
```bash
python scripts/saliency_analysis.py \
  --model models/nucleicbert.pt \
  --sequence_file examples/data/sample_sequences.txt \
  --methods gradient attention integrated_gradients \
  --visualize \
  --config configs/saliency_config.json
```

**Using MCP (in Claude Code):**
```
Generate saliency map for @examples/data/sample_sequences.txt using:
- model_file: @models/nucleicbert.pt
- methods: ["gradient", "attention", "integrated_gradients"]
- visualize: true
```

**Expected Output:**
- Per-nucleotide importance scores
- Gradient-based saliency maps
- Attention-based importance rankings
- Visualization plots (if requested)

### Example 3: Structure Prediction Workflow

**Goal:** Predict RNA secondary structure in dot-bracket notation

**Using Script:**
```bash
python scripts/predict_secondary_structure.py \
  --model models/structure_model.pt \
  --sequence GUCUAGGUAGUGGUUAGCAGGCUCAUGCUCCGUCGGCGUCAGACCGGAACUGGUGCGGUUCGAAUCUCGCCCCUGGACU
```

**Using MCP (in Claude Code):**
```
Predict secondary structure for sequence GUCUAGGUAGUGGUUAGCAGGCUCAUGCUCCGUCGGCGUCAGACCGGAACUGGUGCGGUUCGAAUCUCGCCCCUGGACU using model @models/structure_model.pt
```

**Expected Output:**
- Dot-bracket structure notation: `.(((.(................................(.............)...................).)))..`
- Base pair predictions with confidence scores
- Structure summary statistics

### Example 4: Batch Processing

**Goal:** Process multiple RNA files with the same analysis

**Using MCP (in Claude Code):**
```
Submit batch analysis for files:
- @examples/data/sample_sequences.txt
- @examples/data/secondary_structure_sample.txt
- @examples/data/masked_sequences.txt
using model @models/nucleicbert.pt with saliency analysis
```

**Workflow:**
1. Job submitted with unique ID
2. Monitor progress: `get_job_status("job_id")`
3. View logs: `get_job_log("job_id")`
4. Retrieve results: `get_job_result("job_id")`

### Example 5: Custom Model Training

**Goal:** Train a custom NucleicBERT model on specific RNA data

**Using MCP (in Claude Code):**
```
Submit pre-training job with:
- input_file: @examples/data/sample_sequences.txt
- epochs: 10
- batch_size: 4
- learning_rate: 5e-5
- job_name: "custom_rna_model"
```

**Training Process:**
1. Preprocesses RNA sequences with masking
2. Initializes or loads base BERT model
3. Trains using PyTorch Lightning framework
4. Saves model checkpoints and training metrics
5. Returns trained model path and performance metrics

---

## Demo Data

The `examples/data/` directory contains sample data for testing:

| File | Description | Use With | Format |
|------|-------------|----------|--------|
| `sample_sequences.txt` | 10 diverse RNA sequences (tRNA, mRNA, regulatory) | All analysis tools | FASTA-like |
| `masked_sequences.txt` | Sequences with [MASK] tokens for MLM testing | General inference | Plain text |
| `secondary_structure_sample.txt` | RNA sequences with dot-bracket structures | Structure prediction | Sequence + structure |
| `contact_map_sample.csv` | Example contact map data | Contact prediction | CSV |
| `noncoding_seqs.json` | Tokenizer configuration for RNA | Model loading | JSON |

### Sample Sequences Include:
- **tRNA-like**: `GUCUAGGUAGUGGUUAGCAGGCUCAUGCUCCGUCGGCGUCAGACCGGAACUGGUGCGGUUCGAAUCUCGCCCCUGGACU`
- **mRNA segment**: `AUGCUAGCUAGCAUUGGGUGUGAGCUGAUGCUAGCUAGCUAGCAUGAUCGAGCAUG...`
- **Short test**: `GGGGAAAACCCC`
- **Hairpin structure**: `GCGCAACCGUGCGCCCUGGGGCCACGGGCCCAGGGGCGCACGGUUGCGC`

---

## Configuration Files

The `configs/` directory contains JSON configuration templates:

| Config | Description | Key Parameters |
|--------|-------------|----------------|
| `default_config.json` | Global defaults and common settings | model_defaults, training_defaults, paths |
| `inference_config.json` | General analysis configuration | analysis_types, output_formats |
| `saliency_config.json` | Interpretability analysis parameters | saliency_methods, visualization_options |
| `secondary_structure_config.json` | Structure prediction setup | structure_types, evaluation_metrics |
| `pretrain_config.json` | Model training configuration | training_hyperparameters, data_processing |

### Configuration Example (default_config.json)

```json
{
  "global": {
    "tokenizer_file": "examples/data/noncoding_seqs.json",
    "device": "cpu",
    "logging_level": "INFO"
  },
  "model_defaults": {
    "vocab_size": 28,
    "hidden_size": 768,
    "num_attention_heads": 12,
    "max_length": 1024
  },
  "training_defaults": {
    "batch_size": 8,
    "learning_rate": 5e-5,
    "max_epochs": 10
  }
}
```

---

## Troubleshooting

### Environment Issues

**Problem:** Environment not found
```bash
# Recreate environment
mamba create -p ./env python=3.10 -y
mamba activate ./env
pip install -r repo/NucleicBERT/requirements.txt
pip install fastmcp loguru
```

**Problem:** Import errors
```bash
# Verify installation in environment
mamba activate ./env
python -c "import torch, transformers; print('Dependencies OK')"
python -c "from src.server import mcp; print('MCP server OK')"
```

**Problem:** Module not found errors
```bash
# Check Python path and module imports
cd /home/xux/Desktop/NucleicMCP/NucleicMCP/tool-mcps/nucleicbert_mcp
mamba activate ./env
python -c "import sys; print('\\n'.join(sys.path))"
```

### MCP Issues

**Problem:** Server not found in Claude Code
```bash
# Check MCP registration
claude mcp list

# Re-register if needed
claude mcp remove NucleicBERT
fastmcp install src/server.py --name NucleicBERT
```

**Problem:** Tools not working
```bash
# Test server directly
mamba activate ./env
python -c "
from src.server import mcp
print('Available tools:', list(mcp.list_tools().keys()))
"
```

**Problem:** Path resolution errors
```bash
# Verify all paths exist
ls -la examples/data/
ls -la configs/
ls -la scripts/
```

### Job Issues

**Problem:** Job stuck in pending
```bash
# Check job manager status
mamba activate ./env
python -c "
from src.jobs.manager import job_manager
print('Job queue:', job_manager.list_jobs())
"
```

**Problem:** Job failed with unclear error
```
# In Claude Code, get detailed logs
Use get_job_log with job_id "<job_id>" and tail 100 to see full error details
```

**Problem:** Training jobs failing
```bash
# Check training data format
head -5 examples/data/sample_sequences.txt
# Verify model can load
python -c "import torch; model = torch.load('models/nucleicbert.pt', map_location='cpu')"
```

### Performance Issues

**Problem:** Analysis taking too long
- Reduce sequence length (max_length parameter)
- Use CPU instead of GPU for small sequences
- Disable attention analysis for faster results

**Problem:** Out of memory errors
- Reduce batch size in configuration
- Use smaller model or sequence chunks
- Monitor memory usage: `htop` or `nvidia-smi`

### Data Format Issues

**Problem:** Sequence validation errors
```
# Use validation tool first
Use validate_rna_sequence with sequence "YOUR_SEQUENCE"
```

**Problem:** Invalid RNA characters
- Ensure only A, U, G, C nucleotides (not T)
- Remove whitespace and special characters
- Use uppercase letters consistently

---

## Development

### Running Tests

```bash
# Activate environment
mamba activate ./env

# Test individual scripts
python scripts/general_inference.py --help
python scripts/saliency_analysis.py --help

# Test MCP server
fastmcp dev src/server.py
```

### Starting Dev Server

```bash
# Run MCP server in development mode
mamba activate ./env
fastmcp dev src/server.py

# Test with MCP client
python -c "
from src.server import mcp
print('Server ready with tools:', len(list(mcp.list_tools().keys())))
"
```

### Adding New Tools

1. Create script in `scripts/` directory
2. Add function wrapper in `src/server.py`
3. Add tool documentation and error handling
4. Test with `fastmcp dev src/server.py`

---

## License

MIT License - See original NucleicBERT repository for details.

## Credits

Based on [NucleicBERT](https://github.com/Thilomineth/NucleicBERT) by the original research team.
MCP integration developed for enhanced RNA sequence analysis workflows.

---

## Quick Reference

### Essential Commands
```bash
# Environment setup
mamba activate ./env

# MCP installation
fastmcp install src/server.py --name NucleicBERT

# Start Claude Code
claude

# Common prompts
"What NucleicBERT tools are available?"
"Analyze RNA sequence GGGGAAAACCCC"
"Process @examples/data/sample_sequences.txt"
"Submit training job with @examples/data/sample_sequences.txt"
```

### File Paths for @ References
- Data: `@examples/data/sample_sequences.txt`
- Config: `@configs/default_config.json`
- Results: `@results/analysis.json`
- Models: `@models/nucleicbert.pt`