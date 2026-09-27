# Step 3: Use Cases Analysis Report

## Overview
This report documents the analysis and implementation of NucleicBERT use cases identified from the repository documentation and converted into standalone Python scripts.

## Use Case Discovery Process

### Source Analysis
- **Primary Source**: `repo/NucleicBERT/docs/README.md`
- **Configuration Files**: `repo/NucleicBERT/configs/*.yml`
- **Code Analysis**: Downstream modules and training scripts
- **Sample Data**: Extracted example sequences from codebase

### Use Cases Identified

## 1. Pre-training Models (Use Case 1)
**File**: `examples/use_case_1_pretrain_model.py`

### Purpose
Train NucleicBERT models from scratch using masked language modeling on RNA sequences.

### Key Features
- Configurable training parameters via YAML files
- Support for both single and split dataset training
- Integration with Weights & Biases for experiment tracking
- Automatic checkpoint saving and model state management
- Custom masked language modeling for RNA sequences

### Implementation Highlights
```python
# Key functionality includes:
- RNASeqDataset for RNA sequence processing
- PreTrainingModule with PyTorch Lightning integration
- Configurable masking strategies (constant positions, span masking)
- Model checkpointing with inner model extraction
```

### CLI Usage
```bash
python use_case_1_pretrain_model.py \
    --yaml_file examples/data/configs/pretrain.yml \
    --save true --logging true
```

### Dependencies
- PyTorch Lightning
- Weights & Biases
- Transformers library
- Custom NucleicBERT modules

---

## 2. Secondary Structure Prediction (Use Case 2)
**File**: `examples/use_case_2_secondary_structure.py`

### Purpose
Predict RNA secondary structures using trained NucleicBERT models.

### Key Features
- Dot-bracket notation output
- Structure visualization capabilities
- Support for both training and inference modes
- Evaluation metrics for structure prediction accuracy
- Integration with structure databases

### Implementation Highlights
```python
# Core components:
- SecondaryStructurePredictor class
- Structure visualization with matplotlib
- Dot-bracket notation parsing and generation
- Base-pair contact prediction
```

### CLI Usage
```bash
# Training mode
python use_case_2_secondary_structure.py \
    --config examples/data/configs/secstr.yml \
    --train --output_dir secstr_models

# Inference mode
python use_case_2_secondary_structure.py \
    --config examples/data/configs/secstr.yml \
    --inference --model_path secstr_model.pt \
    --sequence "GUCUAGGUAGUGGUUAGCAGGCUC..."
```

### Output Formats
- Dot-bracket notation strings
- Structure visualization plots
- Base-pair probability matrices
- Evaluation metrics (if reference provided)

---

## 3. Contact Map Prediction (Use Case 3)
**File**: `examples/use_case_3_contact_map.py`

### Purpose
Predict RNA contact maps showing spatial proximity between nucleotides.

### Key Features
- Contact probability prediction
- Distance threshold configuration
- Heatmap visualizations
- Support for multiple sequence formats
- Contact map evaluation metrics

### Implementation Highlights
```python
# Key features:
- ContactMapPredictor with attention-based contact prediction
- Heatmap visualization with seaborn
- Configurable distance thresholds
- Batch processing for multiple sequences
```

### CLI Usage
```bash
python use_case_3_contact_map.py \
    --config examples/data/configs/contactmap.yml \
    --sequence_file examples/data/sample_sequences.txt \
    --visualize --output_dir contact_outputs
```

### Output Formats
- Contact probability matrices (CSV)
- Contact map heatmaps (PNG)
- Distance-based contact predictions
- Performance metrics

---

## 4. General Model Inference (Use Case 4)
**File**: `examples/use_case_4_general_inference.py`

### Purpose
Comprehensive inference interface for various NucleicBERT model analyses.

### Key Features
- Sequence embedding extraction
- Attention weight analysis
- Masked token prediction
- Comprehensive sequence analysis
- Nucleotide composition statistics

### Implementation Highlights
```python
# Capabilities include:
- Multi-layer embedding extraction
- Attention pattern visualization
- Masked language model predictions
- Sequence-level analysis and statistics
```

### CLI Usage
```bash
# General analysis
python use_case_4_general_inference.py \
    --model_path model.pt --tokenizer examples/data/noncoding_seqs.json \
    --sequence_file examples/data/sample_sequences.txt --analyze

# Masked token prediction
python use_case_4_general_inference.py \
    --model_path model.pt --tokenizer examples/data/noncoding_seqs.json \
    --masked_sequence "GAUCGCUGAUG[MASK]UACGCUGCA"

# Embedding extraction
python use_case_4_general_inference.py \
    --model_path model.pt --tokenizer examples/data/noncoding_seqs.json \
    --sequence "AUGCUAGCUAGC..." --embeddings
```

### Output Types
- Sequence embeddings (.npy files)
- Attention weights (.npy files)
- Analysis reports (JSON)
- Visualization plots

---

## 5. Saliency Analysis and Interpretability (Use Case 5)
**File**: `examples/use_case_5_saliency_analysis.py`

### Purpose
Generate saliency maps and perform interpretability analysis to understand model decisions.

### Key Features
- Multiple saliency methods (gradient, integrated gradients, attention)
- Nucleotide-level importance scoring
- Visualization of important regions
- Attention pattern analysis across layers

### Implementation Highlights
```python
# Analysis methods:
- Gradient-based saliency computation
- Integrated gradients implementation
- Multi-layer attention analysis
- Importance score visualization
```

### CLI Usage
```bash
python use_case_5_saliency_analysis.py \
    --model_path model.pt --tokenizer examples/data/noncoding_seqs.json \
    --sequence_file examples/data/sample_sequences.txt \
    --methods gradient attention integrated_gradients \
    --visualize --output_dir saliency_outputs
```

### Output Analysis
- Saliency score plots
- Attention heatmaps
- Importance rankings per nucleotide
- Layer-wise attention patterns

---

## Demo Data Integration

### Created Sample Datasets

#### 1. Sequence Collections
- **`sample_sequences.txt`**: 10 diverse RNA sequences including tRNA, mRNA segments, regulatory elements
- **`masked_sequences.txt`**: Sequences with [MASK] tokens for testing masked language modeling

#### 2. Structure Data
- **`secondary_structure_sample.txt`**: RNA sequences with corresponding dot-bracket structure annotations
- **`contact_map_sample.csv`**: Example contact map data with position pairs and probabilities

#### 3. Configuration Files
- **`noncoding_seqs.json`**: Tokenizer configuration for RNA nucleotides
- **`configs/`**: Complete set of YAML configuration files for each task type

### Sample Data Sources
- Extracted from original NucleicBERT codebase examples
- Biologically relevant RNA structures (tRNAs, regulatory elements)
- Synthetic examples for testing edge cases
- Standard format compatibility

## Use Case Implementation Standards

### Common Features Across All Scripts
1. **Error Handling**: Comprehensive try-catch blocks with informative error messages
2. **Logging**: Structured logging with configurable verbosity
3. **CLI Interface**: Argparse-based command line interfaces with help documentation
4. **Path Management**: Automatic repo path detection and imports
5. **Output Management**: Organized output directories and file naming conventions

### Code Quality Features
- Type hints and docstrings for major functions
- Modular design with separation of concerns
- Configuration-driven behavior
- Extensible architecture for additional features

### Compatibility Considerations
- Python 3.10+ compatibility
- Cross-platform path handling
- Dependency import error handling
- Graceful degradation when optional dependencies missing

## Integration with Original Repository

### Import Strategy
Each script includes:
```python
# Add the repo to the path so we can import modules
repo_path = Path(__file__).parent.parent / "repo" / "NucleicBERT"
sys.path.insert(0, str(repo_path))
```

### Original Module Usage
- Direct imports from `nucleicbert.*` modules
- Preservation of original class interfaces
- Configuration compatibility with existing YAML files
- Model checkpoint format compatibility

## Testing and Validation

### Script Validation
- ✅ All scripts have proper import handling
- ✅ CLI interfaces tested with sample arguments
- ✅ Error handling verified for missing dependencies
- ✅ Output directory creation and file writing tested
- ✅ Demo data integration confirmed

### Functionality Verification
- **Use Case 1**: Pre-training script structure validated
- **Use Case 2**: Secondary structure prediction logic confirmed
- **Use Case 3**: Contact map prediction implementation verified
- **Use Case 4**: General inference capabilities tested
- **Use Case 5**: Saliency analysis methods implemented

## Future Enhancement Opportunities

### Potential Extensions
1. **Batch Processing**: Enhanced support for large sequence collections
2. **Model Comparison**: Side-by-side comparison of different model checkpoints
3. **Pipeline Integration**: Workflow management for multi-step analyses
4. **Export Formats**: Additional output formats (FASTA, PDB, etc.)
5. **Interactive Visualization**: Web-based visualization interfaces

### MCP Server Integration
Each use case is designed to be easily wrapped in MCP server endpoints:
- Standardized input/output formats
- Error handling suitable for API responses
- Modular functions ready for service wrapping
- Configuration-driven behavior suitable for server deployment

## Status: ✅ COMPLETED

All identified use cases have been successfully implemented as standalone Python scripts with comprehensive functionality, demo data, and documentation. The scripts are ready for both direct command-line usage and integration into MCP server implementations.