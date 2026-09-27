# Demo Data for NucleicBERT Examples

This directory contains sample data files for testing and demonstrating the NucleicBERT use cases.

## Files Overview

### Sequence Data
- `sample_sequences.txt` - Collection of diverse RNA sequences for general testing
- `masked_sequences.txt` - RNA sequences with [MASK] tokens for masked language modeling tasks

### Structure Data
- `secondary_structure_sample.txt` - Sample sequences with dot-bracket secondary structure annotations
- `contact_map_sample.csv` - Example contact map data for structure prediction tasks

### Model Configuration
- `noncoding_seqs.json` - Tokenizer configuration file for RNA sequences
- `configs/` - Directory containing YAML configuration files for different tasks
  - `pretrain.yml` - Pre-training configuration
  - `secstr.yml` - Secondary structure prediction configuration
  - `contactmap.yml` - Contact map prediction configuration
  - `splicesite.yml` - Splice site prediction configuration
  - `fitness.yml` - Fitness prediction configuration
  - `shuffle.yml` - Sequence shuffling task configuration

## Usage Examples

### Basic Sequence Analysis
```bash
python use_case_4_general_inference.py \
    --model_path path/to/model.pt \
    --tokenizer examples/data/noncoding_seqs.json \
    --sequence_file examples/data/sample_sequences.txt \
    --analyze
```

### Masked Token Prediction
```bash
python use_case_4_general_inference.py \
    --model_path path/to/model.pt \
    --tokenizer examples/data/noncoding_seqs.json \
    --masked_sequence "GAUCGCUGAUGCUACGCUGCA[MASK]CGACUG"
```

### Secondary Structure Prediction
```bash
python use_case_2_secondary_structure.py \
    --config examples/data/configs/secstr.yml \
    --sequence_file examples/data/sample_sequences.txt \
    --inference \
    --model_path path/to/secstr_model.pt
```

### Saliency Analysis
```bash
python use_case_5_saliency_analysis.py \
    --model_path path/to/model.pt \
    --tokenizer examples/data/noncoding_seqs.json \
    --sequence_file examples/data/sample_sequences.txt \
    --methods gradient attention \
    --visualize
```

## Data Formats

### Sequence Files
Sequences can be provided in FASTA format or as plain text:
```
>Sequence_name
AUGCUAGCUAGCAUUG...
```
or simply:
```
AUGCUAGCUAGCAUUG...
```

### Secondary Structure Format
```
>sequence_name
SEQUENCE
STRUCTURE_IN_DOT_BRACKET_NOTATION
```

### Contact Map Format
CSV file with columns: position_i, position_j, contact_probability
```
1,10,0.95
2,9,0.92
...
```

## Notes

- All RNA sequences use standard nucleotide notation (A, U, G, C)
- Sequences are case-insensitive but will be converted to uppercase
- T nucleotides will be automatically converted to U for RNA analysis
- The tokenizer expects single-character nucleotides
- Maximum sequence length is typically 512-1024 tokens depending on the model configuration