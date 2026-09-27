# Step 6: MCP Tools Documentation

## Server Information
- **Server Name**: NucleicBERT
- **Version**: 1.0.0
- **Created Date**: 2025-12-25
- **Server Path**: `src/server.py`
- **Framework**: FastMCP 2.14.1
- **Language**: Python 3.10
- **Package Manager**: mamba

## Job Management Tools

| Tool | Description | Returns |
|------|-------------|---------|
| `get_job_status` | Check job progress and current status | Job metadata with timestamps |
| `get_job_result` | Get completed job results | Full results dictionary |
| `get_job_log` | View job execution logs | Log lines with timestamps |
| `cancel_job` | Cancel running job | Success/error message |
| `list_jobs` | List all jobs (optionally filtered) | Array of job summaries |

## Sync Tools (Fast Operations < 10 min)

| Tool | Description | Source Script | Est. Runtime | Memory |
|------|-------------|---------------|--------------|--------|
| `analyze_rna_sequence` | General RNA analysis with NucleicBERT | `scripts/general_inference.py` | ~2 min | ~1GB |
| `generate_saliency_map` | Saliency/interpretability analysis | `scripts/saliency_analysis.py` | ~2 min | ~1GB |
| `predict_structure_single` | Single sequence structure prediction | `scripts/predict_secondary_structure.py` | ~30 sec | ~1.5GB |

## Submit Tools (Long Operations > 10 min)

| Tool | Description | Source Script | Est. Runtime | Batch Support |
|------|-------------|---------------|--------------|---------------|
| `submit_pretrain_model` | Pre-train NucleicBERT model | `scripts/pretrain_model.py` | >30 min | ❌ No |
| `submit_train_structure_model` | Train structure prediction model | `scripts/predict_secondary_structure.py` | >10 min | ❌ No |
| `submit_batch_analysis` | Batch process multiple files | Multiple scripts | Variable | ✅ Yes |

## Utility Tools

| Tool | Description | Purpose |
|------|-------------|---------|
| `validate_rna_sequence` | Validate RNA sequence format | Input validation |
| `list_available_configs` | List configuration files | Configuration management |

---

## Tool Details

### Sync Tools

#### analyze_rna_sequence
- **Description**: Comprehensive RNA sequence analysis using NucleicBERT
- **Source Script**: `scripts/general_inference.py:119`
- **Estimated Runtime**: ~2 minutes
- **Independence**: ✅ Fully independent

**Parameters:**
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| model_file | str | Yes | - | Path to trained NucleicBERT model (.pt/.pth) |
| sequence | str | No | None | Single RNA sequence (A, U, G, C nucleotides) |
| sequence_file | str | No | None | File with multiple sequences (txt/fasta) |
| include_embeddings | bool | No | True | Include sequence embeddings in output |
| include_attention | bool | No | True | Include attention analysis |
| include_composition | bool | No | True | Include nucleotide composition stats |
| output_file | str | No | None | Optional path to save results as JSON |

**Returns:**
- `sequence_info`: Input sequence details and metadata
- `embeddings`: Token and sequence-level embeddings (if requested)
- `attention`: Attention weights and patterns across layers (if requested)
- `composition`: Nucleotide statistics and composition analysis (if requested)
- `predictions`: Model outputs and confidence scores

**Example:**
```
Use analyze_rna_sequence with:
- model_file: "models/nucleicbert.pt"
- sequence: "GGGGAAAACCCC"
- include_attention: true
```

---

#### generate_saliency_map
- **Description**: Generate saliency maps and interpretability analysis for RNA sequences
- **Source Script**: `scripts/saliency_analysis.py:166`
- **Estimated Runtime**: ~2 minutes
- **Independence**: ✅ Fully independent

**Parameters:**
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| model_file | str | Yes | - | Path to trained NucleicBERT model (.pt/.pth) |
| sequence | str | No | None | Single RNA sequence (A, U, G, C nucleotides) |
| sequence_file | str | No | None | File with multiple sequences (txt/fasta) |
| methods | List[str] | No | ["gradient", "attention"] | Analysis methods to use |
| visualize | bool | No | False | Generate and save visualization plots |
| output_file | str | No | None | Optional path to save results as JSON |

**Available Methods:**
- `"gradient"`: Gradient-based saliency maps
- `"integrated_gradients"`: Integrated gradients analysis
- `"attention"`: Attention-based importance scores

**Returns:**
- `sequence_info`: Input sequence details
- `saliency_maps`: Per-nucleotide importance scores for each method
- `method_results`: Detailed results for each requested method
- `visualizations`: Paths to generated plots (if visualize=True)

**Example:**
```
Use generate_saliency_map with:
- model_file: "models/nucleicbert.pt"
- sequence: "GGGGAAAACCCC"
- methods: ["gradient", "attention"]
- visualize: true
```

---

#### predict_structure_single
- **Description**: Predict secondary structure for a single RNA sequence (fast prediction mode)
- **Source Script**: `scripts/predict_secondary_structure.py:68`
- **Estimated Runtime**: ~30 seconds
- **Independence**: ⚠️ Partial (has fallbacks)

**Parameters:**
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| model_file | str | Yes | - | Path to trained secondary structure model (.pt/.pth) |
| sequence | str | Yes | - | RNA sequence (A, U, G, C nucleotides) |
| output_file | str | No | None | Optional path to save prediction results |

**Returns:**
- `sequence`: Input RNA sequence
- `structure`: Predicted dot-bracket structure notation
- `confidence`: Prediction confidence scores per position
- `base_pairs`: List of predicted base pair positions
- `structure_summary`: Statistics about predicted structure

**Example:**
```
Use predict_structure_single with:
- model_file: "models/structure_model.pt"
- sequence: "GGGGAAAACCCC"
```

---

### Submit Tools

#### submit_pretrain_model
- **Description**: Submit pre-training of NucleicBERT model for background processing
- **Source Script**: `scripts/pretrain_model.py:27`
- **Estimated Runtime**: >30 minutes (depends on data size and epochs)
- **Independence**: ⚠️ Partial (has fallbacks)

**Parameters:**
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| input_file | str | Yes | - | Path to training data (txt/fasta file or directory) |
| epochs | int | No | 10 | Number of training epochs |
| batch_size | int | No | 8 | Training batch size |
| learning_rate | float | No | 5e-5 | Learning rate for training |
| max_length | int | No | 512 | Maximum sequence length |
| output_dir | str | No | None | Directory to save model checkpoints |
| job_name | str | No | auto | Optional name for tracking this job |

**Returns:**
- `job_id`: Unique identifier for tracking the training job
- `status`: "submitted"
- `message`: Instructions for monitoring progress

**Training Process:**
1. Loads and preprocesses RNA sequences
2. Creates masked language modeling dataset
3. Initializes or loads base model
4. Trains using PyTorch Lightning
5. Saves model checkpoints and metrics

**Example:**
```
Use submit_pretrain_model with:
- input_file: "data/rna_sequences.txt"
- epochs: 5
- batch_size: 4
- job_name: "covid_rna_pretrain"

→ Returns: {"job_id": "abc123", "status": "submitted"}
→ Monitor: get_job_status("abc123")
```

---

#### submit_train_structure_model
- **Description**: Submit training of secondary structure prediction model
- **Source Script**: `scripts/predict_secondary_structure.py:68`
- **Estimated Runtime**: >10 minutes for training
- **Independence**: ⚠️ Partial (has fallbacks)

**Parameters:**
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| input_file | str | Yes | - | Path to training data (CSV with sequence,structure columns) |
| epochs | int | No | 10 | Number of training epochs |
| batch_size | int | No | 8 | Training batch size |
| learning_rate | float | No | 5e-5 | Learning rate for training |
| output_dir | str | No | None | Directory to save trained model |
| job_name | str | No | auto | Optional name for tracking this job |

**Training Data Format (CSV):**
```
sequence,structure
GGGGAAAACCCC,((((...))))
AUCGAUCGAU,((...))...
```

**Returns:**
- `job_id`: Unique identifier for tracking the training job
- `status`: "submitted"
- `message`: Instructions for monitoring progress

**Example:**
```
Use submit_train_structure_model with:
- input_file: "data/structure_training.csv"
- epochs: 15
- job_name: "rna_structure_v2"

→ Returns: {"job_id": "def456", "status": "submitted"}
```

---

#### submit_batch_analysis
- **Description**: Submit batch analysis for multiple RNA sequence files
- **Source Scripts**: Multiple scripts (general_inference.py, saliency_analysis.py)
- **Estimated Runtime**: Variable (depends on files and analysis type)
- **Batch Support**: ✅ Primary use case

**Parameters:**
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| model_file | str | Yes | - | Path to trained NucleicBERT model |
| input_files | List[str] | Yes | - | List of input file paths to process |
| analysis_type | str | No | "general" | Type of analysis ("general" or "saliency") |
| include_saliency | bool | No | False | Include saliency analysis for general analysis |
| output_dir | str | No | None | Directory to save all outputs |
| job_name | str | No | auto | Optional name for the batch job |

**Analysis Types:**
- `"general"`: Runs general_inference.py on each file
- `"saliency"`: Runs saliency_analysis.py on each file

**Returns:**
- `job_id`: Unique identifier for tracking the batch job
- `status`: "submitted"
- `message`: Batch processing details

**Example:**
```
Use submit_batch_analysis with:
- model_file: "models/nucleicbert.pt"
- input_files: ["seq1.fasta", "seq2.fasta", "seq3.fasta"]
- analysis_type: "saliency"
- job_name: "batch_saliency_analysis"

→ Processes all files with saliency analysis
```

---

## Job Management Workflow

### Typical Workflow for Long-Running Tasks

1. **Submit Job**
   ```
   Use submit_pretrain_model with input_file "data/sequences.txt"
   → Returns: {"job_id": "abc123", "status": "submitted"}
   ```

2. **Monitor Progress**
   ```
   Use get_job_status with job_id "abc123"
   → Returns: {"status": "running", "started_at": "2025-12-25T10:30:00", ...}
   ```

3. **Check Logs (Optional)**
   ```
   Use get_job_log with job_id "abc123"
   → Returns: {"log_lines": ["Starting training...", "Epoch 1/10..."], ...}
   ```

4. **Get Results**
   ```
   Use get_job_result with job_id "abc123"
   → Returns: {"status": "success", "result": {"model_path": "...", "metrics": {...}}}
   ```

### Job States

| State | Description | Next Actions |
|-------|-------------|--------------|
| `pending` | Job submitted, waiting to start | Wait or check status |
| `running` | Job actively executing | Monitor logs/status |
| `completed` | Job finished successfully | Get results |
| `failed` | Job encountered error | Check logs for debugging |
| `cancelled` | Job was cancelled by user | Re-submit if needed |

---

## Utility Tools Details

### validate_rna_sequence
**Description**: Validate RNA sequence format and composition

**Parameters:**
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| sequence | str | Yes | - | RNA sequence string to validate |

**Returns:**
- `valid`: Boolean indicating if sequence is valid
- `sequence`: Cleaned sequence (if valid)
- `original_sequence`: Original input sequence
- `length`: Sequence length after cleaning
- `composition`: Nucleotide counts and frequencies
- `issues`: List of any validation issues found

**Validation Rules:**
- Only A, U, G, C nucleotides allowed
- Sequence cleaned (whitespace removed, T→U conversion)
- Reports issues with invalid characters

**Example:**
```
Use validate_rna_sequence with sequence "AUCG aucg ttt"
→ Returns: {
    "valid": true,
    "sequence": "AUCGAUCGUUU",
    "composition": {"A": {"count": 2, "frequency": 0.18}, ...},
    "issues": ["Sequence was cleaned (removed 2 characters)"]
}
```

---

### list_available_configs
**Description**: List all available configuration files and their purposes

**No Parameters Required**

**Returns:**
- `configs`: Array of config file information
- `configs_dir`: Path to configs directory

**Available Configurations:**
| Config File | Purpose |
|------------|---------|
| `default_config.json` | Global defaults and common settings |
| `inference_config.json` | General inference and analysis settings |
| `saliency_config.json` | Saliency analysis and visualization parameters |
| `secondary_structure_config.json` | Secondary structure prediction setup |
| `pretrain_config.json` | Pre-training configuration and hyperparameters |

**Example:**
```
Use list_available_configs
→ Returns list of all config files with descriptions
```

---

## Workflow Examples

### Quick Analysis (Sync API)
**Use Case**: Analyze a short RNA sequence immediately
```
1. Validate: validate_rna_sequence("GGGGAAAACCCC")
   → Confirm sequence is valid

2. Analyze: analyze_rna_sequence(
     model_file="models/nucleicbert.pt",
     sequence="GGGGAAAACCCC",
     include_attention=true
   )
   → Get embeddings, attention, composition in ~2 minutes
```

### Structure Prediction Workflow
**Use Case**: Predict secondary structure for a sequence
```
1. Quick prediction: predict_structure_single(
     model_file="models/structure_model.pt",
     sequence="GGGGAAAACCCC"
   )
   → Get dot-bracket structure in ~30 seconds

2. Or train new model: submit_train_structure_model(
     input_file="training_data.csv",
     epochs=15
   )
   → Train custom model for specific RNA types
```

### Large-Scale Analysis (Submit API)
**Use Case**: Process multiple RNA sequence files
```
1. Submit batch job: submit_batch_analysis(
     model_file="models/nucleicbert.pt",
     input_files=["file1.fasta", "file2.fasta", "file3.fasta"],
     analysis_type="saliency",
     job_name="covid_variants_analysis"
   )
   → Returns: job_id "xyz789"

2. Monitor progress: get_job_status("xyz789")
   → Check if running, completed, or failed

3. View logs: get_job_log("xyz789", tail=20)
   → See recent processing activity

4. Get results: get_job_result("xyz789")
   → Download all analysis results when completed
```

### Model Training Workflow
**Use Case**: Train custom NucleicBERT model
```
1. Submit training: submit_pretrain_model(
     input_file="large_rna_dataset.txt",
     epochs=20,
     batch_size=16,
     job_name="custom_rna_model"
   )
   → Returns: job_id "train123"

2. Monitor training: get_job_status("train123")
   → Track training progress over hours

3. Check training logs: get_job_log("train123")
   → View loss curves, validation metrics

4. Get trained model: get_job_result("train123")
   → Download final model checkpoints and metrics
```

---

## Error Handling

### Common Error Types

| Error Type | Cause | Resolution |
|-----------|--------|------------|
| `FileNotFoundError` | Model file or input file missing | Check file paths |
| `ValueError` | Invalid sequence or parameters | Validate inputs first |
| `RuntimeError` | Model loading or GPU issues | Check model compatibility |
| `JSONDecodeError` | Corrupted job output | Re-run the job |

### Error Response Format
All tools return errors in consistent format:
```json
{
  "status": "error",
  "error": "Detailed error message"
}
```

### Debugging Failed Jobs
1. Use `get_job_status(job_id)` to see basic error info
2. Use `get_job_log(job_id)` to see full execution logs
3. Check input file formats and model compatibility
4. Verify sufficient disk space and memory

---

## Performance Characteristics

### Sync Tools Performance
| Tool | Startup Time | Peak Memory | GPU Usage | Typical Runtime |
|------|-------------|-------------|-----------|----------------|
| `analyze_rna_sequence` | ~2s | ~1GB | Optional | 30s - 2min |
| `generate_saliency_map` | ~2s | ~1GB | Optional | 1 - 3min |
| `predict_structure_single` | ~3s | ~1.5GB | Optional | 10 - 60s |

### Submit Tools Performance
| Tool | Startup Time | Peak Memory | GPU Usage | Typical Runtime |
|------|-------------|-------------|-----------|----------------|
| `submit_pretrain_model` | ~5s | ~2-8GB | Recommended | 30min - hours |
| `submit_train_structure_model` | ~3s | ~1.5-3GB | Recommended | 10min - 2hrs |
| `submit_batch_analysis` | Variable | Variable | Optional | Minutes - hours |

### Scaling Considerations
- **Concurrent Jobs**: Job manager supports multiple concurrent jobs
- **Memory Limits**: Monitor memory usage for large datasets
- **GPU Acceleration**: Optional but recommended for training
- **Disk Space**: Ensure sufficient space for models and outputs

---

## Success Criteria Met

- [x] **MCP Server Created**: `src/server.py` with 13 tools
- [x] **Job Manager Implemented**: Async operations with persistence
- [x] **Sync Tools**: 3 tools for fast operations (<10 min)
- [x] **Submit Tools**: 3 tools for long-running operations (>10 min)
- [x] **Batch Processing**: Support for multiple file processing
- [x] **Job Management**: 5 tools for job lifecycle management
- [x] **Error Handling**: Structured error responses for all tools
- [x] **Server Startup**: Successfully starts with `fastmcp dev src/server.py`
- [x] **Tool Documentation**: Comprehensive documentation with examples
- [x] **Utility Tools**: Input validation and configuration management

---

## Installation & Usage

### Requirements
- **Python**: 3.10+
- **Package Manager**: mamba (preferred) or conda
- **MCP Framework**: FastMCP 2.14.1
- **Core Dependencies**: torch, transformers, pytorch_lightning, loguru

### Installation
```bash
# Install MCP dependencies
mamba run -p ./env pip install fastmcp loguru

# Verify installation
mamba run -p ./env python src/server.py --help
```

### Usage with Claude Desktop
Add to Claude Desktop configuration:
```json
{
  "mcpServers": {
    "NucleicBERT": {
      "command": "mamba",
      "args": ["run", "-p", "./env", "python", "src/server.py"]
    }
  }
}
```

### Development Mode
```bash
# Start server in development mode
mamba run -p ./env fastmcp dev src/server.py

# Test with MCP inspector (if available)
npx @anthropic/mcp-inspector src/server.py
```

---

## File Summary

### Created Files
- **`src/server.py`** - Main MCP server (17,329 bytes, 513 lines)
- **`src/jobs/manager.py`** - Job management system (10,847 bytes, 315 lines)
- **`src/jobs/__init__.py`** - Jobs package initialization (143 bytes, 5 lines)
- **`reports/step6_mcp_tools.md`** - This comprehensive documentation

### Total Implementation
- **Lines of Code**: ~830 lines of Python
- **Tools Implemented**: 13 MCP tools
- **Job Management**: Full async job lifecycle
- **API Support**: Both sync and submit APIs
- **Documentation**: Complete tool reference

The NucleicBERT MCP Server is now fully implemented and ready for RNA sequence analysis workflows!