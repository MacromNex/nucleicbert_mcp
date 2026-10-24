"""MCP Server for NucleicBERT

Provides both synchronous and asynchronous (submit) APIs for all tools.
"""

from fastmcp import FastMCP
from pathlib import Path
from typing import Optional, List
import sys
import traceback

# Setup paths
SCRIPT_DIR = Path(__file__).parent.resolve()
MCP_ROOT = SCRIPT_DIR.parent
SCRIPTS_DIR = MCP_ROOT / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))

from jobs.manager import job_manager
from loguru import logger

# Setup logging
logger.remove()
logger.add(sys.stderr, level="INFO", format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}")

# Create MCP server
mcp = FastMCP("NucleicBERT")

# ==============================================================================
# Job Management Tools (for async operations)
# ==============================================================================

@mcp.tool()
def get_job_status(job_id: str) -> dict:
    """
    Get the status of a submitted job.

    Args:
        job_id: The job ID returned from a submit_* function

    Returns:
        Dictionary with job status, timestamps, and any errors
    """
    return job_manager.get_job_status(job_id)

@mcp.tool()
def get_job_result(job_id: str) -> dict:
    """
    Get the results of a completed job.

    Args:
        job_id: The job ID of a completed job

    Returns:
        Dictionary with the job results or error if not completed
    """
    return job_manager.get_job_result(job_id)

@mcp.tool()
def get_job_log(job_id: str, tail: int = 50) -> dict:
    """
    Get log output from a running or completed job.

    Args:
        job_id: The job ID to get logs for
        tail: Number of lines from end (default: 50, use 0 for all)

    Returns:
        Dictionary with log lines and total line count
    """
    return job_manager.get_job_log(job_id, tail)

@mcp.tool()
def cancel_job(job_id: str) -> dict:
    """
    Cancel a running job.

    Args:
        job_id: The job ID to cancel

    Returns:
        Success or error message
    """
    return job_manager.cancel_job(job_id)

@mcp.tool()
def list_jobs(status: Optional[str] = None) -> dict:
    """
    List all submitted jobs.

    Args:
        status: Filter by status (pending, running, completed, failed, cancelled)

    Returns:
        List of jobs with their status
    """
    return job_manager.list_jobs(status)

# ==============================================================================
# Synchronous Tools (for fast operations < 10 min)
# ==============================================================================

@mcp.tool()
def analyze_rna_sequence(
    model_file: str,
    sequence: Optional[str] = None,
    sequence_file: Optional[str] = None,
    include_embeddings: bool = True,
    include_attention: bool = True,
    include_composition: bool = True,
    output_file: Optional[str] = None
) -> dict:
    """
    Analyze RNA sequence with NucleicBERT (General Inference).

    Synchronous tool for fast analysis (~2 minutes). Provides:
    - Sequence embeddings and representations
    - Attention patterns across layers and heads
    - Nucleotide composition analysis
    - Model predictions and confidence scores

    Args:
        model_file: Path to trained NucleicBERT model (.pt/.pth file)
        sequence: Single RNA sequence (A, U, G, C nucleotides)
        sequence_file: File with multiple sequences (txt/fasta format)
        include_embeddings: Include sequence embeddings in output
        include_attention: Include attention analysis in output
        include_composition: Include composition statistics
        output_file: Optional path to save results as JSON

    Returns:
        Dictionary with analysis results including:
        - sequence_info: Input sequence details
        - embeddings: Token and sequence-level embeddings (if requested)
        - attention: Attention weights and patterns (if requested)
        - composition: Nucleotide statistics (if requested)
        - predictions: Model outputs and confidence scores
    """
    try:
        from general_inference import run_general_inference

        result = run_general_inference(
            model_file=model_file,
            sequence=sequence,
            sequence_file=sequence_file,
            include_embeddings=include_embeddings,
            include_attention=include_attention,
            include_composition=include_composition,
            output_file=output_file
        )
        return {"status": "success", **result}
    except FileNotFoundError as e:
        return {"status": "error", "error": f"File not found: {e}"}
    except ValueError as e:
        return {"status": "error", "error": f"Invalid input: {e}"}
    except Exception as e:
        logger.error(f"RNA sequence analysis failed: {e}")
        logger.error(traceback.format_exc())
        return {"status": "error", "error": str(e)}

@mcp.tool()
def generate_saliency_map(
    model_file: str,
    sequence: Optional[str] = None,
    sequence_file: Optional[str] = None,
    methods: Optional[List[str]] = None,
    visualize: bool = False,
    output_file: Optional[str] = None
) -> dict:
    """
    Generate saliency maps and interpretability analysis for RNA sequences.

    Synchronous tool for saliency analysis (~2 minutes). Provides:
    - Gradient-based saliency maps
    - Integrated gradients analysis
    - Attention-based importance scores
    - Visualization plots (optional)

    Args:
        model_file: Path to trained NucleicBERT model (.pt/.pth file)
        sequence: Single RNA sequence (A, U, G, C nucleotides)
        sequence_file: File with multiple sequences (txt/fasta format)
        methods: List of methods to use ["gradient", "integrated_gradients", "attention"]
        visualize: Generate and save visualization plots
        output_file: Optional path to save results as JSON

    Returns:
        Dictionary with saliency analysis results including:
        - sequence_info: Input sequence details
        - saliency_maps: Per-nucleotide importance scores
        - method_results: Results for each requested method
        - visualizations: Paths to generated plots (if visualize=True)
    """
    try:
        from saliency_analysis import run_saliency_analysis

        if methods is None:
            methods = ["gradient", "attention"]

        result = run_saliency_analysis(
            model_file=model_file,
            sequence=sequence,
            sequence_file=sequence_file,
            methods=methods,
            visualize=visualize,
            output_file=output_file
        )
        return {"status": "success", **result}
    except FileNotFoundError as e:
        return {"status": "error", "error": f"File not found: {e}"}
    except ValueError as e:
        return {"status": "error", "error": f"Invalid input: {e}"}
    except Exception as e:
        logger.error(f"Saliency analysis failed: {e}")
        logger.error(traceback.format_exc())
        return {"status": "error", "error": str(e)}

@mcp.tool()
def predict_structure_single(
    model_file: str,
    sequence: str,
    output_file: Optional[str] = None
) -> dict:
    """
    Predict secondary structure for a single RNA sequence (fast prediction mode).

    Synchronous tool for single sequence structure prediction (~30 seconds).
    Uses existing trained model to predict RNA secondary structure in dot-bracket notation.

    Args:
        model_file: Path to trained secondary structure model (.pt/.pth file)
        sequence: RNA sequence (A, U, G, C nucleotides)
        output_file: Optional path to save prediction results

    Returns:
        Dictionary with prediction results including:
        - sequence: Input RNA sequence
        - structure: Predicted dot-bracket structure
        - confidence: Prediction confidence scores
        - base_pairs: Predicted base pair positions
    """
    try:
        from predict_secondary_structure import run_predict_secondary_structure

        result = run_predict_secondary_structure(
            input_file=sequence,
            predict_sequence=sequence,
            model_file=model_file,
            output_file=output_file
        )
        return {"status": "success", **result}
    except FileNotFoundError as e:
        return {"status": "error", "error": f"File not found: {e}"}
    except ValueError as e:
        return {"status": "error", "error": f"Invalid sequence or model: {e}"}
    except Exception as e:
        logger.error(f"Structure prediction failed: {e}")
        logger.error(traceback.format_exc())
        return {"status": "error", "error": str(e)}

# ==============================================================================
# Submit Tools (for long-running operations > 10 min)
# ==============================================================================

@mcp.tool()
def submit_pretrain_model(
    input_file: str,
    epochs: int = 10,
    batch_size: int = 8,
    learning_rate: float = 5e-5,
    output_dir: Optional[str] = None,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit pre-training of NucleicBERT model for background processing.

    This operation takes >10 minutes depending on data size and epochs.
    Trains a new NucleicBERT model using masked language modeling on RNA sequences.

    Args:
        input_file: Path to training data (txt/fasta file or directory)
        epochs: Number of training epochs (default: 10)
        batch_size: Training batch size (default: 8)
        learning_rate: Learning rate for training (default: 5e-5)
        output_dir: Directory to save model checkpoints
        job_name: Optional name for tracking this training job

    Returns:
        Dictionary with job_id for tracking. Use:
        - get_job_status(job_id) to check training progress
        - get_job_result(job_id) to get final model when completed
        - get_job_log(job_id) to see training logs and metrics
    """
    script_path = str(SCRIPTS_DIR / "pretrain_model.py")

    try:
        return job_manager.submit_job(
            script_path=script_path,
            args={
                "input": input_file,
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
            },
            job_name=job_name or f"pretrain_{epochs}epochs",
            output_name="model.ckpt",
            result_kind="checkpoint",
            output_dir=output_dir,
        )
    except ValueError as exc:
        return {"status": "error", "error": str(exc)}

@mcp.tool()
def submit_train_structure_model(
    input_file: str,
    epochs: int = 10,
    batch_size: int = 8,
    learning_rate: float = 5e-5,
    output_dir: Optional[str] = None,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit training of secondary structure prediction model.

    This operation takes >10 minutes for model training.
    Trains a fine-tuned model for RNA secondary structure prediction.

    Args:
        input_file: Path to training data (CSV with sequence,structure columns)
        epochs: Number of training epochs (default: 10)
        batch_size: Training batch size (default: 8)
        learning_rate: Learning rate for training (default: 5e-5)
        output_dir: Directory to save trained model
        job_name: Optional name for tracking this training job

    Returns:
        Dictionary with job_id for tracking training progress.
        Use get_job_status(job_id) to monitor progress.
    """
    script_path = str(SCRIPTS_DIR / "predict_secondary_structure.py")

    try:
        return job_manager.submit_job(
            script_path=script_path,
            args={
                "input": input_file,
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
            },
            job_name=job_name or f"structure_training_{epochs}epochs",
            output_name="model.ckpt",
            result_kind="checkpoint",
            output_dir=output_dir,
        )
    except ValueError as exc:
        return {"status": "error", "error": str(exc)}

@mcp.tool()
def submit_batch_analysis(
    model_file: str,
    input_files: List[str],
    analysis_type: str = "general",
    include_saliency: bool = False,
    output_dir: Optional[str] = None,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit batch analysis for multiple RNA sequence files.

    Processes multiple input files in a single job. Suitable for:
    - Processing many sequences at once
    - Large-scale RNA analysis
    - Parallel processing of independent inputs

    Args:
        model_file: Path to trained NucleicBERT model
        input_files: List of input file paths to process
        analysis_type: Type of analysis ("general" or "saliency")
        include_saliency: Include saliency analysis for general analysis
        output_dir: Directory to save all outputs
        job_name: Optional name for the batch job

    Returns:
        Dictionary with job_id for tracking the batch job.
        Results will include analysis for all input files.
    """
    if analysis_type not in {"general", "saliency"}:
        return {"status": "error", "error": f"Unknown analysis type: {analysis_type}"}

    script_path = str(SCRIPTS_DIR / "batch_analysis.py")
    args = {
        "model": model_file,
        "sequence_files": list(input_files),
        "analysis_type": analysis_type,
    }
    if include_saliency and analysis_type == "general":
        args["include_saliency"] = True
    try:
        return job_manager.submit_job(
            script_path=script_path,
            args=args,
            job_name=job_name or f"batch_{analysis_type}_{len(input_files)}_files",
            output_name="output.json",
            result_kind="json",
            output_dir=output_dir,
        )
    except ValueError as exc:
        return {"status": "error", "error": str(exc)}

# ==============================================================================
# Utility Tools
# ==============================================================================

@mcp.tool()
def validate_rna_sequence(sequence: str) -> dict:
    """
    Validate RNA sequence format and composition.

    Args:
        sequence: RNA sequence string to validate

    Returns:
        Dictionary with validation results including:
        - valid: Boolean indicating if sequence is valid
        - length: Sequence length
        - composition: Nucleotide counts and percentages
        - issues: List of any validation issues found
    """
    try:
        # Import validation function from shared library
        sys.path.append(str(SCRIPTS_DIR / "lib"))
        from utils import validate_sequence, get_nucleotide_composition, clean_sequence

        # Clean the sequence first
        cleaned_seq = clean_sequence(sequence)

        # Validate cleaned sequence
        valid = validate_sequence(cleaned_seq)

        # Identify issues
        issues = []
        if not valid:
            issues.append("Sequence contains invalid nucleotides (only A, U, G, C allowed)")
        if len(cleaned_seq) == 0:
            issues.append("Sequence is empty after cleaning")
        if len(sequence) != len(cleaned_seq):
            issues.append(f"Sequence was cleaned (removed {len(sequence) - len(cleaned_seq)} characters)")

        if valid and len(cleaned_seq) > 0:
            composition = get_nucleotide_composition(cleaned_seq)
            return {
                "status": "success",
                "valid": True,
                "sequence": cleaned_seq,
                "original_sequence": sequence,
                "length": len(cleaned_seq),
                "composition": composition,
                "issues": issues
            }
        else:
            return {
                "status": "success",
                "valid": False,
                "original_sequence": sequence,
                "issues": issues
            }

    except Exception as e:
        return {"status": "error", "error": str(e)}

@mcp.tool()
def list_available_configs() -> dict:
    """
    List all available configuration files and their purposes.

    Returns:
        Dictionary with available config files and descriptions
    """
    try:
        configs_dir = MCP_ROOT / "configs"
        configs = []

        for config_file in configs_dir.glob("*.json"):
            configs.append({
                "file": str(config_file),
                "name": config_file.stem,
                "purpose": _get_config_purpose(config_file.stem)
            })

        return {
            "status": "success",
            "configs": configs,
            "configs_dir": str(configs_dir)
        }

    except Exception as e:
        return {"status": "error", "error": str(e)}

def _get_config_purpose(config_name: str) -> str:
    """Get purpose description for config file."""
    purposes = {
        "default_config": "Global defaults and common settings",
        "inference_config": "General inference and analysis settings",
        "saliency_config": "Saliency analysis and visualization parameters",
        "secondary_structure_config": "Secondary structure prediction setup",
        "pretrain_config": "Pre-training configuration and hyperparameters"
    }
    return purposes.get(config_name, "Configuration file")

# ==============================================================================
# Entry Point
# ==============================================================================

if __name__ == "__main__":
    logger.info("Starting NucleicBERT MCP Server")
    logger.info(f"Scripts directory: {SCRIPTS_DIR}")
    logger.info(f"Jobs directory: {job_manager.jobs_dir}")

    # Log available tools
    tools = [
        "analyze_rna_sequence", "generate_saliency_map", "predict_structure_single",
        "submit_pretrain_model", "submit_train_structure_model", "submit_batch_analysis",
        "get_job_status", "get_job_result", "get_job_log", "cancel_job", "list_jobs",
        "validate_rna_sequence", "list_available_configs"
    ]
    logger.info(f"Available tools: {', '.join(tools)}")

    mcp.run()
