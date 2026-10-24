"""General utilities for MCP scripts."""
from pathlib import Path
from typing import Dict, List, Any, Union
import logging

def setup_logging(level: str = 'INFO') -> logging.Logger:
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)

def get_nucleotide_composition(sequence: str) -> Dict[str, Dict[str, Union[int, float]]]:
    """Calculate nucleotide composition statistics."""
    composition = {}
    nucleotides = ['A', 'U', 'G', 'C']

    for nucleotide in nucleotides:
        count = sequence.count(nucleotide)
        composition[nucleotide] = {
            'count': count,
            'frequency': count / len(sequence) if len(sequence) > 0 else 0
        }

    return composition

def validate_sequence(sequence: str, allow_ambiguous: bool = False) -> bool:
    """Validate RNA sequence contains only valid nucleotides."""
    valid_nucleotides = set('AUGC')
    if allow_ambiguous:
        valid_nucleotides.update('RYWSMKBDHVN')  # IUPAC ambiguous codes

    return all(nuc in valid_nucleotides for nuc in sequence.upper())


def normalize_sequence(sequence: str) -> str:
    """Normalize case and DNA thymine without discarding characters."""
    return sequence.strip().upper().replace('T', 'U')


def clean_sequence(sequence: str) -> str:
    """Clean and standardize sequence format."""
    # Convert to uppercase and replace T with U (DNA to RNA)
    cleaned = sequence.upper().replace('T', 'U')
    # Remove whitespace and common contaminants
    cleaned = ''.join(char for char in cleaned if char in 'AUGCRYWSMKBDHVN')
    return cleaned

def find_repo_path() -> Path:
    """Find the NucleicBERT repository path relative to scripts."""
    current_path = Path(__file__).parent.parent.parent  # Go up from scripts/lib/
    repo_path = current_path / "repo" / "NucleicBERT"
    return repo_path

def merge_configs(base_config: Dict[str, Any], override_config: Dict[str, Any]) -> Dict[str, Any]:
    """Deep merge two configuration dictionaries."""
    merged = base_config.copy()

    for key, value in override_config.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = merge_configs(merged[key], value)
        else:
            merged[key] = value

    return merged

def format_sequence_summary(sequence: str, max_length: int = 50) -> str:
    """Format sequence for display with truncation."""
    if len(sequence) <= max_length:
        return sequence
    else:
        return f"{sequence[:max_length-3]}..."

def validate_model_file(model_path: Union[str, Path]) -> bool:
    """Validate that model file exists and has correct extension."""
    model_path = Path(model_path)
    if not model_path.exists():
        return False

    valid_extensions = {'.pt', '.pth', '.ckpt'}
    return model_path.suffix.lower() in valid_extensions

def estimate_memory_usage(sequence_length: int, batch_size: int = 1, model_size: str = 'base') -> float:
    """Estimate memory usage in MB for processing."""
    # Rough estimates based on model size
    size_multipliers = {
        'small': 0.5,
        'base': 1.0,
        'large': 2.0
    }

    multiplier = size_multipliers.get(model_size, 1.0)
    base_memory = sequence_length * batch_size * 0.01 * multiplier  # Very rough estimate

    return max(base_memory, 100)  # Minimum 100MB
