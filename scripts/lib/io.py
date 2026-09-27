"""Shared I/O functions for MCP scripts.

These are extracted and simplified from repo code to minimize dependencies.
"""
from pathlib import Path
from typing import Union, Any, List
import json
import pandas as pd

def load_json(file_path: Union[str, Path]) -> dict:
    """Load JSON file."""
    with open(file_path) as f:
        return json.load(f)

def save_json(data: dict, file_path: Union[str, Path]) -> None:
    """Save data to JSON file."""
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, 'w') as f:
        json.dump(data, f, indent=2)

def load_sequences(file_path: Union[str, Path]) -> List[str]:
    """Load RNA sequences from various formats."""
    file_path = Path(file_path)
    sequences = []

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    with open(file_path, 'r') as f:
        content = f.read().strip()

        if content.startswith('>'):
            # FASTA format
            lines = content.split('\n')
            current_seq = ""
            for line in lines:
                if line.startswith('>'):
                    if current_seq:
                        sequences.append(current_seq.upper().replace('T', 'U'))
                        current_seq = ""
                else:
                    current_seq += line.strip()
            if current_seq:
                sequences.append(current_seq.upper().replace('T', 'U'))
        else:
            # Plain text format
            for line in content.split('\n'):
                line = line.strip()
                if line:
                    sequences.append(line.upper().replace('T', 'U'))

    return sequences

def load_csv_data(file_path: Union[str, Path]) -> pd.DataFrame:
    """Load CSV data file."""
    return pd.read_csv(file_path)

def save_csv_data(data: pd.DataFrame, file_path: Union[str, Path]) -> None:
    """Save data to CSV file."""
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(file_path, index=False)

def ensure_output_dir(file_path: Union[str, Path]) -> Path:
    """Ensure output directory exists and return Path object."""
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    return file_path