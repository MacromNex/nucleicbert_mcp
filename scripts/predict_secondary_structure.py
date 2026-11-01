#!/usr/bin/env python3
"""
Script: predict_secondary_structure.py
Description: Predict RNA secondary structure using fine-tuned NucleicBERT

Original Use Case: examples/use_case_2_secondary_structure.py
Dependencies Removed: Inlined dataset and model creation logic

Usage:
    python scripts/predict_secondary_structure.py --input examples/data/secstr_data.csv --output results/structures.csv

Example:
    python scripts/predict_secondary_structure.py --input examples/data/secstr_data.csv --output results/structures.csv --config configs/secstr_config.json
"""

# ==============================================================================
# Minimal Imports (only essential packages)
# ==============================================================================
import argparse
import hashlib
import json
import logging
import os
import pickle
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Union, Optional, Dict, Any, List

# Essential ML packages
import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader, Dataset
from transformers import PreTrainedTokenizerFast

from lib.model_config import (
    NUCLEICBERT_MODEL_CONFIG,
    load_tokenizer,
    resolve_upstream_repo,
)
from lib.training_compat import metric_value, patch_secstr_forward
from lib.utils import merge_configs

# ==============================================================================
# Configuration (extracted from use case)
# ==============================================================================
DEFAULT_CONFIG = {
    "model_config": {
        **NUCLEICBERT_MODEL_CONFIG,
        "num_labels": 3,
    },
    "run_config": {
        "batch_size": 4,
        "learning_rate": 2e-5,
        "lr": 2e-5,
        "max_epochs": 5,
        "data_split_ratio": 0.8,
        "num_workers": 2,
        "weight_decay": 0.0,
        "use_scheduler": False,
        "internal_logs_freq": 1,
        "pretrained_path": None,
    },
    "trainer_config": {
        "accelerator": "cpu",
        "devices": 1,
        "log_every_n_steps": 100,
        "gradient_clip_val": 1.0
    },
    "logging_config": {
        "save_dir": "./outputs",
        "name": "nucleicbert_secstr",
        "project": "nucleicbert"
    },
    "tokenizer_file": "examples/data/noncoding_seqs.json"
}

OFFICIAL_SECSTR_SHA256 = (
    "90b9af474693db3879830a455f4c25662d672dc0f4e9cdc61b90055e9b6d5e07"
)

# ==============================================================================
# Inlined Utility Functions (simplified from repo)
# ==============================================================================
def file_sha256(path: Union[str, Path]) -> str:
    """Return a streaming SHA-256 digest for a checkpoint file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for piece in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(piece)
    return digest.hexdigest()


def load_secstr_state_dict(model_file: Union[str, Path]) -> Dict[str, Any]:
    """Load a structure checkpoint while keeping safe loading as the default."""
    try:
        checkpoint = torch.load(
            model_file, map_location="cpu", weights_only=True
        )
    except pickle.UnpicklingError as exc:
        actual_sha256 = file_sha256(model_file)
        if actual_sha256 != OFFICIAL_SECSTR_SHA256:
            raise RuntimeError(
                "Checkpoint requires unsafe deserialization and its SHA-256 "
                f"does not match the pinned official secstr.ckpt: {actual_sha256}"
            ) from exc
        try:
            checkpoint = torch.load(
                model_file,
                map_location="cpu",
                weights_only=False,
                mmap=True,
            )
        except RuntimeError:
            checkpoint = torch.load(
                model_file, map_location="cpu", weights_only=False
            )

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    if isinstance(checkpoint, dict):
        return checkpoint
    raise ValueError("Structure checkpoint must contain a state dictionary")


def load_secstr_data(data_file: Union[str, Path]) -> pd.DataFrame:
    """Load secondary structure data from CSV."""
    data_file = Path(data_file)

    if not data_file.exists():
        raise FileNotFoundError(f"Data file not found: {data_file}")

    df = pd.read_csv(data_file)
    required_cols = ['sequence', 'structure']

    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"Data file must contain columns: {required_cols}")

    for index, row in df.iterrows():
        sequence = str(row["sequence"]).strip()
        structure = str(row["structure"]).strip()
        if not sequence or set(sequence.upper()) - set("AUGC"):
            raise ValueError(f"Row {index + 2}: invalid RNA sequence")
        if len(sequence) != len(structure):
            raise ValueError(
                f"Row {index + 2}: sequence/structure length mismatch "
                f"({len(sequence)} != {len(structure)})"
            )
        if set(structure) - {".", "(", ")"}:
            raise ValueError(f"Row {index + 2}: invalid dot-bracket characters")
        stack = []
        for position, char in enumerate(structure):
            if char == "(":
                stack.append(position)
            elif char == ")" and not stack:
                raise ValueError(
                    f"Row {index + 2}: unmatched ')' at position {position}"
                )
            elif char == ")":
                stack.pop()
        if stack:
            raise ValueError(f"Row {index + 2}: unmatched '(' in structure")

    return df

def encode_structure(structure: str) -> List[int]:
    """Convert structure notation to label indices."""
    structure_map = {'.': 0, '(': 1, ')': 2}
    return [structure_map.get(char, 0) for char in structure]

def decode_structure(labels: List[int]) -> str:
    """Convert label indices to structure notation."""
    label_map = {0: '.', 1: '(', 2: ')'}
    return ''.join(label_map.get(label, '.') for label in labels)


def structure_to_pair_matrix(structure: str, length: int) -> np.ndarray:
    """Convert dot-bracket notation to a padded symmetric matrix."""
    if len(structure) > length:
        raise ValueError(
            f"Structure length {len(structure)} exceeds matrix size {length}"
        )
    matrix = np.zeros((length, length), dtype=np.float32)
    stack = []
    for index, char in enumerate(structure):
        if char == "(":
            stack.append(index)
        elif char == ")":
            if not stack:
                raise ValueError("Unmatched ')' in structure")
            left = stack.pop()
            matrix[left, index] = 1.0
            matrix[index, left] = 1.0
    if stack:
        raise ValueError("Unmatched '(' in structure")
    return matrix

class SecondaryStructureDataset(Dataset):
    """Dataset for secondary structure prediction."""

    def __init__(self, data_df, tokenizer, max_length=600):
        self.data_df = data_df.copy()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data_df)

    def __getitem__(self, idx):
        row = self.data_df.iloc[idx]
        sequence = row['sequence']
        structure = row['structure']

        # Tokenize sequence
        encoding = self.tokenizer(
            sequence,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )

        input_ids = encoding['input_ids'].squeeze()
        attention_mask = encoding['attention_mask'].squeeze()

        if len(structure) != len(sequence):
            raise ValueError(
                f"Sequence/structure length mismatch at dataset row {idx}"
            )

        target_length = self.max_length - 2
        target_matrix = structure_to_pair_matrix(
            structure[:target_length], target_length
        )
        return (
            input_ids,
            torch.tensor(target_matrix),
            attention_mask,
            sequence,
            structure,
        )

def get_repo_modules():
    """Lazy load repo modules to minimize startup time."""
    repo_path = resolve_upstream_repo()
    sys.path.insert(0, str(repo_path))

    try:
        from nucleicbert.downstream.secstrmodule import SecondaryStructure2DPredictor
        return patch_secstr_forward(SecondaryStructure2DPredictor)
    except ImportError as exc:
        raise RuntimeError(
            f"Unable to import SecondaryStructure2DPredictor from {repo_path}"
        ) from exc


def get_secstr_pair_filter():
    """Load the canonical-pair filter from the read-only upstream checkout."""
    repo_path = resolve_upstream_repo()
    sys.path.insert(0, str(repo_path))
    from nucleicbert.downstream.secstrmodule import prob_mat_to_sec_struct

    return prob_mat_to_sec_struct


def create_minimal_secstr_module():
    """Create minimal secondary structure prediction module."""
    class MinimalSecStrModule(pl.LightningModule):
        def __init__(self, model_config, run_config, tokenizer):
            super().__init__()
            self.save_hyperparameters()

            # Simple BERT-based classifier
            from transformers import BertConfig, BertForTokenClassification

            config = BertConfig(
                vocab_size=len(tokenizer),
                hidden_size=model_config['hidden_size'],
                num_attention_heads=model_config['num_attention_heads'],
                num_hidden_layers=model_config['num_hidden_layers'],
                intermediate_size=model_config['intermediate_size'],
                max_position_embeddings=model_config['max_length'],
                num_labels=model_config['num_labels']
            )

            self.model = BertForTokenClassification(config)
            self.learning_rate = run_config['learning_rate']

        def forward(self, input_ids, attention_mask, labels=None):
            return self.model(input_ids, attention_mask=attention_mask, labels=labels)

        def training_step(self, batch, batch_idx):
            outputs = self(**batch)
            loss = outputs.loss
            self.log('train_loss', loss)
            return loss

        def validation_step(self, batch, batch_idx):
            outputs = self(**batch)
            loss = outputs.loss

            # Calculate accuracy
            predictions = torch.argmax(outputs.logits, dim=-1)
            labels = batch['labels']
            mask = labels != -100
            correct = (predictions == labels) & mask
            accuracy = correct.sum().float() / mask.sum().float()

            self.log('val_loss', loss)
            self.log('val_accuracy', accuracy)
            return loss

        def configure_optimizers(self):
            return torch.optim.AdamW(self.parameters(), lr=self.learning_rate)

    return MinimalSecStrModule

def predict_single_structure(model, sequence, tokenizer, max_length=600):
    """Predict structure for a single sequence."""
    # Tokenize
    encoding = tokenizer(
        sequence,
        truncation=True,
        max_length=max_length,
        return_tensors='pt'
    )

    is_official_predictor = (
        callable(getattr(model, "model", None))
        and hasattr(model, "threshold")
        and hasattr(model, "bert")
    )
    if is_official_predictor:
        model.eval()
        with torch.no_grad():
            logits = model.model(encoding["input_ids"])
            probabilities = torch.sigmoid(logits).cpu().numpy()
        actual_length = int(
            encoding["attention_mask"][0, 1:-1].sum().item()
        )
        actual_length = min(
            actual_length, len(sequence), probabilities.shape[-1]
        )
        pair_filter = get_secstr_pair_filter()
        matrix = pair_filter(
            probabilities[0, :actual_length, :actual_length],
            sequence[:actual_length],
            threshold=float(model.threshold),
            allow_nc_pairs=False,
            allow_sharp_loops=False,
        )
        return pair_matrix_to_dot_bracket(matrix)

    if hasattr(model, 'predict'):
        matrix = model.predict(
            encoding['input_ids'], encoding['attention_mask']
        )[0]
        return pair_matrix_to_dot_bracket(matrix)

    model.eval()
    with torch.no_grad():
        outputs = model(encoding['input_ids'], encoding['attention_mask'])
        predictions = torch.argmax(outputs.logits, dim=-1)

    # Convert to structure
    seq_length = len(sequence)
    predicted_labels = predictions[0][1:seq_length+1].tolist()  # Skip [CLS]
    structure = decode_structure(predicted_labels)

    return structure


def pair_matrix_to_dot_bracket(matrix) -> str:
    """Convert a symmetric 2D pairing matrix to non-crossing dot-bracket."""
    matrix = np.asarray(matrix, dtype=bool)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Pairing matrix must be square")
    structure = ['.'] * matrix.shape[0]
    for left in range(matrix.shape[0]):
        if structure[left] != '.':
            continue
        for right in range(matrix.shape[0] - 1, left, -1):
            if matrix[left, right] and structure[right] == '.':
                structure[left] = '('
                structure[right] = ')'
                break
    return ''.join(structure)

# ==============================================================================
# Core Function (main logic extracted from use case)
# ==============================================================================
def run_predict_secondary_structure(
    input_file: Union[str, Path],
    output_file: Optional[Union[str, Path]] = None,
    config: Optional[Dict[str, Any]] = None,
    model_file: Optional[Union[str, Path]] = None,
    predict_sequence: Optional[str] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Main function for RNA secondary structure prediction.

    Args:
        input_file: Path to input CSV with sequences and structures
        output_file: Path to save predictions (optional)
        config: Configuration dict (uses DEFAULT_CONFIG if not provided)
        model_file: Path to trained model for prediction
        predict_sequence: Single sequence to predict (instead of training)
        **kwargs: Override specific config parameters

    Returns:
        Dict containing:
            - result: Training/prediction results
            - output_file: Path to output file (if saved)
            - metadata: Execution metadata

    Example:
        >>> result = run_predict_secondary_structure("data/secstr.csv", "results/pred.csv")
        >>> print(result['output_file'])
    """
    # Setup
    input_file = Path(input_file)
    config = merge_configs(DEFAULT_CONFIG, config or {})
    config = merge_configs(config, kwargs)

    # Setup logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    # Load tokenizer
    tokenizer_path = Path(config['tokenizer_file'])
    tokenizer = load_tokenizer(tokenizer_path)

    # Single sequence prediction mode
    if predict_sequence and model_file:
        if not Path(model_file).exists():
            raise FileNotFoundError(f"Model file not found: {model_file}")

        # Load model
        try:
            SecStrModule = get_repo_modules()
            if SecStrModule:
                model = SecStrModule(
                    model_config=config['model_config'],
                    run_config=config['run_config'],
                    tokenizer=tokenizer
                )
            else:
                MinimalModule = create_minimal_secstr_module()
                model = MinimalModule(
                    model_config=config['model_config'],
                    run_config=config['run_config'],
                    tokenizer=tokenizer
                )

            # Load weights through the pinned safe-loading compatibility path.
            state_dict = load_secstr_state_dict(model_file)
            model.load_state_dict(state_dict, strict=True)

            structure = predict_single_structure(model, predict_sequence, tokenizer)

            result = {
                "sequence": predict_sequence,
                "predicted_structure": structure,
                "length": len(predict_sequence)
            }

            # Save if requested
            output_path = None
            if output_file:
                output_path = Path(output_file)
                output_path.parent.mkdir(parents=True, exist_ok=True)

                result_df = pd.DataFrame([result])
                result_df.to_csv(output_path, index=False)

            return {
                "result": result,
                "output_file": str(output_path) if output_path else None,
                "metadata": {
                    "input_sequence": predict_sequence,
                    "config": config,
                    "model_file": str(model_file)
                }
            }

        except Exception as e:
            raise RuntimeError(f"Prediction failed: {e}")

    # Training mode
    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")

    # Load data
    logger.info(f"Loading data from {input_file}")
    data_df = load_secstr_data(input_file)
    logger.info(f"Loaded {len(data_df)} sequences with structures")

    # Create dataset
    dataset = SecondaryStructureDataset(
        data_df=data_df,
        tokenizer=tokenizer,
        max_length=config['model_config']['max_length']
    )

    # Split dataset
    train_size = int(config['run_config']['data_split_ratio'] * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['run_config']['batch_size'],
        shuffle=True,
        num_workers=config['run_config']['num_workers']
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config['run_config']['batch_size'],
        shuffle=False,
        num_workers=config['run_config']['num_workers']
    )

    # Setup model
    try:
        SecStrModule = get_repo_modules()
        if SecStrModule:
            model = SecStrModule(
                model_config=config['model_config'],
                run_config=config['run_config'],
                tokenizer=tokenizer
            )
            logger.info("Using repo SecondaryStructure2DPredictor")
        else:
            MinimalModule = create_minimal_secstr_module()
            model = MinimalModule(
                model_config=config['model_config'],
                run_config=config['run_config'],
                tokenizer=tokenizer
            )
            logger.info("Using minimal SecStr module")
    except Exception as e:
        logger.warning(f"Model creation failed: {e}")
        raise

    # Setup trainer
    trainer = pl.Trainer(
        max_epochs=config['run_config']['max_epochs'],
        accelerator=config['trainer_config']['accelerator'],
        devices=config['trainer_config']['devices'],
        log_every_n_steps=config['trainer_config']['log_every_n_steps'],
        gradient_clip_val=config['trainer_config']['gradient_clip_val']
    )

    # Train model
    logger.info("Starting training...")
    trainer.fit(model, train_loader, val_loader)

    # Save model if requested
    output_path = None
    if output_file:
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        trainer.save_checkpoint(str(output_path))
        logger.info(f"Model saved to {output_path}")

    return {
        "result": {
            "train_batches": len(train_loader),
            "val_batches": len(val_loader),
            "epochs": config['run_config']['max_epochs'],
            "final_train_loss": metric_value(trainer.logged_metrics, "train_loss"),
            "final_val_loss": metric_value(trainer.logged_metrics, "val_loss"),
            "final_val_accuracy": metric_value(
                trainer.logged_metrics, "val_accuracy", "val_f1"
            ),
            "final_val_f1": metric_value(trainer.logged_metrics, "val_f1")
        },
        "output_file": str(output_path) if output_path else None,
        "metadata": {
            "input_file": str(input_file),
            "config": config,
            "num_sequences": len(data_df),
            "dataset_size": len(dataset)
        }
    }

# ==============================================================================
# CLI Interface
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--input', '-i', required=True, help='Input CSV file or sequence')
    parser.add_argument('--output', '-o', help='Output file path')
    parser.add_argument('--config', '-c', help='Config file (JSON)')
    parser.add_argument('--model', '-m', help='Trained model file for prediction')
    parser.add_argument('--predict', '-p', help='Single sequence to predict')
    parser.add_argument('--tokenizer', help='Tokenizer file path')
    parser.add_argument('--batch_size', type=int, help='Batch size')
    parser.add_argument('--epochs', type=int, help='Number of epochs')
    parser.add_argument('--learning_rate', type=float, help='Learning rate')
    parser.add_argument('--dry_run', action='store_true', help='Setup only, no training')

    args = parser.parse_args()
    if args.predict and not args.model:
        parser.error("--model is required with --predict")

    # Load config if provided
    config = None
    if args.config:
        with open(args.config) as f:
            config = json.load(f)

    # Override config with CLI args
    kwargs = {}
    if args.tokenizer:
        kwargs['tokenizer_file'] = args.tokenizer
    if args.batch_size:
        kwargs['run_config'] = kwargs.get('run_config', {})
        kwargs['run_config']['batch_size'] = args.batch_size
    if args.epochs:
        kwargs['run_config'] = kwargs.get('run_config', {})
        kwargs['run_config']['max_epochs'] = args.epochs
    if args.learning_rate:
        kwargs['run_config'] = kwargs.get('run_config', {})
        kwargs['run_config']['learning_rate'] = args.learning_rate
        kwargs['run_config']['lr'] = args.learning_rate

    # Dry run check
    if args.dry_run:
        print("Dry run: would train/predict with configuration:")
        merged_config = merge_configs(DEFAULT_CONFIG, config or {})
        merged_config = merge_configs(merged_config, kwargs)
        print(json.dumps(merged_config, indent=2))
        return 0

    # Run
    try:
        result = run_predict_secondary_structure(
            input_file=args.input,
            output_file=args.output,
            config=config,
            model_file=args.model,
            predict_sequence=args.predict,
            **kwargs
        )

        if args.predict:
            print(f"✅ Prediction completed:")
            print(f"   Sequence:  {result['result']['sequence']}")
            print(f"   Structure: {result['result']['predicted_structure']}")
        else:
            print(f"✅ Training completed: {result.get('output_file', 'Model ready')}")
            print(f"📊 Results: {result['result']}")

        return 0
    except Exception as e:
        print(f"❌ Operation failed: {e}")
        return 1

if __name__ == '__main__':
    raise SystemExit(main())
