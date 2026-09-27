#!/usr/bin/env python3
"""
Script: pretrain_model.py
Description: Pre-train NucleicBERT model on RNA sequences using masked language modeling

Original Use Case: examples/use_case_1_pretrain_model.py
Dependencies Removed: Inlined utility functions, simplified dataset logic

Usage:
    python scripts/pretrain_model.py --input examples/data/train_data --output results/model.pt

Example:
    python scripts/pretrain_model.py --input examples/data/train_data --output results/model.pt --config configs/pretrain_config.json
"""

# ==============================================================================
# Minimal Imports (only essential packages)
# ==============================================================================
import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Union, Optional, Dict, Any

# Essential ML packages
import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader, Dataset
from transformers import PreTrainedTokenizerFast

# ==============================================================================
# Configuration (extracted from use case)
# ==============================================================================
DEFAULT_CONFIG = {
    "model_config": {
        "vocab_size": 28,
        "hidden_size": 768,
        "num_attention_heads": 12,
        "num_hidden_layers": 12,
        "intermediate_size": 3072,
        "max_length": 1024,
        "dropout": 0.1
    },
    "run_config": {
        "batch_size": 8,
        "learning_rate": 5e-5,
        "max_epochs": 10,
        "mask_lm_prob": 0.15,
        "data_split_ratio": 0.8,
        "num_workers": 2
    },
    "trainer_config": {
        "accelerator": "cpu",
        "devices": 1,
        "log_every_n_steps": 50,
        "accumulate_grad_batches": 1,
        "gradient_clip_val": 1.0
    },
    "logging_config": {
        "save_dir": "./outputs",
        "name": "nucleicbert_pretrain",
        "project": "nucleicbert"
    },
    "tokenizer_file": "examples/data/noncoding_seqs.json"
}

# ==============================================================================
# Inlined Utility Functions (simplified from repo)
# ==============================================================================
def load_input_lines(data_path: Union[str, Path]) -> list:
    """Load RNA sequences from data directory. Simplified from repo."""
    data_path = Path(data_path)
    sequences = []

    if data_path.is_file():
        # Single file
        with open(data_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('>'):
                    sequences.append(line.upper().replace('T', 'U'))
    else:
        # Directory with files
        for file_path in data_path.glob('*.txt'):
            with open(file_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('>'):
                        sequences.append(line.upper().replace('T', 'U'))

    return sequences

def load_tokenizer(tokenizer_path: Path) -> PreTrainedTokenizerFast:
    """Load nucleotide tokenizer."""
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Tokenizer file not found: {tokenizer_path}")

    return PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_path))

class SimpleRNADataset(Dataset):
    """Simplified RNA dataset for masked language modeling."""

    def __init__(self, sequences, tokenizer, max_length=1024, mask_prob=0.15):
        self.sequences = sequences
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.mask_prob = mask_prob
        self.mask_token_id = tokenizer.mask_token_id

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        sequence = self.sequences[idx]

        # Tokenize
        encoding = self.tokenizer(
            sequence,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )

        input_ids = encoding['input_ids'].squeeze()
        attention_mask = encoding['attention_mask'].squeeze()

        # Apply masking
        labels = input_ids.clone()

        # Create mask for MLM
        seq_length = attention_mask.sum().item()
        mask_indices = torch.rand(seq_length) < self.mask_prob

        # Apply masking strategy
        for i in torch.where(mask_indices)[0]:
            if i < len(input_ids):
                rand = torch.rand(1).item()
                if rand < 0.8:
                    input_ids[i] = self.mask_token_id
                elif rand < 0.9:
                    # Random token (from vocab)
                    input_ids[i] = torch.randint(0, len(self.tokenizer), (1,))
                # 10% keep original

        # Set non-masked positions to -100 (ignored in loss)
        labels[~mask_indices] = -100
        labels[seq_length:] = -100  # Ignore padding

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels
        }

def get_repo_modules():
    """Lazy load repo modules to minimize startup time."""
    repo_path = Path(__file__).parent.parent / "repo" / "NucleicBERT"
    sys.path.insert(0, str(repo_path))

    try:
        from nucleicbert.pretrain.pretrainingmodule import PreTrainingModule
        return PreTrainingModule
    except ImportError:
        # Fallback: create minimal training module
        return create_minimal_training_module()

def create_minimal_training_module():
    """Create minimal training module if repo module not available."""
    class MinimalPreTrainingModule(pl.LightningModule):
        def __init__(self, model_config, run_config, tokenizer):
            super().__init__()
            self.save_hyperparameters()

            # Simple transformer model
            from transformers import BertConfig, BertForMaskedLM

            config = BertConfig(
                vocab_size=len(tokenizer),
                hidden_size=model_config['hidden_size'],
                num_attention_heads=model_config['num_attention_heads'],
                num_hidden_layers=model_config['num_hidden_layers'],
                intermediate_size=model_config['intermediate_size'],
                max_position_embeddings=model_config['max_length']
            )

            self.model = BertForMaskedLM(config)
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
            self.log('val_loss', loss)
            return loss

        def configure_optimizers(self):
            return torch.optim.AdamW(self.parameters(), lr=self.learning_rate)

    return MinimalPreTrainingModule

# ==============================================================================
# Core Function (main logic extracted from use case)
# ==============================================================================
def run_pretrain_model(
    input_file: Union[str, Path],
    output_file: Optional[Union[str, Path]] = None,
    config: Optional[Dict[str, Any]] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Main function for pre-training NucleicBERT on RNA sequences.

    Args:
        input_file: Path to input sequences (file or directory)
        output_file: Path to save trained model (optional)
        config: Configuration dict (uses DEFAULT_CONFIG if not provided)
        **kwargs: Override specific config parameters

    Returns:
        Dict containing:
            - result: Training results
            - output_file: Path to model file (if saved)
            - metadata: Execution metadata

    Example:
        >>> result = run_pretrain_model("data/sequences.txt", "models/model.pt")
        >>> print(result['output_file'])
    """
    # Setup
    input_file = Path(input_file)
    config = {**DEFAULT_CONFIG, **(config or {}), **kwargs}

    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")

    # Setup logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    # Load sequences
    logger.info(f"Loading sequences from {input_file}")
    sequences = load_input_lines(input_file)

    if not sequences:
        raise ValueError("No sequences found in input")

    logger.info(f"Loaded {len(sequences)} sequences")

    # Load tokenizer
    tokenizer_path = Path(config['tokenizer_file'])
    tokenizer = load_tokenizer(tokenizer_path)

    # Create dataset
    dataset = SimpleRNADataset(
        sequences=sequences,
        tokenizer=tokenizer,
        max_length=config['model_config']['max_length'],
        mask_prob=config['run_config']['mask_lm_prob']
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

    # Setup model (try repo version first, then minimal)
    try:
        PreTrainingModule = get_repo_modules()
        model = PreTrainingModule(
            model_config=config['model_config'],
            run_config=config['run_config'],
            tokenizer=tokenizer
        )
        logger.info("Using repo PreTrainingModule")
    except Exception as e:
        logger.warning(f"Repo module failed ({e}), using minimal module")
        MinimalModule = create_minimal_training_module()
        model = MinimalModule(
            model_config=config['model_config'],
            run_config=config['run_config'],
            tokenizer=tokenizer
        )

    # Setup trainer
    trainer = pl.Trainer(
        max_epochs=config['run_config']['max_epochs'],
        accelerator=config['trainer_config']['accelerator'],
        devices=config['trainer_config']['devices'],
        log_every_n_steps=config['trainer_config']['log_every_n_steps'],
        accumulate_grad_batches=config['trainer_config']['accumulate_grad_batches'],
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
            "final_train_loss": trainer.logged_metrics.get('train_loss', 0),
            "final_val_loss": trainer.logged_metrics.get('val_loss', 0)
        },
        "output_file": str(output_path) if output_path else None,
        "metadata": {
            "input_file": str(input_file),
            "config": config,
            "num_sequences": len(sequences),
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
    parser.add_argument('--input', '-i', required=True, help='Input sequences file/directory')
    parser.add_argument('--output', '-o', help='Output model file path')
    parser.add_argument('--config', '-c', help='Config file (JSON)')
    parser.add_argument('--tokenizer', help='Tokenizer file path')
    parser.add_argument('--batch_size', type=int, help='Batch size')
    parser.add_argument('--epochs', type=int, help='Number of epochs')
    parser.add_argument('--learning_rate', type=float, help='Learning rate')
    parser.add_argument('--dry_run', action='store_true', help='Setup only, no training')

    args = parser.parse_args()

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

    # Dry run check
    if args.dry_run:
        print("Dry run: would train model with configuration:")
        merged_config = {**DEFAULT_CONFIG, **(config or {}), **kwargs}
        print(json.dumps(merged_config, indent=2))
        return

    # Run
    try:
        result = run_pretrain_model(
            input_file=args.input,
            output_file=args.output,
            config=config,
            **kwargs
        )

        print(f"✅ Training completed: {result.get('output_file', 'Model ready')}")
        print(f"📊 Results: {result['result']}")
        return result
    except Exception as e:
        print(f"❌ Training failed: {e}")
        return None

if __name__ == '__main__':
    main()