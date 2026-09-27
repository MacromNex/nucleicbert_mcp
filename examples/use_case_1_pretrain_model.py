#!/usr/bin/env python3
"""
NucleicBERT Use Case 1: Pre-train Language Model on RNA Sequences

This script demonstrates how to pre-train the NucleicBERT model on RNA sequence data
using masked language modeling. The model learns contextual representations of
nucleotide sequences that can later be fine-tuned for downstream tasks.

Usage:
    python examples/use_case_1_pretrain_model.py --config configs/pretrain.yml --data_dir examples/data/sequences/

Required inputs:
    - RNA sequence data (FASTA or text files)
    - Configuration file (YAML format)
    - Tokenizer file

Outputs:
    - Trained model checkpoints
    - Training logs and metrics
    - Validation results
"""

import argparse
import os
import sys
import logging
from pathlib import Path

# Add the repo to the path so we can import modules
repo_path = Path(__file__).parent.parent / "repo" / "NucleicBERT"
sys.path.insert(0, str(repo_path))

try:
    import torch
    import pytorch_lightning as pl
    from torch.utils.data import DataLoader
    from transformers import PreTrainedTokenizerFast
    from pytorch_lightning.loggers import WandbLogger, TensorBoardLogger
    from pytorch_lightning.callbacks import ModelCheckpoint

    # Import NucleicBERT modules
    from nucleicbert.pretrain.pretrainingdataset import RNASeqDataset
    from nucleicbert.pretrain.pretrainingmodule import PreTrainingModule
    from nucleicbert.pretrain.utils import Config, load_config, load_input_lines
except ImportError as e:
    print(f"Error importing required modules: {e}")
    print("Make sure the conda environment is activated and all dependencies are installed.")
    sys.exit(1)

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def setup_directories(config_path):
    """Setup required directories for training."""
    config = load_config(config_path)

    # Create directories if they don't exist
    os.makedirs(config.logging_config['save_dir'], exist_ok=True)
    os.makedirs(config.run_config['ckpt_dir'], exist_ok=True)

    return config

def load_tokenizer(tokenizer_path):
    """Load the nucleotide tokenizer."""
    if not os.path.exists(tokenizer_path):
        logger.error(f"Tokenizer file not found: {tokenizer_path}")
        logger.info("You need to create a tokenizer file. See nucleicbert/tokenizers/ for examples.")
        return None

    try:
        tokenizer = PreTrainedTokenizerFast(tokenizer_file=tokenizer_path)
        logger.info(f"Loaded tokenizer from {tokenizer_path}")
        return tokenizer
    except Exception as e:
        logger.error(f"Failed to load tokenizer: {e}")
        return None

def prepare_dataset(data_dir, tokenizer, config):
    """Prepare the RNA sequence dataset for training."""
    if not os.path.exists(data_dir):
        logger.error(f"Data directory not found: {data_dir}")
        logger.info("Please provide RNA sequence data in FASTA or text format.")
        return None

    try:
        # Load sequences from data directory
        input_sequences = load_input_lines(data_dir)
        logger.info(f"Loaded {len(input_sequences)} sequences from {data_dir}")

        # Create dataset
        dataset = RNASeqDataset(
            input=input_sequences,
            tokenizer=tokenizer,
            max_length=config.model_config['max_length'],
            mask_lm_prob=config.run_config['mask_lm_prob']
        )

        logger.info(f"Created dataset with {len(dataset)} sequences")
        return dataset
    except Exception as e:
        logger.error(f"Failed to create dataset: {e}")
        return None

def create_data_loaders(dataset, config):
    """Create training and validation data loaders."""
    # Split dataset
    train_size = int(config.run_config['data_split_ratio'] * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.run_config['batch_size'],
        shuffle=True,
        num_workers=min(config.run_config['num_workers'], 4),  # Limit for demo
        persistent_workers=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.run_config['batch_size'],
        shuffle=False,
        num_workers=min(config.run_config['num_workers'], 4),
        persistent_workers=True
    )

    logger.info(f"Created data loaders: train={len(train_dataset)}, val={len(val_dataset)}")
    return train_loader, val_loader

def setup_model(config, tokenizer):
    """Initialize the pre-training model."""
    try:
        model = PreTrainingModule(
            model_config=config.model_config,
            run_config=config.run_config,
            tokenizer=tokenizer
        )
        logger.info("Initialized pre-training model")
        return model
    except Exception as e:
        logger.error(f"Failed to initialize model: {e}")
        return None

def setup_trainer(config):
    """Setup the PyTorch Lightning trainer."""
    # Setup logger
    if config.run_config['logger_type'] == 'wandb':
        pl_logger = WandbLogger(
            project=config.logging_config['project'],
            name=config.logging_config['name'],
            save_dir=config.logging_config['save_dir']
        )
    else:
        pl_logger = TensorBoardLogger(
            save_dir=config.logging_config['save_dir'],
            name=config.logging_config['name']
        )

    # Setup callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath=config.run_config['ckpt_dir'],
        filename='nucleicbert-{epoch}-{val_loss:.2f}',
        monitor='val_loss',
        mode='min',
        save_top_k=3
    )

    # Create trainer
    trainer = pl.Trainer(
        max_epochs=config.run_config['max_epochs'],
        logger=pl_logger,
        callbacks=[checkpoint_callback],
        accelerator=config.trainer_config.get('accelerator', 'cpu'),
        devices=config.trainer_config.get('devices', 1),
        log_every_n_steps=config.trainer_config.get('log_every_n_steps', 50),
        accumulate_grad_batches=config.trainer_config.get('accumulate_grad_batches', 1),
        gradient_clip_val=config.trainer_config.get('gradient_clip_val', 1.0)
    )

    return trainer

def main():
    parser = argparse.ArgumentParser(description='Pre-train NucleicBERT on RNA sequences')
    parser.add_argument('--config', required=True, help='Path to configuration YAML file')
    parser.add_argument('--data_dir', required=True, help='Directory containing RNA sequence data')
    parser.add_argument('--tokenizer', help='Path to tokenizer file (optional, will use config)')
    parser.add_argument('--dry_run', action='store_true', help='Setup everything but don\'t train')

    args = parser.parse_args()

    logger.info("Starting NucleicBERT pre-training...")
    logger.info(f"Config: {args.config}")
    logger.info(f"Data directory: {args.data_dir}")

    # Setup configuration
    config = setup_directories(args.config)

    # Load tokenizer
    tokenizer_path = args.tokenizer or config.run_config['tokenizer_file']
    tokenizer = load_tokenizer(tokenizer_path)
    if tokenizer is None:
        return

    # Prepare dataset
    dataset = prepare_dataset(args.data_dir, tokenizer, config)
    if dataset is None:
        return

    # Create data loaders
    train_loader, val_loader = create_data_loaders(dataset, config)

    # Setup model
    model = setup_model(config, tokenizer)
    if model is None:
        return

    # Setup trainer
    trainer = setup_trainer(config)

    if args.dry_run:
        logger.info("Dry run completed successfully. Model and data loaders are ready.")
        logger.info(f"Training would use {len(train_loader)} batches per epoch")
        return

    # Start training
    logger.info("Starting training...")
    try:
        trainer.fit(model, train_loader, val_loader)
        logger.info("Training completed successfully!")
        logger.info(f"Best model saved to: {trainer.checkpoint_callback.best_model_path}")
    except Exception as e:
        logger.error(f"Training failed: {e}")
        return

if __name__ == "__main__":
    main()