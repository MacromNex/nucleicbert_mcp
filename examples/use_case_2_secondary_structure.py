#!/usr/bin/env python3
"""
NucleicBERT Use Case 2: RNA Secondary Structure Prediction

This script demonstrates how to fine-tune NucleicBERT for RNA secondary structure
prediction. The model predicts structural elements like stems, loops, bulges,
and hairpins from RNA sequences.

Usage:
    python examples/use_case_2_secondary_structure.py --config configs/secstr.yml --data_file examples/data/secstr_data.csv

Required inputs:
    - RNA sequences with secondary structure annotations (CSV format)
    - Pre-trained NucleicBERT model weights
    - Configuration file

Outputs:
    - Fine-tuned model for secondary structure prediction
    - Prediction accuracies and metrics
    - Structure predictions on new sequences
"""

import argparse
import os
import sys
import logging
import pandas as pd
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
    from nucleicbert.downstream.secstrdataset import RNASecStr2DDataset
    from nucleicbert.downstream.secstrmodule import SecondaryStructure2DPredictor
    from nucleicbert.pretrain.utils import Config, load_config
    from nucleicbert.inference.inference import ModelInference
except ImportError as e:
    print(f"Error importing required modules: {e}")
    print("Make sure the conda environment is activated and all dependencies are installed.")
    sys.exit(1)

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_data(data_file):
    """Load RNA sequence data with secondary structure annotations."""
    if not os.path.exists(data_file):
        logger.error(f"Data file not found: {data_file}")
        logger.info("Expected CSV format with columns: sequence, structure")
        logger.info("Example:")
        logger.info("sequence,structure")
        logger.info("GGGGAAAACCCC,((((....))))")
        logger.info("AUCGAUCGAUCG,............")
        return None

    try:
        df = pd.read_csv(data_file)
        required_cols = ['sequence', 'structure']

        if not all(col in df.columns for col in required_cols):
            logger.error(f"Data file must contain columns: {required_cols}")
            logger.info(f"Found columns: {list(df.columns)}")
            return None

        logger.info(f"Loaded {len(df)} sequences with secondary structures")
        return df
    except Exception as e:
        logger.error(f"Failed to load data: {e}")
        return None

def prepare_dataset(data_file, tokenizer, config, is_train=True):
    """Prepare dataset for secondary structure prediction."""
    try:
        dataset = RNASecStr2DDataset(
            data_dir=data_file,
            tokenizer=tokenizer,
            max_length=config.model_config['max_length'],
            min_length=1
        )

        logger.info(f"Created {'training' if is_train else 'validation'} dataset with {len(dataset)} samples")
        return dataset
    except Exception as e:
        logger.error(f"Failed to create dataset: {e}")
        return None

def create_data_loaders(data_file, tokenizer, config):
    """Create training and validation data loaders."""
    # Create datasets - using same file for simplicity in demo
    train_dataset = prepare_dataset(data_file, tokenizer, config, is_train=True)
    if train_dataset is None:
        return None, None

    val_dataset = prepare_dataset(data_file, tokenizer, config, is_train=False)
    if val_dataset is None:
        return None, None

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.run_config['batch_size'],
        shuffle=True,
        num_workers=min(config.run_config['num_workers'], 4),
        persistent_workers=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.run_config['batch_size'],
        shuffle=False,
        num_workers=min(config.run_config['num_workers'], 4),
        persistent_workers=True
    )

    return train_loader, val_loader

def setup_model(config, tokenizer):
    """Initialize the secondary structure prediction model."""
    try:
        model = SecondaryStructure2DPredictor(
            model_config=config.model_config,
            run_config=config.run_config,
            tokenizer=tokenizer
        )

        # Load pre-trained weights if specified
        if config.run_config.get('pretrained_path'):
            pretrained_path = config.run_config['pretrained_path']
            if os.path.exists(pretrained_path):
                logger.info(f"Loading pre-trained weights from {pretrained_path}")
                checkpoint = torch.load(pretrained_path, map_location='cpu')
                model.load_state_dict(checkpoint, strict=False)
            else:
                logger.warning(f"Pre-trained weights not found: {pretrained_path}")

        logger.info("Initialized secondary structure prediction model")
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
        filename='secstr-{epoch}-{val_accuracy:.4f}',
        monitor='val_accuracy',
        mode='max',
        save_top_k=3
    )

    # Create trainer
    trainer = pl.Trainer(
        max_epochs=config.run_config['max_epochs'],
        logger=pl_logger,
        callbacks=[checkpoint_callback],
        accelerator=config.trainer_config.get('accelerator', 'cpu'),
        devices=config.trainer_config.get('devices', 1),
        log_every_n_steps=config.trainer_config.get('log_every_n_steps', 100),
        gradient_clip_val=config.trainer_config.get('gradient_clip_val', 1.0)
    )

    return trainer

def predict_structure(model, sequence, tokenizer, max_length=600):
    """Predict secondary structure for a single sequence."""
    try:
        # Tokenize sequence
        encoded = tokenizer(
            sequence,
            truncation=True,
            padding='max_length',
            max_length=max_length,
            return_tensors='pt'
        )

        # Make prediction
        model.eval()
        with torch.no_grad():
            outputs = model(encoded['input_ids'], encoded['attention_mask'])
            predictions = torch.argmax(outputs.logits, dim=-1)

        # Convert predictions to structure notation
        structure_map = {0: '.', 1: '(', 2: ')'}  # Simplified mapping
        predicted_structure = ''.join([structure_map.get(p.item(), '.') for p in predictions[0]])

        return predicted_structure[:len(sequence)]
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description='Train NucleicBERT for secondary structure prediction')
    parser.add_argument('--config', required=True, help='Path to configuration YAML file')
    parser.add_argument('--train_data', required=True, help='Training data CSV file')
    parser.add_argument('--val_data', help='Validation data CSV file (optional)')
    parser.add_argument('--tokenizer', help='Path to tokenizer file (optional, will use config)')
    parser.add_argument('--predict', help='RNA sequence to predict structure for')
    parser.add_argument('--model_path', help='Path to trained model for prediction')
    parser.add_argument('--dry_run', action='store_true', help='Setup everything but don\'t train')

    args = parser.parse_args()

    logger.info("Starting NucleicBERT secondary structure prediction...")

    # Load configuration
    config = load_config(args.config)

    # Load tokenizer
    tokenizer_path = args.tokenizer or config.run_config['tokenizer_file']
    if not os.path.exists(tokenizer_path):
        logger.error(f"Tokenizer file not found: {tokenizer_path}")
        return

    tokenizer = PreTrainedTokenizerFast(tokenizer_file=tokenizer_path)

    # If prediction mode
    if args.predict:
        if not args.model_path:
            logger.error("Model path required for prediction mode")
            return

        # Load model and predict
        model = setup_model(config, tokenizer)
        if model is None:
            return

        # Load trained weights
        checkpoint = torch.load(args.model_path, map_location='cpu')
        model.load_state_dict(checkpoint, strict=False)

        # Make prediction
        structure = predict_structure(model, args.predict, tokenizer)
        if structure:
            print(f"\nSequence:  {args.predict}")
            print(f"Structure: {structure}")
        return

    # Load training data
    train_df = load_data(args.train_data)
    if train_df is None:
        return

    # Load validation data or split training data
    if args.val_data:
        val_df = load_data(args.val_data)
        if val_df is None:
            return
    else:
        # Split training data
        split_idx = int(len(train_df) * 0.8)
        val_df = train_df.iloc[split_idx:].copy()
        train_df = train_df.iloc[:split_idx].copy()
        logger.info(f"Split data: train={len(train_df)}, val={len(val_df)}")

    # Create data loaders
    train_loader, val_loader = create_data_loaders(args.train_data, tokenizer, config)
    if train_loader is None:
        return

    # Setup model
    model = setup_model(config, tokenizer)
    if model is None:
        return

    # Setup trainer
    trainer = setup_trainer(config)

    if args.dry_run:
        logger.info("Dry run completed successfully. Model and data loaders are ready.")
        return

    # Start training
    logger.info("Starting training...")
    try:
        trainer.fit(model, train_loader, val_loader)
        logger.info("Training completed successfully!")
        logger.info(f"Best model saved to: {trainer.checkpoint_callback.best_model_path}")
    except Exception as e:
        logger.error(f"Training failed: {e}")

if __name__ == "__main__":
    main()