#!/usr/bin/env python3
"""
NucleicBERT Use Case 3: Contact Map/Distance Map Prediction

This script demonstrates how to use NucleicBERT for predicting nucleotide-nucleotide
contacts in RNA structures. The model predicts contact maps showing which nucleotides
are in close spatial proximity in the 3D structure.

Usage:
    python examples/use_case_3_contact_map.py --config configs/contactmap.yml --input_dir examples/data/contactmap/

Required inputs:
    - RNA sequences (text files)
    - Contact map targets (numpy arrays or distance matrices)
    - Pre-trained NucleicBERT model weights

Outputs:
    - Predicted contact maps
    - Contact prediction accuracy metrics
    - Visualization of predicted contacts
"""

import argparse
import os
import sys
import logging
import numpy as np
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
    import matplotlib.pyplot as plt
    import seaborn as sns

    # Import NucleicBERT modules
    from nucleicbert.downstream.closenessmodule import ClosenessPredictor
    from nucleicbert.downstream.closenessdataset import RNAClosenessDataset
    from nucleicbert.pretrain.utils import Config, load_config
except ImportError as e:
    print(f"Error importing required modules: {e}")
    print("Make sure the conda environment is activated and all dependencies are installed.")
    sys.exit(1)

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_sequence_data(input_dir):
    """Load RNA sequence files from input directory."""
    if not os.path.exists(input_dir):
        logger.error(f"Input directory not found: {input_dir}")
        return None

    sequence_files = []
    for file in os.listdir(input_dir):
        if file.endswith(('.txt', '.fasta', '.fa')):
            sequence_files.append(os.path.join(input_dir, file))

    if not sequence_files:
        logger.error("No sequence files found in input directory")
        logger.info("Expected .txt, .fasta, or .fa files containing RNA sequences")
        return None

    sequences = []
    for file_path in sequence_files:
        try:
            with open(file_path, 'r') as f:
                content = f.read().strip()
                # Handle FASTA format
                if content.startswith('>'):
                    lines = content.split('\n')
                    sequence = ''.join(line for line in lines if not line.startswith('>'))
                else:
                    sequence = content
                sequences.append(sequence.upper().replace('T', 'U'))  # Convert to RNA
        except Exception as e:
            logger.warning(f"Failed to read {file_path}: {e}")

    logger.info(f"Loaded {len(sequences)} sequences")
    return sequences

def load_contact_targets(target_dir, sequences):
    """Load contact map targets (distance matrices)."""
    if not os.path.exists(target_dir):
        logger.warning(f"Target directory not found: {target_dir}")
        logger.info("Will generate dummy contact maps for demonstration")
        return generate_dummy_contacts(sequences)

    target_files = []
    for file in os.listdir(target_dir):
        if file.endswith(('.npy', '.txt')):
            target_files.append(os.path.join(target_dir, file))

    if len(target_files) != len(sequences):
        logger.warning(f"Mismatch: {len(sequences)} sequences but {len(target_files)} targets")
        return generate_dummy_contacts(sequences)

    targets = []
    for file_path in target_files:
        try:
            if file_path.endswith('.npy'):
                contact_map = np.load(file_path)
            else:
                contact_map = np.loadtxt(file_path)
            targets.append(contact_map)
        except Exception as e:
            logger.warning(f"Failed to load {file_path}: {e}")

    logger.info(f"Loaded {len(targets)} contact map targets")
    return targets

def generate_dummy_contacts(sequences):
    """Generate dummy contact maps for demonstration purposes."""
    targets = []
    for seq in sequences:
        seq_len = len(seq)
        # Create a simple contact map with some random contacts
        contact_map = np.zeros((seq_len, seq_len))

        # Add some base pair contacts (simplified)
        for i in range(seq_len - 3):
            if np.random.random() > 0.7:  # Random chance of contact
                j = min(i + np.random.randint(3, 10), seq_len - 1)
                contact_map[i, j] = 1
                contact_map[j, i] = 1  # Symmetric

        targets.append(contact_map)

    logger.info(f"Generated {len(targets)} dummy contact maps")
    return targets

def prepare_dataset(sequences, targets, tokenizer, config, is_train=True):
    """Prepare dataset for contact map prediction."""
    try:
        dataset = RNAClosenessDataset(
            input_seq=sequences,
            target=targets,
            tokenizer=tokenizer,
            max_length=config.model_config['max_length'],
            min_length=1,
            distance_threshold=config.run_config.get('distance_threshold', 8.0)
        )

        logger.info(f"Created {'training' if is_train else 'validation'} dataset with {len(dataset)} samples")
        return dataset
    except Exception as e:
        logger.error(f"Failed to create dataset: {e}")
        return None

def create_data_loaders(sequences, targets, tokenizer, config):
    """Create training and validation data loaders."""
    # Split data
    split_idx = int(len(sequences) * config.run_config['data_split_ratio'])
    train_sequences = sequences[:split_idx]
    train_targets = targets[:split_idx]
    val_sequences = sequences[split_idx:]
    val_targets = targets[split_idx:]

    # Create datasets
    train_dataset = prepare_dataset(train_sequences, train_targets, tokenizer, config, is_train=True)
    if train_dataset is None:
        return None, None

    val_dataset = prepare_dataset(val_sequences, val_targets, tokenizer, config, is_train=False)
    if val_dataset is None:
        return None, None

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.run_config['batch_size'],
        shuffle=True,
        num_workers=min(config.run_config['num_workers'], 2),  # Smaller for contact maps
        persistent_workers=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.run_config['batch_size'],
        shuffle=False,
        num_workers=min(config.run_config['num_workers'], 2),
        persistent_workers=True
    )

    return train_loader, val_loader

def setup_model(config):
    """Initialize the contact map prediction model."""
    try:
        model = ClosenessModule(config)

        # Load pre-trained weights if specified
        if config.run_config.get('pretrained_path'):
            pretrained_path = config.run_config['pretrained_path']
            if os.path.exists(pretrained_path):
                logger.info(f"Loading pre-trained weights from {pretrained_path}")
                checkpoint = torch.load(pretrained_path, map_location='cpu')
                model.load_state_dict(checkpoint, strict=False)
            else:
                logger.warning(f"Pre-trained weights not found: {pretrained_path}")

        logger.info("Initialized contact map prediction model")
        return model
    except Exception as e:
        logger.error(f"Failed to initialize model: {e}")
        return None

def predict_contact_map(model, sequence, tokenizer, max_length=512):
    """Predict contact map for a single sequence."""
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
            # Apply sigmoid to get contact probabilities
            contact_probs = torch.sigmoid(outputs.logits)

        # Convert to numpy and resize to sequence length
        seq_len = len(sequence)
        contact_map = contact_probs[0].cpu().numpy()
        contact_map = contact_map[:seq_len, :seq_len]

        return contact_map
    except Exception as e:
        logger.error(f"Contact map prediction failed: {e}")
        return None

def visualize_contact_map(contact_map, sequence, output_path=None, threshold=0.5):
    """Visualize the predicted contact map."""
    plt.figure(figsize=(10, 10))

    # Binarize contact map with threshold
    binary_map = (contact_map > threshold).astype(int)

    # Create heatmap
    sns.heatmap(binary_map, cmap='Reds', cbar=True, square=True)
    plt.title(f'Contact Map (threshold={threshold})')
    plt.xlabel('Nucleotide Position')
    plt.ylabel('Nucleotide Position')

    # Add sequence labels if short enough
    if len(sequence) <= 50:
        plt.xticks(range(len(sequence)), list(sequence))
        plt.yticks(range(len(sequence)), list(sequence))

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"Contact map visualization saved to {output_path}")
    else:
        plt.show()

    plt.close()

def main():
    parser = argparse.ArgumentParser(description='Train NucleicBERT for contact map prediction')
    parser.add_argument('--config', required=True, help='Path to configuration YAML file')
    parser.add_argument('--input_dir', required=True, help='Directory containing RNA sequence files')
    parser.add_argument('--target_dir', help='Directory containing contact map targets')
    parser.add_argument('--tokenizer', help='Path to tokenizer file (optional, will use config)')
    parser.add_argument('--predict', help='RNA sequence to predict contact map for')
    parser.add_argument('--model_path', help='Path to trained model for prediction')
    parser.add_argument('--visualize', action='store_true', help='Visualize predicted contact map')
    parser.add_argument('--output_plot', help='Path to save contact map visualization')
    parser.add_argument('--dry_run', action='store_true', help='Setup everything but don\'t train')

    args = parser.parse_args()

    logger.info("Starting NucleicBERT contact map prediction...")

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
        model = setup_model(config)
        if model is None:
            return

        # Load trained weights
        checkpoint = torch.load(args.model_path, map_location='cpu')
        model.load_state_dict(checkpoint, strict=False)

        # Make prediction
        contact_map = predict_contact_map(model, args.predict, tokenizer)
        if contact_map is not None:
            logger.info(f"Predicted contact map shape: {contact_map.shape}")
            print(f"\nSequence: {args.predict}")
            print(f"Contact map shape: {contact_map.shape}")
            print(f"Max contact probability: {contact_map.max():.3f}")
            print(f"Number of predicted contacts (>0.5): {(contact_map > 0.5).sum()}")

            if args.visualize:
                visualize_contact_map(contact_map, args.predict, args.output_plot)

        return

    # Load sequence data
    sequences = load_sequence_data(args.input_dir)
    if sequences is None:
        return

    # Load contact map targets
    target_dir = args.target_dir or os.path.join(args.input_dir, 'targets')
    targets = load_contact_targets(target_dir, sequences)

    # Create data loaders
    train_loader, val_loader = create_data_loaders(sequences, targets, tokenizer, config)
    if train_loader is None:
        return

    # Setup model
    model = setup_model(config)
    if model is None:
        return

    if args.dry_run:
        logger.info("Dry run completed successfully. Model and data loaders are ready.")
        return

    # Setup trainer
    pl_logger = TensorBoardLogger(
        save_dir=config.logging_config['save_dir'],
        name=config.logging_config['name']
    )

    checkpoint_callback = ModelCheckpoint(
        dirpath=config.run_config['ckpt_dir'],
        filename='contactmap-{epoch}-{val_loss:.4f}',
        monitor='val_loss',
        mode='min',
        save_top_k=3
    )

    trainer = pl.Trainer(
        max_epochs=config.run_config['max_epochs'],
        logger=pl_logger,
        callbacks=[checkpoint_callback],
        accelerator=config.trainer_config.get('accelerator', 'cpu'),
        devices=config.trainer_config.get('devices', 1),
        log_every_n_steps=config.trainer_config.get('log_every_n_steps', 100),
        gradient_clip_val=config.trainer_config.get('gradient_clip_val', 1.0)
    )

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