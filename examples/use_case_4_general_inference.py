#!/usr/bin/env python3
"""
NucleicBERT Use Case 4: General Model Inference

This script demonstrates how to perform general inference with trained NucleicBERT models.
It can be used for sequence analysis, embedding extraction, and predictions on new data.

Usage:
    python examples/use_case_4_general_inference.py --model_path models/nucleicbert.pt --sequence GGGGAAAACCCC

Required inputs:
    - Trained NucleicBERT model checkpoint
    - RNA sequence(s) for analysis
    - Tokenizer file

Outputs:
    - Sequence embeddings
    - Token-level predictions
    - Attention weights
    - Analysis results
"""

import argparse
import os
import sys
import logging
import json
from pathlib import Path

# Add the repo to the path so we can import modules
repo_path = Path(__file__).parent.parent / "repo" / "NucleicBERT"
sys.path.insert(0, str(repo_path))

try:
    import torch
    import numpy as np
    from transformers import PreTrainedTokenizerFast
    import matplotlib.pyplot as plt
    import seaborn as sns

    # Import NucleicBERT modules
    from nucleicbert.models.bert import BERT, NB_CONFIG
    from nucleicbert.inference.inference import ModelInference
    from nucleicbert.pretrain.utils import Config
except ImportError as e:
    print(f"Error importing required modules: {e}")
    print("Make sure the conda environment is activated and all dependencies are installed.")
    sys.exit(1)

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class NucleicBERTInference:
    """Main inference class for NucleicBERT."""

    def __init__(self, model_path, tokenizer_path, device='cpu'):
        """Initialize the inference engine."""
        self.device = device
        self.tokenizer = self.load_tokenizer(tokenizer_path)
        self.model = self.load_model(model_path)

    def load_tokenizer(self, tokenizer_path):
        """Load the nucleotide tokenizer."""
        if not os.path.exists(tokenizer_path):
            logger.error(f"Tokenizer file not found: {tokenizer_path}")
            raise FileNotFoundError(f"Tokenizer not found: {tokenizer_path}")

        try:
            tokenizer = PreTrainedTokenizerFast(tokenizer_file=tokenizer_path)
            logger.info(f"Loaded tokenizer from {tokenizer_path}")
            return tokenizer
        except Exception as e:
            logger.error(f"Failed to load tokenizer: {e}")
            raise

    def load_model(self, model_path):
        """Load the trained NucleicBERT model."""
        if not os.path.exists(model_path):
            logger.error(f"Model file not found: {model_path}")
            raise FileNotFoundError(f"Model not found: {model_path}")

        try:
            # Initialize model with default config
            model = BERT(NB_CONFIG)

            # Load checkpoint
            checkpoint = torch.load(model_path, map_location=self.device)

            # Handle different checkpoint formats
            if 'state_dict' in checkpoint:
                model.load_state_dict(checkpoint['state_dict'], strict=False)
            else:
                model.load_state_dict(checkpoint, strict=False)

            model.to(self.device)
            model.eval()
            logger.info(f"Loaded model from {model_path}")
            return model
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise

    def tokenize_sequence(self, sequence, max_length=1024):
        """Tokenize RNA sequence."""
        try:
            encoded = self.tokenizer(
                sequence,
                truncation=True,
                padding='max_length',
                max_length=max_length,
                return_tensors='pt'
            )
            return encoded
        except Exception as e:
            logger.error(f"Tokenization failed: {e}")
            return None

    def get_embeddings(self, sequence, layer=-1):
        """Extract embeddings from a specific layer."""
        encoded = self.tokenize_sequence(sequence)
        if encoded is None:
            return None

        try:
            with torch.no_grad():
                input_ids = encoded['input_ids'].to(self.device)
                attention_mask = encoded['attention_mask'].to(self.device)

                # Get hidden states from all layers
                outputs = self.model(input_ids, attention_mask, output_hidden_states=True)
                hidden_states = outputs.hidden_states

                # Extract embeddings from specified layer
                embeddings = hidden_states[layer][0]  # Remove batch dimension

                # Only return embeddings for actual sequence tokens
                seq_length = attention_mask.sum().item()
                embeddings = embeddings[:seq_length]

            logger.info(f"Extracted embeddings shape: {embeddings.shape}")
            return embeddings.cpu().numpy()
        except Exception as e:
            logger.error(f"Embedding extraction failed: {e}")
            return None

    def get_attention_weights(self, sequence):
        """Extract attention weights from the model."""
        encoded = self.tokenize_sequence(sequence)
        if encoded is None:
            return None

        try:
            with torch.no_grad():
                input_ids = encoded['input_ids'].to(self.device)
                attention_mask = encoded['attention_mask'].to(self.device)

                outputs = self.model(input_ids, attention_mask, output_attentions=True)
                attentions = outputs.attentions

                # Average across attention heads for last layer
                last_layer_attention = attentions[-1][0]  # Remove batch dimension
                attention_weights = last_layer_attention.mean(dim=0)  # Average heads

                # Only return attention for actual sequence tokens
                seq_length = attention_mask.sum().item()
                attention_weights = attention_weights[:seq_length, :seq_length]

            logger.info(f"Extracted attention weights shape: {attention_weights.shape}")
            return attention_weights.cpu().numpy()
        except Exception as e:
            logger.error(f"Attention extraction failed: {e}")
            return None

    def predict_masked_tokens(self, sequence_with_mask, top_k=5):
        """Predict tokens for masked positions."""
        encoded = self.tokenize_sequence(sequence_with_mask)
        if encoded is None:
            return None

        try:
            with torch.no_grad():
                input_ids = encoded['input_ids'].to(self.device)
                attention_mask = encoded['attention_mask'].to(self.device)

                outputs = self.model(input_ids, attention_mask)
                predictions = outputs.logits

                # Find masked positions
                mask_token_id = self.tokenizer.mask_token_id
                masked_indices = (input_ids == mask_token_id).nonzero(as_tuple=True)

                results = []
                for idx in masked_indices[1]:  # Skip batch dimension
                    token_predictions = predictions[0, idx]
                    top_predictions = torch.topk(token_predictions, top_k)

                    predicted_tokens = []
                    for i, (score, token_id) in enumerate(zip(top_predictions.values, top_predictions.indices)):
                        token = self.tokenizer.decode([token_id])
                        predicted_tokens.append({
                            'rank': i + 1,
                            'token': token,
                            'score': float(score),
                            'probability': float(torch.softmax(token_predictions, dim=0)[token_id])
                        })

                    results.append({
                        'position': int(idx),
                        'predictions': predicted_tokens
                    })

            return results
        except Exception as e:
            logger.error(f"Masked token prediction failed: {e}")
            return None

    def analyze_sequence(self, sequence):
        """Perform comprehensive sequence analysis."""
        results = {
            'sequence': sequence,
            'length': len(sequence),
            'composition': self.get_nucleotide_composition(sequence),
        }

        # Get embeddings
        embeddings = self.get_embeddings(sequence)
        if embeddings is not None:
            results['embeddings'] = {
                'shape': embeddings.shape,
                'mean': float(np.mean(embeddings)),
                'std': float(np.std(embeddings)),
                'norm': float(np.linalg.norm(embeddings))
            }

        # Get attention weights
        attention = self.get_attention_weights(sequence)
        if attention is not None:
            results['attention'] = {
                'shape': attention.shape,
                'max_attention': float(np.max(attention)),
                'mean_attention': float(np.mean(attention))
            }

        return results

    def get_nucleotide_composition(self, sequence):
        """Calculate nucleotide composition."""
        composition = {}
        for nucleotide in ['A', 'U', 'G', 'C']:
            count = sequence.count(nucleotide)
            composition[nucleotide] = {
                'count': count,
                'frequency': count / len(sequence) if len(sequence) > 0 else 0
            }
        return composition

def visualize_attention(attention_weights, sequence, output_path=None):
    """Visualize attention weights as a heatmap."""
    plt.figure(figsize=(10, 10))

    sns.heatmap(
        attention_weights,
        xticklabels=list(sequence) if len(sequence) <= 50 else False,
        yticklabels=list(sequence) if len(sequence) <= 50 else False,
        cmap='Blues',
        square=True
    )

    plt.title('Attention Weights Heatmap')
    plt.xlabel('Position')
    plt.ylabel('Position')

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"Attention visualization saved to {output_path}")
    else:
        plt.show()

    plt.close()

def main():
    parser = argparse.ArgumentParser(description='Perform inference with NucleicBERT')
    parser.add_argument('--model_path', required=True, help='Path to trained model checkpoint')
    parser.add_argument('--tokenizer', required=True, help='Path to tokenizer file')
    parser.add_argument('--sequence', help='RNA sequence to analyze')
    parser.add_argument('--sequence_file', help='File containing RNA sequences')
    parser.add_argument('--masked_sequence', help='Sequence with [MASK] tokens for prediction')
    parser.add_argument('--embeddings', action='store_true', help='Extract sequence embeddings')
    parser.add_argument('--attention', action='store_true', help='Extract attention weights')
    parser.add_argument('--analyze', action='store_true', help='Perform comprehensive analysis')
    parser.add_argument('--visualize_attention', action='store_true', help='Visualize attention weights')
    parser.add_argument('--output_dir', default='outputs', help='Directory to save outputs')
    parser.add_argument('--device', default='cpu', help='Device to use (cpu/cuda)')

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Initialize inference engine
    try:
        inference = NucleicBERTInference(
            model_path=args.model_path,
            tokenizer_path=args.tokenizer,
            device=args.device
        )
        logger.info("Inference engine initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize inference engine: {e}")
        return

    # Process sequences
    sequences = []
    if args.sequence:
        sequences.append(args.sequence)
    elif args.sequence_file:
        try:
            with open(args.sequence_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('>'):
                        sequences.append(line.upper().replace('T', 'U'))
        except Exception as e:
            logger.error(f"Failed to read sequence file: {e}")
            return

    if not sequences and not args.masked_sequence:
        logger.error("No sequences provided. Use --sequence or --sequence_file")
        return

    # Process masked sequence prediction
    if args.masked_sequence:
        logger.info(f"Predicting masked tokens in: {args.masked_sequence}")
        predictions = inference.predict_masked_tokens(args.masked_sequence)
        if predictions:
            print("\nMasked Token Predictions:")
            for pred in predictions:
                print(f"Position {pred['position']}:")
                for p in pred['predictions'][:3]:  # Top 3 predictions
                    print(f"  {p['rank']}. {p['token']} (prob: {p['probability']:.3f})")

    # Process sequences
    for i, sequence in enumerate(sequences):
        logger.info(f"Processing sequence {i+1}: {sequence[:50]}...")

        if args.analyze:
            # Comprehensive analysis
            results = inference.analyze_sequence(sequence)

            # Save results
            output_file = os.path.join(args.output_dir, f'analysis_{i+1}.json')
            with open(output_file, 'w') as f:
                json.dump(results, f, indent=2)

            print(f"\nAnalysis Results for Sequence {i+1}:")
            print(f"Length: {results['length']}")
            print("Composition:")
            for nuc, info in results['composition'].items():
                print(f"  {nuc}: {info['count']} ({info['frequency']:.3f})")

            if 'embeddings' in results:
                emb = results['embeddings']
                print(f"Embeddings: shape={emb['shape']}, mean={emb['mean']:.3f}, std={emb['std']:.3f}")

            if 'attention' in results:
                att = results['attention']
                print(f"Attention: shape={att['shape']}, max={att['max_attention']:.3f}")

        if args.embeddings:
            # Extract embeddings
            embeddings = inference.get_embeddings(sequence)
            if embeddings is not None:
                output_file = os.path.join(args.output_dir, f'embeddings_{i+1}.npy')
                np.save(output_file, embeddings)
                logger.info(f"Embeddings saved to {output_file}")

        if args.attention or args.visualize_attention:
            # Extract attention weights
            attention = inference.get_attention_weights(sequence)
            if attention is not None:
                if args.attention:
                    output_file = os.path.join(args.output_dir, f'attention_{i+1}.npy')
                    np.save(output_file, attention)
                    logger.info(f"Attention weights saved to {output_file}")

                if args.visualize_attention:
                    output_file = os.path.join(args.output_dir, f'attention_{i+1}.png')
                    visualize_attention(attention, sequence, output_file)

    logger.info("Inference completed successfully!")

if __name__ == "__main__":
    main()