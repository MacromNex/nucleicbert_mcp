#!/usr/bin/env python3
"""
NucleicBERT Use Case 5: Saliency Analysis and Interpretability

This script demonstrates how to generate saliency maps and perform interpretability
analysis with NucleicBERT models. It helps understand which parts of RNA sequences
the model focuses on when making predictions.

Usage:
    python examples/use_case_5_saliency_analysis.py --model_path models/nucleicbert.pt --sequence GGGGAAAACCCC --method gradient

Required inputs:
    - Trained NucleicBERT model
    - RNA sequence(s) for analysis
    - Analysis method (gradient, integrated_gradient, attention)

Outputs:
    - Saliency maps
    - Attention visualizations
    - Importance scores per nucleotide
    - Analysis plots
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
    import torch.nn.functional as F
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

class SaliencyAnalyzer:
    """Saliency analysis for NucleicBERT models."""

    def __init__(self, model_path, tokenizer_path, device='cpu'):
        """Initialize the saliency analyzer."""
        self.device = device
        self.tokenizer = self.load_tokenizer(tokenizer_path)
        self.model = self.load_model(model_path)

    def load_tokenizer(self, tokenizer_path):
        """Load the nucleotide tokenizer."""
        if not os.path.exists(tokenizer_path):
            raise FileNotFoundError(f"Tokenizer not found: {tokenizer_path}")

        tokenizer = PreTrainedTokenizerFast(tokenizer_file=tokenizer_path)
        return tokenizer

    def load_model(self, model_path):
        """Load the trained NucleicBERT model."""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")

        # Initialize model
        model = BERT(NB_CONFIG)

        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        if 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'], strict=False)
        else:
            model.load_state_dict(checkpoint, strict=False)

        model.to(self.device)
        model.eval()
        return model

    def gradient_saliency(self, sequence, target_class=None):
        """Compute gradient-based saliency maps."""
        # Tokenize sequence
        encoded = self.tokenizer(
            sequence,
            truncation=True,
            padding='max_length',
            max_length=512,
            return_tensors='pt'
        )

        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)

        # Enable gradients for input embeddings
        input_ids.requires_grad_(True)

        # Forward pass
        outputs = self.model(input_ids, attention_mask)
        logits = outputs.logits

        # Select target for gradient computation
        if target_class is None:
            # Use max prediction as target
            target_class = torch.argmax(logits, dim=-1)

        # Compute gradients
        target_score = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                     target_class.view(-1),
                                     reduction='mean')
        target_score.backward()

        # Get gradients
        gradients = input_ids.grad.abs()  # Take absolute values

        # Get sequence length (excluding padding)
        seq_length = attention_mask.sum().item()
        saliency_scores = gradients[0, :seq_length]

        return saliency_scores.cpu().numpy()

    def integrated_gradients(self, sequence, baseline=None, steps=50):
        """Compute integrated gradients saliency."""
        # Tokenize sequence
        encoded = self.tokenizer(
            sequence,
            truncation=True,
            padding='max_length',
            max_length=512,
            return_tensors='pt'
        )

        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)

        # Create baseline (usually zeros or random)
        if baseline is None:
            baseline = torch.zeros_like(input_ids)
        else:
            baseline = baseline.to(self.device)

        # Generate interpolated inputs
        alphas = torch.linspace(0, 1, steps).to(self.device)
        gradients = []

        for alpha in alphas:
            # Interpolate between baseline and input
            interpolated_input = baseline + alpha * (input_ids - baseline)
            interpolated_input = interpolated_input.round().long()  # Ensure integer tokens
            interpolated_input.requires_grad_(True)

            # Forward pass
            outputs = self.model(interpolated_input, attention_mask)
            logits = outputs.logits

            # Get prediction score
            pred_class = torch.argmax(logits, dim=-1)
            score = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                  pred_class.view(-1),
                                  reduction='mean')

            # Compute gradients
            score.backward()
            gradients.append(interpolated_input.grad.clone())

            # Clear gradients for next iteration
            if interpolated_input.grad is not None:
                interpolated_input.grad.zero_()

        # Average gradients and compute integrated gradients
        avg_gradients = torch.stack(gradients).mean(dim=0)
        integrated_grads = (input_ids - baseline) * avg_gradients

        # Get sequence length
        seq_length = attention_mask.sum().item()
        saliency_scores = integrated_grads[0, :seq_length].abs()

        return saliency_scores.cpu().numpy()

    def attention_analysis(self, sequence):
        """Extract and analyze attention patterns."""
        encoded = self.tokenizer(
            sequence,
            truncation=True,
            padding='max_length',
            max_length=512,
            return_tensors='pt'
        )

        input_ids = encoded['input_ids'].to(self.device)
        attention_mask = encoded['attention_mask'].to(self.device)

        with torch.no_grad():
            outputs = self.model(input_ids, attention_mask, output_attentions=True)
            attentions = outputs.attentions

        # Get sequence length
        seq_length = attention_mask.sum().item()

        # Process attention from all layers
        attention_data = {}
        for i, layer_attention in enumerate(attentions):
            # Average across attention heads
            avg_attention = layer_attention[0].mean(dim=0)
            avg_attention = avg_attention[:seq_length, :seq_length]
            attention_data[f'layer_{i}'] = avg_attention.cpu().numpy()

        # Compute attention scores (sum of attention received by each token)
        last_layer_attention = attentions[-1][0].mean(dim=0)
        attention_scores = last_layer_attention.sum(dim=0)[:seq_length]

        return attention_data, attention_scores.cpu().numpy()

    def analyze_sequence(self, sequence, methods=['gradient', 'attention']):
        """Perform comprehensive saliency analysis."""
        results = {
            'sequence': sequence,
            'length': len(sequence),
            'methods': {}
        }

        # Gradient saliency
        if 'gradient' in methods:
            try:
                gradient_scores = self.gradient_saliency(sequence)
                results['methods']['gradient'] = gradient_scores
                logger.info("Computed gradient saliency")
            except Exception as e:
                logger.error(f"Gradient saliency failed: {e}")

        # Integrated gradients
        if 'integrated_gradients' in methods:
            try:
                ig_scores = self.integrated_gradients(sequence)
                results['methods']['integrated_gradients'] = ig_scores
                logger.info("Computed integrated gradients")
            except Exception as e:
                logger.error(f"Integrated gradients failed: {e}")

        # Attention analysis
        if 'attention' in methods:
            try:
                attention_data, attention_scores = self.attention_analysis(sequence)
                results['methods']['attention'] = {
                    'scores': attention_scores,
                    'maps': attention_data
                }
                logger.info("Computed attention analysis")
            except Exception as e:
                logger.error(f"Attention analysis failed: {e}")

        return results

def visualize_saliency(sequence, saliency_scores, method_name, output_path=None):
    """Visualize saliency scores as a bar plot."""
    plt.figure(figsize=(max(12, len(sequence) * 0.5), 6))

    # Create bar plot
    positions = range(len(sequence))
    bars = plt.bar(positions, saliency_scores, alpha=0.7)

    # Color bars based on importance
    max_score = max(saliency_scores) if len(saliency_scores) > 0 else 1
    for i, bar in enumerate(bars):
        normalized_score = saliency_scores[i] / max_score if max_score > 0 else 0
        bar.set_color(plt.cm.Reds(normalized_score))

    # Customize plot
    plt.xlabel('Nucleotide Position')
    plt.ylabel('Importance Score')
    plt.title(f'{method_name} Saliency Analysis')
    plt.xticks(positions, list(sequence), rotation=45 if len(sequence) > 20 else 0)

    # Add value labels on bars
    for i, score in enumerate(saliency_scores):
        plt.text(i, score + max_score * 0.01, f'{score:.3f}',
                ha='center', va='bottom', fontsize=8)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saliency plot saved to {output_path}")
    else:
        plt.show()

    plt.close()

def visualize_attention_heatmap(attention_map, sequence, layer_name, output_path=None):
    """Visualize attention as a heatmap."""
    plt.figure(figsize=(10, 10))

    # Create heatmap
    sns.heatmap(
        attention_map,
        xticklabels=list(sequence) if len(sequence) <= 50 else False,
        yticklabels=list(sequence) if len(sequence) <= 50 else False,
        cmap='Blues',
        square=True,
        cbar=True
    )

    plt.title(f'Attention Heatmap - {layer_name}')
    plt.xlabel('Key Position')
    plt.ylabel('Query Position')

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"Attention heatmap saved to {output_path}")
    else:
        plt.show()

    plt.close()

def save_results(results, output_path):
    """Save analysis results to a file."""
    import json

    # Convert numpy arrays to lists for JSON serialization
    json_results = {
        'sequence': results['sequence'],
        'length': results['length'],
        'methods': {}
    }

    for method, data in results['methods'].items():
        if method == 'attention':
            json_results['methods'][method] = {
                'scores': data['scores'].tolist(),
                'maps': {k: v.tolist() for k, v in data['maps'].items()}
            }
        else:
            json_results['methods'][method] = data.tolist()

    with open(output_path, 'w') as f:
        json.dump(json_results, f, indent=2)

    logger.info(f"Results saved to {output_path}")

def main():
    parser = argparse.ArgumentParser(description='Perform saliency analysis with NucleicBERT')
    parser.add_argument('--model_path', required=True, help='Path to trained model checkpoint')
    parser.add_argument('--tokenizer', required=True, help='Path to tokenizer file')
    parser.add_argument('--sequence', help='RNA sequence to analyze')
    parser.add_argument('--sequence_file', help='File containing RNA sequences')
    parser.add_argument('--methods', nargs='+',
                       choices=['gradient', 'integrated_gradients', 'attention'],
                       default=['gradient', 'attention'],
                       help='Analysis methods to use')
    parser.add_argument('--output_dir', default='saliency_outputs', help='Directory to save outputs')
    parser.add_argument('--visualize', action='store_true', help='Generate visualizations')
    parser.add_argument('--device', default='cpu', help='Device to use (cpu/cuda)')

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Initialize analyzer
    try:
        analyzer = SaliencyAnalyzer(
            model_path=args.model_path,
            tokenizer_path=args.tokenizer,
            device=args.device
        )
        logger.info("Saliency analyzer initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize analyzer: {e}")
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

    if not sequences:
        logger.error("No sequences provided. Use --sequence or --sequence_file")
        return

    # Analyze sequences
    for i, sequence in enumerate(sequences):
        logger.info(f"Analyzing sequence {i+1}: {sequence[:50]}...")

        # Perform analysis
        results = analyzer.analyze_sequence(sequence, methods=args.methods)

        # Save results
        output_file = os.path.join(args.output_dir, f'saliency_results_{i+1}.json')
        save_results(results, output_file)

        # Generate visualizations
        if args.visualize:
            for method, data in results['methods'].items():
                if method == 'attention':
                    # Plot attention scores
                    if 'scores' in data:
                        output_plot = os.path.join(args.output_dir, f'attention_scores_{i+1}.png')
                        visualize_saliency(sequence, data['scores'], 'Attention', output_plot)

                    # Plot attention heatmaps for each layer
                    if 'maps' in data:
                        for layer_name, attention_map in data['maps'].items():
                            output_plot = os.path.join(args.output_dir, f'attention_heatmap_{i+1}_{layer_name}.png')
                            visualize_attention_heatmap(attention_map, sequence, layer_name, output_plot)
                else:
                    # Plot saliency scores
                    output_plot = os.path.join(args.output_dir, f'{method}_saliency_{i+1}.png')
                    visualize_saliency(sequence, data, method.replace('_', ' ').title(), output_plot)

        # Print summary
        print(f"\nAnalysis Results for Sequence {i+1}:")
        print(f"Sequence: {sequence}")
        print(f"Length: {len(sequence)}")

        for method, data in results['methods'].items():
            if method == 'attention' and 'scores' in data:
                scores = data['scores']
            else:
                scores = data

            if len(scores) > 0:
                max_idx = np.argmax(scores)
                print(f"{method.title()} - Most important nucleotide: {sequence[max_idx]} at position {max_idx+1} (score: {scores[max_idx]:.4f})")

    logger.info("Saliency analysis completed successfully!")

if __name__ == "__main__":
    main()