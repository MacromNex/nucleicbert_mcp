#!/usr/bin/env python3
"""
Script: saliency_analysis.py
Description: Generate saliency maps and interpretability analysis for NucleicBERT

Original Use Case: examples/use_case_5_saliency_analysis.py
Dependencies Removed: Inlined gradient computation and visualization logic

Usage:
    python scripts/saliency_analysis.py --model models/nucleicbert.pt --sequence GGGGAAAACCCC

Example:
    python scripts/saliency_analysis.py --model models/nucleicbert.pt --sequence GGGGAAAACCCC --output results/saliency.json
"""

# ==============================================================================
# Minimal Imports (only essential packages)
# ==============================================================================
import argparse
import json
import logging
import os
from pathlib import Path
from typing import Union, Optional, Dict, Any, List

# Essential ML packages
import torch
import torch.nn.functional as F
import numpy as np
from transformers import PreTrainedTokenizerFast
import matplotlib.pyplot as plt
import seaborn as sns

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
        "max_length": 512
    },
    "analysis_config": {
        "methods": ["gradient", "attention"],
        "max_length": 512,
        "device": "cpu",
        "ig_steps": 50  # Integrated gradients steps
    },
    "tokenizer_file": "examples/data/noncoding_seqs.json"
}

# ==============================================================================
# Inlined Utility Functions (simplified from repo)
# ==============================================================================
def load_tokenizer(tokenizer_path: Path) -> PreTrainedTokenizerFast:
    """Load nucleotide tokenizer."""
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Tokenizer file not found: {tokenizer_path}")

    return PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_path))

def create_minimal_bert():
    """Create minimal BERT model for saliency analysis."""
    from transformers import BertConfig, BertModel

    config = BertConfig(
        vocab_size=DEFAULT_CONFIG['model_config']['vocab_size'],
        hidden_size=DEFAULT_CONFIG['model_config']['hidden_size'],
        num_attention_heads=DEFAULT_CONFIG['model_config']['num_attention_heads'],
        num_hidden_layers=DEFAULT_CONFIG['model_config']['num_hidden_layers'],
        intermediate_size=DEFAULT_CONFIG['model_config']['intermediate_size'],
        max_position_embeddings=DEFAULT_CONFIG['model_config']['max_length']
    )

    return BertModel(config)

def load_nucleicbert_model(model_path: Path, device: str = 'cpu'):
    """Load NucleicBERT model for saliency analysis."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    # Try to load repo model first
    try:
        import sys
        repo_path = Path(__file__).parent.parent / "repo" / "NucleicBERT"
        sys.path.insert(0, str(repo_path))

        from nucleicbert.models.bert import BERT, NB_CONFIG
        model = BERT(NB_CONFIG)
    except ImportError:
        # Fallback to minimal BERT
        model = create_minimal_bert()

    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    if 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'], strict=False)
    else:
        model.load_state_dict(checkpoint, strict=False)

    model.to(device)
    model.eval()

    return model

class SaliencyAnalyzer:
    """Saliency analysis for NucleicBERT models."""

    def __init__(self, model_path: Path, tokenizer_path: Path, device: str = 'cpu'):
        """Initialize the saliency analyzer."""
        self.device = device
        self.tokenizer = load_tokenizer(tokenizer_path)
        self.model = load_nucleicbert_model(model_path, device)

    def tokenize_sequence(self, sequence: str, max_length: int = 512) -> Dict[str, torch.Tensor]:
        """Tokenize sequence for analysis."""
        encoded = self.tokenizer(
            sequence,
            truncation=True,
            padding='max_length',
            max_length=max_length,
            return_tensors='pt'
        )
        return {k: v.to(self.device) for k, v in encoded.items()}

    def gradient_saliency(self, sequence: str, target_class: Optional[int] = None) -> np.ndarray:
        """Compute gradient-based saliency maps."""
        encoded = self.tokenize_sequence(sequence)
        input_ids = encoded['input_ids']
        attention_mask = encoded['attention_mask']

        # Enable gradients for input embeddings
        embeddings = self.model.embeddings.word_embeddings(input_ids)
        embeddings.requires_grad_(True)

        # Forward pass through the model with custom embeddings
        # This is a simplified version - real implementation depends on model structure
        try:
            if hasattr(self.model, 'encoder'):
                # BERT-style model
                extended_attention_mask = self.model.get_extended_attention_mask(
                    attention_mask, input_ids.shape, self.device
                )
                encoder_outputs = self.model.encoder(
                    embeddings,
                    attention_mask=extended_attention_mask
                )
                sequence_output = encoder_outputs[0]
            else:
                # Simple forward pass
                sequence_output = embeddings

            # Get prediction (simplified - using mean pooling)
            pooled_output = sequence_output.mean(dim=1)

            # Compute scalar output for gradient computation
            if target_class is not None:
                target_score = pooled_output[:, target_class].sum()
            else:
                target_score = pooled_output.norm()

            # Compute gradients
            target_score.backward()

            # Get gradients and compute importance scores
            gradients = embeddings.grad
            saliency_scores = gradients.norm(dim=-1).squeeze()

            # Get sequence length
            seq_length = attention_mask.sum().item()
            saliency_scores = saliency_scores[:seq_length]

            return saliency_scores.cpu().numpy()

        except Exception as e:
            # Fallback: use simple input gradient
            input_ids.requires_grad_(True)

            outputs = self.model(input_ids, attention_mask=attention_mask)
            if hasattr(outputs, 'last_hidden_state'):
                target = outputs.last_hidden_state.mean()
            else:
                target = outputs[0].mean()  # First output

            target.backward()

            gradients = input_ids.grad.abs()
            seq_length = attention_mask.sum().item()

            return gradients[0, :seq_length].cpu().numpy()

    def integrated_gradients(self, sequence: str, baseline: Optional[torch.Tensor] = None, steps: int = 50) -> np.ndarray:
        """Compute integrated gradients saliency (simplified version)."""
        encoded = self.tokenize_sequence(sequence)
        input_ids = encoded['input_ids']
        attention_mask = encoded['attention_mask']

        if baseline is None:
            baseline = torch.zeros_like(input_ids)

        # Generate interpolated inputs
        alphas = torch.linspace(0, 1, steps).to(self.device)
        gradients = []

        for alpha in alphas:
            # Linear interpolation
            interpolated_input = baseline + alpha * (input_ids - baseline)
            interpolated_input = interpolated_input.round().long()
            interpolated_input.requires_grad_(True)

            try:
                outputs = self.model(interpolated_input, attention_mask=attention_mask)
                if hasattr(outputs, 'last_hidden_state'):
                    score = outputs.last_hidden_state.mean()
                else:
                    score = outputs[0].mean()

                score.backward()
                gradients.append(interpolated_input.grad.clone())

                if interpolated_input.grad is not None:
                    interpolated_input.grad.zero_()

            except Exception:
                # Skip this step if there's an error
                continue

        if not gradients:
            # Fallback to simple gradient
            return self.gradient_saliency(sequence)

        # Average gradients and compute integrated gradients
        avg_gradients = torch.stack(gradients).mean(dim=0)
        integrated_grads = (input_ids - baseline) * avg_gradients

        seq_length = attention_mask.sum().item()
        saliency_scores = integrated_grads[0, :seq_length].abs()

        return saliency_scores.cpu().numpy()

    def attention_analysis(self, sequence: str) -> tuple:
        """Extract and analyze attention patterns."""
        encoded = self.tokenize_sequence(sequence)
        input_ids = encoded['input_ids']
        attention_mask = encoded['attention_mask']

        with torch.no_grad():
            try:
                outputs = self.model(input_ids, attention_mask=attention_mask, output_attentions=True)
                attentions = outputs.attentions
            except:
                # Model doesn't support attention outputs
                return {}, np.array([])

        seq_length = attention_mask.sum().item()

        # Process attention from all layers
        attention_data = {}
        for i, layer_attention in enumerate(attentions):
            # Average across attention heads
            avg_attention = layer_attention[0].mean(dim=0)
            avg_attention = avg_attention[:seq_length, :seq_length]
            attention_data[f'layer_{i}'] = avg_attention.cpu().numpy()

        # Compute attention scores (sum of attention received by each token)
        if attentions:
            last_layer_attention = attentions[-1][0].mean(dim=0)
            attention_scores = last_layer_attention.sum(dim=0)[:seq_length]
            attention_scores = attention_scores.cpu().numpy()
        else:
            attention_scores = np.array([])

        return attention_data, attention_scores

    def analyze_sequence(self, sequence: str, methods: List[str] = None) -> Dict[str, Any]:
        """Perform comprehensive saliency analysis."""
        if methods is None:
            methods = ['gradient', 'attention']

        results = {
            'sequence': sequence,
            'length': len(sequence),
            'methods': {}
        }

        # Gradient saliency
        if 'gradient' in methods:
            try:
                gradient_scores = self.gradient_saliency(sequence)
                results['methods']['gradient'] = gradient_scores.tolist()
            except Exception as e:
                results['methods']['gradient'] = {'error': str(e)}

        # Integrated gradients
        if 'integrated_gradients' in methods:
            try:
                ig_scores = self.integrated_gradients(sequence)
                results['methods']['integrated_gradients'] = ig_scores.tolist()
            except Exception as e:
                results['methods']['integrated_gradients'] = {'error': str(e)}

        # Attention analysis
        if 'attention' in methods:
            try:
                attention_data, attention_scores = self.attention_analysis(sequence)
                results['methods']['attention'] = {
                    'scores': attention_scores.tolist() if len(attention_scores) > 0 else [],
                    'maps': {k: v.tolist() for k, v in attention_data.items()}
                }
            except Exception as e:
                results['methods']['attention'] = {'error': str(e)}

        return results

def visualize_saliency(sequence: str, saliency_scores: List[float], method_name: str, output_path: Optional[Path] = None):
    """Visualize saliency scores as a bar plot."""
    if not saliency_scores or len(saliency_scores) == 0:
        return

    plt.figure(figsize=(max(12, len(sequence) * 0.5), 6))

    # Create bar plot
    positions = range(len(sequence))
    bars = plt.bar(positions, saliency_scores, alpha=0.7)

    # Color bars based on importance
    max_score = max(saliency_scores) if saliency_scores else 1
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
    else:
        plt.show()

    plt.close()

def visualize_attention_heatmap(attention_map: List[List[float]], sequence: str, layer_name: str, output_path: Optional[Path] = None):
    """Visualize attention as a heatmap."""
    if not attention_map or len(attention_map) == 0:
        return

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
    else:
        plt.show()

    plt.close()

# ==============================================================================
# Core Function (main logic extracted from use case)
# ==============================================================================
def run_saliency_analysis(
    model_file: Union[str, Path],
    sequence: Optional[str] = None,
    sequence_file: Optional[Union[str, Path]] = None,
    output_file: Optional[Union[str, Path]] = None,
    config: Optional[Dict[str, Any]] = None,
    methods: Optional[List[str]] = None,
    visualize: bool = False,
    **kwargs
) -> Dict[str, Any]:
    """
    Main function for saliency analysis with NucleicBERT.

    Args:
        model_file: Path to trained model checkpoint
        sequence: RNA sequence to analyze
        sequence_file: File containing RNA sequences
        output_file: Path to save results (optional)
        config: Configuration dict (uses DEFAULT_CONFIG if not provided)
        methods: Analysis methods to use
        visualize: Whether to generate visualizations
        **kwargs: Override specific config parameters

    Returns:
        Dict containing:
            - result: Analysis results
            - output_file: Path to output file (if saved)
            - metadata: Execution metadata

    Example:
        >>> result = run_saliency_analysis("models/model.pt", sequence="GGGGAAAACCCC")
        >>> print(result['result'])
    """
    # Setup
    model_file = Path(model_file)
    config = {**DEFAULT_CONFIG, **(config or {}), **kwargs}

    if not model_file.exists():
        raise FileNotFoundError(f"Model file not found: {model_file}")

    # Setup logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    # Load tokenizer
    tokenizer_path = Path(config['tokenizer_file'])

    # Initialize analyzer
    analyzer = SaliencyAnalyzer(
        model_path=model_file,
        tokenizer_path=tokenizer_path,
        device=config['analysis_config']['device']
    )

    # Process sequences
    sequences = []
    if sequence:
        sequences.append(sequence.upper().replace('T', 'U'))
    elif sequence_file:
        sequence_file = Path(sequence_file)
        with open(sequence_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('>'):
                    sequences.append(line.upper().replace('T', 'U'))

    if not sequences:
        raise ValueError("No sequences provided")

    # Use config methods if not specified
    if methods is None:
        methods = config['analysis_config']['methods']

    # Analyze sequences
    results = []
    for i, seq in enumerate(sequences):
        logger.info(f"Analyzing sequence {i+1}: {seq[:50]}...")
        analysis = analyzer.analyze_sequence(seq, methods=methods)
        results.append(analysis)

        # Generate visualizations if requested
        if visualize:
            output_dir = Path(output_file).parent if output_file else Path('saliency_outputs')
            output_dir.mkdir(exist_ok=True)

            for method, data in analysis['methods'].items():
                if method == 'attention' and isinstance(data, dict) and 'scores' in data:
                    # Plot attention scores
                    if data['scores']:
                        output_plot = output_dir / f'attention_scores_{i+1}.png'
                        visualize_saliency(seq, data['scores'], 'Attention', output_plot)

                    # Plot attention heatmaps
                    if 'maps' in data:
                        for layer_name, attention_map in data['maps'].items():
                            output_plot = output_dir / f'attention_heatmap_{i+1}_{layer_name}.png'
                            visualize_attention_heatmap(attention_map, seq, layer_name, output_plot)
                elif isinstance(data, list):
                    # Plot saliency scores
                    output_plot = output_dir / f'{method}_saliency_{i+1}.png'
                    visualize_saliency(seq, data, method.replace('_', ' ').title(), output_plot)

    # Save results if requested
    output_path = None
    if output_file:
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)

    return {
        "result": results if len(results) > 1 else results[0],
        "output_file": str(output_path) if output_path else None,
        "metadata": {
            "model_file": str(model_file),
            "config": config,
            "methods": methods,
            "num_sequences": len(sequences)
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
    parser.add_argument('--model', '-m', required=True, help='Path to trained model checkpoint')
    parser.add_argument('--sequence', '-s', help='RNA sequence to analyze')
    parser.add_argument('--sequence_file', help='File containing RNA sequences')
    parser.add_argument('--output', '-o', help='Output file path')
    parser.add_argument('--config', '-c', help='Config file (JSON)')
    parser.add_argument('--tokenizer', help='Tokenizer file path')
    parser.add_argument('--methods', nargs='+',
                       choices=['gradient', 'integrated_gradients', 'attention'],
                       default=['gradient', 'attention'],
                       help='Analysis methods to use')
    parser.add_argument('--device', help='Device to use (cpu/cuda)')
    parser.add_argument('--visualize', action='store_true', help='Generate visualizations')

    args = parser.parse_args()

    if not args.sequence and not args.sequence_file:
        parser.error("Must provide either --sequence or --sequence_file")

    # Load config if provided
    config = None
    if args.config:
        with open(args.config) as f:
            config = json.load(f)

    # Override config with CLI args
    kwargs = {}
    if args.tokenizer:
        kwargs['tokenizer_file'] = args.tokenizer
    if args.device:
        kwargs['analysis_config'] = kwargs.get('analysis_config', {})
        kwargs['analysis_config']['device'] = args.device

    # Run analysis
    try:
        result = run_saliency_analysis(
            model_file=args.model,
            sequence=args.sequence,
            sequence_file=args.sequence_file,
            output_file=args.output,
            config=config,
            methods=args.methods,
            visualize=args.visualize,
            **kwargs
        )

        print("✅ Saliency analysis completed!")

        # Print summary
        if isinstance(result['result'], list):
            print(f"📊 Analyzed {len(result['result'])} sequences")
            for i, res in enumerate(result['result']):
                print(f"   Sequence {i+1}: {res['sequence'][:30]}... (len: {res['length']})")
        else:
            res = result['result']
            print(f"📊 Sequence: {res['sequence'][:50]}...")
            print(f"   Length: {res['length']}")

            for method, data in res['methods'].items():
                if isinstance(data, dict) and 'error' in data:
                    print(f"   {method}: Error - {data['error']}")
                elif method == 'attention' and isinstance(data, dict):
                    if 'scores' in data and data['scores']:
                        max_idx = np.argmax(data['scores'])
                        print(f"   Attention: Most important at position {max_idx+1} (score: {data['scores'][max_idx]:.4f})")
                elif isinstance(data, list) and data:
                    max_idx = np.argmax(data)
                    print(f"   {method.title()}: Most important at position {max_idx+1} (score: {data[max_idx]:.4f})")

        if result['output_file']:
            print(f"💾 Results saved to: {result['output_file']}")

        return result
    except Exception as e:
        print(f"❌ Analysis failed: {e}")
        return None

if __name__ == '__main__':
    main()