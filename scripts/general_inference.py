#!/usr/bin/env python3
"""
Script: general_inference.py
Description: Perform general inference with trained NucleicBERT models

Original Use Case: examples/use_case_4_general_inference.py
Dependencies Removed: Inlined inference logic, minimal model loading

Usage:
    python scripts/general_inference.py --model models/nucleicbert.pt --sequence GGGGAAAACCCC

Example:
    python scripts/general_inference.py --model models/nucleicbert.pt --sequence GGGGAAAACCCC --output results/inference.json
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
        "max_length": 1024
    },
    "inference_config": {
        "max_length": 1024,
        "device": "cpu",
        "top_k": 5,
        "layer": -1  # -1 for last layer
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

def get_nucleotide_composition(sequence: str) -> Dict[str, Dict[str, float]]:
    """Calculate nucleotide composition."""
    composition = {}
    for nucleotide in ['A', 'U', 'G', 'C']:
        count = sequence.count(nucleotide)
        composition[nucleotide] = {
            'count': count,
            'frequency': count / len(sequence) if len(sequence) > 0 else 0
        }
    return composition

def create_minimal_bert():
    """Create minimal BERT model for inference."""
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
    """Load NucleicBERT model."""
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

class NucleicBERTInference:
    """Inference engine for NucleicBERT."""

    def __init__(self, model_path: Path, tokenizer_path: Path, device: str = 'cpu'):
        """Initialize inference engine."""
        self.device = device
        self.tokenizer = load_tokenizer(tokenizer_path)
        self.model = load_nucleicbert_model(model_path, device)

    def tokenize_sequence(self, sequence: str, max_length: int = 1024) -> Dict[str, torch.Tensor]:
        """Tokenize RNA sequence."""
        encoded = self.tokenizer(
            sequence,
            truncation=True,
            padding='max_length',
            max_length=max_length,
            return_tensors='pt'
        )
        return {k: v.to(self.device) for k, v in encoded.items()}

    def get_embeddings(self, sequence: str, layer: int = -1) -> np.ndarray:
        """Extract embeddings from a specific layer."""
        encoded = self.tokenize_sequence(sequence)

        with torch.no_grad():
            # Check if model supports output_hidden_states
            try:
                outputs = self.model(**encoded, output_hidden_states=True)
                hidden_states = outputs.hidden_states
                embeddings = hidden_states[layer][0]  # Remove batch dimension
            except:
                # Fallback: use last hidden state
                outputs = self.model(**encoded)
                embeddings = outputs.last_hidden_state[0]

            # Only return embeddings for actual sequence tokens
            seq_length = encoded['attention_mask'].sum().item()
            embeddings = embeddings[:seq_length]

        return embeddings.cpu().numpy()

    def get_attention_weights(self, sequence: str) -> Optional[np.ndarray]:
        """Extract attention weights from the model."""
        encoded = self.tokenize_sequence(sequence)

        with torch.no_grad():
            try:
                outputs = self.model(**encoded, output_attentions=True)
                attentions = outputs.attentions

                # Average across attention heads for last layer
                last_layer_attention = attentions[-1][0]  # Remove batch dimension
                attention_weights = last_layer_attention.mean(dim=0)  # Average heads

                # Only return attention for actual sequence tokens
                seq_length = encoded['attention_mask'].sum().item()
                attention_weights = attention_weights[:seq_length, :seq_length]

                return attention_weights.cpu().numpy()
            except:
                # Model doesn't support attention outputs
                return None

    def predict_masked_tokens(self, sequence_with_mask: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Predict tokens for masked positions."""
        encoded = self.tokenize_sequence(sequence_with_mask)

        with torch.no_grad():
            try:
                outputs = self.model(**encoded)

                # Check if this is a language modeling head
                if hasattr(outputs, 'prediction_logits'):
                    predictions = outputs.prediction_logits
                elif hasattr(outputs, 'logits'):
                    predictions = outputs.logits
                else:
                    # No prediction head available
                    return []

                # Find masked positions
                mask_token_id = self.tokenizer.mask_token_id
                input_ids = encoded['input_ids']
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
                return []

    def analyze_sequence(self, sequence: str) -> Dict[str, Any]:
        """Perform comprehensive sequence analysis."""
        results = {
            'sequence': sequence,
            'length': len(sequence),
            'composition': get_nucleotide_composition(sequence),
        }

        # Get embeddings
        try:
            embeddings = self.get_embeddings(sequence)
            if embeddings is not None:
                results['embeddings'] = {
                    'shape': embeddings.shape,
                    'mean': float(np.mean(embeddings)),
                    'std': float(np.std(embeddings)),
                    'norm': float(np.linalg.norm(embeddings))
                }
        except Exception as e:
            results['embeddings'] = {'error': str(e)}

        # Get attention weights
        try:
            attention = self.get_attention_weights(sequence)
            if attention is not None:
                results['attention'] = {
                    'shape': attention.shape,
                    'max_attention': float(np.max(attention)),
                    'mean_attention': float(np.mean(attention))
                }
        except Exception as e:
            results['attention'] = {'error': str(e)}

        return results

def visualize_attention(attention_weights: np.ndarray, sequence: str, output_path: Optional[Path] = None):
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
    else:
        plt.show()

    plt.close()

# ==============================================================================
# Core Function (main logic extracted from use case)
# ==============================================================================
def run_general_inference(
    model_file: Union[str, Path],
    sequence: Optional[str] = None,
    sequence_file: Optional[Union[str, Path]] = None,
    output_file: Optional[Union[str, Path]] = None,
    config: Optional[Dict[str, Any]] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Main function for general NucleicBERT inference.

    Args:
        model_file: Path to trained model checkpoint
        sequence: RNA sequence to analyze
        sequence_file: File containing RNA sequences
        output_file: Path to save results (optional)
        config: Configuration dict (uses DEFAULT_CONFIG if not provided)
        **kwargs: Override specific config parameters

    Returns:
        Dict containing:
            - result: Analysis results
            - output_file: Path to output file (if saved)
            - metadata: Execution metadata

    Example:
        >>> result = run_general_inference("models/model.pt", sequence="GGGGAAAACCCC")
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

    # Initialize inference engine
    inference = NucleicBERTInference(
        model_path=model_file,
        tokenizer_path=tokenizer_path,
        device=config['inference_config']['device']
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

    # Analyze sequences
    results = []
    for i, seq in enumerate(sequences):
        logger.info(f"Analyzing sequence {i+1}: {seq[:50]}...")
        analysis = inference.analyze_sequence(seq)
        results.append(analysis)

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
    parser.add_argument('--device', help='Device to use (cpu/cuda)')
    parser.add_argument('--embeddings', action='store_true', help='Extract embeddings')
    parser.add_argument('--attention', action='store_true', help='Extract attention')
    parser.add_argument('--analyze', action='store_true', help='Full analysis (default)')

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
        kwargs['inference_config'] = kwargs.get('inference_config', {})
        kwargs['inference_config']['device'] = args.device

    # Run inference
    try:
        result = run_general_inference(
            model_file=args.model,
            sequence=args.sequence,
            sequence_file=args.sequence_file,
            output_file=args.output,
            config=config,
            **kwargs
        )

        print("✅ Inference completed!")

        # Print summary
        if isinstance(result['result'], list):
            print(f"📊 Analyzed {len(result['result'])} sequences")
            for i, res in enumerate(result['result']):
                print(f"   Sequence {i+1}: {res['sequence'][:30]}... (len: {res['length']})")
        else:
            res = result['result']
            print(f"📊 Sequence: {res['sequence'][:50]}...")
            print(f"   Length: {res['length']}")
            comp_str = ', '.join([f'{k}:{v["frequency"]:.2f}' for k, v in res['composition'].items()])
            print(f"   Composition: {comp_str}")

            if 'embeddings' in res and 'shape' in res['embeddings']:
                emb = res['embeddings']
                print(f"   Embeddings: {emb['shape']}, mean={emb['mean']:.3f}")

        if result['output_file']:
            print(f"💾 Results saved to: {result['output_file']}")

        return result
    except Exception as e:
        print(f"❌ Inference failed: {e}")
        return None

if __name__ == '__main__':
    main()