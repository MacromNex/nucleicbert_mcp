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

from lib.model_config import (
    NUCLEICBERT_MODEL_CONFIG,
    load_tokenizer,
    resolve_upstream_repo,
)
from lib.io import load_sequences
from lib.utils import merge_configs

# ==============================================================================
# Configuration (extracted from use case)
# ==============================================================================
DEFAULT_CONFIG = {
    "model_config": dict(NUCLEICBERT_MODEL_CONFIG),
    "inference_config": {
        "max_length": 1024,
        "device": "cpu",
        "top_k": 5,
        "layer": -1  # -1 for last layer
    },
    "tokenizer_file": "examples/data/noncoding_seqs.json"
}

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

def load_nucleicbert_model(model_path: Path, device: str = 'cpu'):
    """Load NucleicBERT model."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    import sys

    repo_path = resolve_upstream_repo()
    sys.path.insert(0, str(repo_path))
    try:
        from nucleicbert.models.bert import BERT, NB_CONFIG
    except ImportError as exc:
        raise RuntimeError(
            f"Unable to import the NucleicBERT implementation from {repo_path}"
        ) from exc

    model = BERT(**NB_CONFIG)
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    model.load_state_dict(state_dict, strict=True)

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
            max_length=max_length,
            return_tensors='pt'
        )
        return {k: v.to(self.device) for k, v in encoded.items()}

    def get_embeddings(self, sequence: str, layer: int = -1) -> np.ndarray:
        """Extract embeddings from a specific layer."""
        encoded = self.tokenize_sequence(sequence)

        with torch.no_grad():
            if hasattr(self.model, "encoder"):
                _, _, hidden_states = self.model.encoder(
                    encoded["input_ids"], need_weights=False
                )
                embeddings = hidden_states[layer].squeeze(1)[0]
            else:
                outputs = self.model(**encoded, output_hidden_states=True)
                hidden_states = outputs.hidden_states
                embeddings = hidden_states[layer][0]  # Remove batch dimension

            # Only return embeddings for actual sequence tokens
            seq_length = encoded['attention_mask'].sum().item()
            embeddings = embeddings[:seq_length]

        return embeddings.cpu().numpy()

    def get_attention_weights(self, sequence: str) -> Optional[np.ndarray]:
        """Extract attention weights from the model."""
        encoded = self.tokenize_sequence(sequence)

        with torch.no_grad():
            if hasattr(self.model, "encoder"):
                _, attention_weights, _ = self.model.encoder(
                    encoded["input_ids"], need_weights=True
                )
                if not attention_weights:
                    return None
                last_layer_attention = attention_weights[-1].squeeze(1)[0]
                attention_weights = last_layer_attention.mean(dim=0)
            else:
                outputs = self.model(**encoded, output_attentions=True)
                attentions = outputs.attentions

                # Average across attention heads for last layer
                last_layer_attention = attentions[-1][0]  # Remove batch dimension
                attention_weights = last_layer_attention.mean(dim=0)  # Average heads

            # Only return attention for actual sequence tokens
            seq_length = encoded['attention_mask'].sum().item()
            attention_weights = attention_weights[:seq_length, :seq_length]

            return attention_weights.cpu().numpy()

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

    def analyze_sequence(
        self,
        sequence: str,
        include_embeddings: bool = True,
        include_attention: bool = True,
        include_composition: bool = True,
    ) -> Dict[str, Any]:
        """Perform requested sequence analyses."""
        results = {
            'sequence': sequence,
            'length': len(sequence),
        }

        if include_composition:
            results['composition'] = get_nucleotide_composition(sequence)

        if include_embeddings:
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

        if include_attention:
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
    include_embeddings: bool = True,
    include_attention: bool = True,
    include_composition: bool = True,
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
    config = merge_configs(DEFAULT_CONFIG, config or {})
    config = merge_configs(config, kwargs)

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
        sequences = load_sequences(sequence_file)

    if not sequences:
        raise ValueError("No sequences provided")

    # Analyze sequences
    results = []
    for i, seq in enumerate(sequences):
        logger.info(f"Analyzing sequence {i+1}: {seq[:50]}...")
        analysis = inference.analyze_sequence(
            seq,
            include_embeddings=include_embeddings,
            include_attention=include_attention,
            include_composition=include_composition,
        )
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
            "num_sequences": len(sequences),
            "include_embeddings": include_embeddings,
            "include_attention": include_attention,
            "include_composition": include_composition,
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

        return 0
    except Exception as e:
        print(f"❌ Inference failed: {e}")
        return 1

if __name__ == '__main__':
    raise SystemExit(main())
