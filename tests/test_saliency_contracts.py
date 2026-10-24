from pathlib import Path

import numpy as np
import torch
from torch import nn

import saliency_analysis


class FakeEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(25, 8)
        self.position = nn.Identity()
        self.dropout = nn.Identity()


class FakeEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = FakeEmbedding()

    def encoder_forward(self, embeddings, attention_mask, need_weights=None):
        return embeddings, [], []


class FakeOfficialModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = FakeEncoder()


def _analyzer():
    tokenizer = saliency_analysis.load_tokenizer(
        Path(__file__).parents[1] / "examples/data/noncoding_seqs.json"
    )
    analyzer = saliency_analysis.SaliencyAnalyzer.__new__(
        saliency_analysis.SaliencyAnalyzer
    )
    analyzer.device = "cpu"
    analyzer.tokenizer = tokenizer
    analyzer.model = FakeOfficialModel()
    return analyzer


def test_gradient_saliency_returns_finite_per_base_scores():
    scores = _analyzer().gradient_saliency("AUGC")

    assert scores.shape == (4,)
    assert np.isfinite(scores).all()


def test_integrated_gradients_does_not_require_grad_on_integer_tokens():
    scores = _analyzer().integrated_gradients("AUGC", steps=3)

    assert scores.shape == (4,)
    assert np.isfinite(scores).all()
