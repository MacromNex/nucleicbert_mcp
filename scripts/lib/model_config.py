"""Shared NucleicBERT model and tokenizer contracts."""

import os
from pathlib import Path

from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast


NUCLEICBERT_MODEL_CONFIG = {
    "vocab_size": 25,
    "hidden_size": 1024,
    "num_attention_heads": 32,
    "num_hidden_layers": 32,
    "dropout": 0.1,
    "max_length": 1024,
    "position_embedding": "learned",
}

SPECIAL_TOKENS = {
    "pad_token": "[PAD]",
    "unk_token": "[UNK]",
    "mask_token": "[MASK]",
    "cls_token": "[CLS]",
    "sep_token": "[SEP]",
}


def load_tokenizer(tokenizer_path: Path) -> PreTrainedTokenizerFast:
    """Load the project tokenizer with all required special tokens bound."""
    tokenizer_path = Path(tokenizer_path)
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Tokenizer file not found: {tokenizer_path}")

    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_path))
    for attribute, token in SPECIAL_TOKENS.items():
        setattr(tokenizer, attribute, token)
    tokenizer._tokenizer.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[
            ("[CLS]", tokenizer.cls_token_id),
            ("[SEP]", tokenizer.sep_token_id),
        ],
    )
    return tokenizer


def resolve_upstream_repo() -> Path:
    """Resolve the read-only NucleicBERT source checkout."""
    configured = os.environ.get("NUCLEICBERT_REPO")
    repo_path = (
        Path(configured)
        if configured
        else Path(__file__).resolve().parents[2] / "repo" / "NucleicBERT"
    )
    if not repo_path.is_dir():
        raise FileNotFoundError(
            "NucleicBERT upstream source not found. "
            "Set NUCLEICBERT_REPO or run quick_setup.sh."
        )
    return repo_path.resolve()
