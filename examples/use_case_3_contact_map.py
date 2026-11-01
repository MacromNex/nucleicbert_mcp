#!/usr/bin/env python3
"""Run a real NucleicBERT contact-map prediction from an official checkpoint."""

from __future__ import annotations

import argparse
import importlib.util
import json
import pickle
import sys
import types
from pathlib import Path

import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
VALID_BASES = set("ACGTUN")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Predict and visualize an RNA contact map."
    )
    parser.add_argument("--model", required=True, help="Contact-map checkpoint")
    parser.add_argument("--sequence", required=True, help="RNA sequence")
    parser.add_argument(
        "--config",
        help="Contact-map YAML config (defaults to upstream configs/contactmap.yml)",
    )
    parser.add_argument("--tokenizer", help="Tokenizer JSON path")
    parser.add_argument(
        "--output-dir",
        default="results/contact_map_demo",
        help="Directory for JSON, NPY, and PNG outputs",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Inference device",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Contact probability threshold",
    )
    return parser


def install_plotting_dependency_shim() -> None:
    """Avoid importing a missing plotting-only package before inference."""
    if importlib.util.find_spec("juelich_colors") is None:
        sys.modules["juelich_colors"] = types.ModuleType("juelich_colors")


def normalize_sequence(sequence: str) -> str:
    normalized = sequence.strip().upper().replace("U", "T")
    if not normalized or set(normalized) - VALID_BASES:
        raise ValueError("sequence must contain only A, C, G, T, U, or N")
    return normalized


def load_state_dict(path: Path):
    import torch

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as exc:
        raise RuntimeError(
            "checkpoint is not weights-only compatible; use a trusted "
            "state_dict-only export"
        ) from exc
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    if isinstance(checkpoint, dict):
        return checkpoint
    raise ValueError("checkpoint must contain a state dictionary")


def run(args: argparse.Namespace) -> int:
    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    import yaml

    sys.path.insert(0, str(PROJECT / "scripts"))
    from lib.model_config import load_tokenizer, resolve_upstream_repo

    repo = resolve_upstream_repo()
    tokenizer_path = Path(
        args.tokenizer or PROJECT / "examples/data/noncoding_seqs.json"
    )
    config_path = Path(args.config or repo / "configs/contactmap.yml")
    checkpoint_path = Path(args.model).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    install_plotting_dependency_shim()
    from nucleicbert.downstream.closenessmodule import ClosenessPredictor

    config = yaml.safe_load(config_path.read_text())
    run_config = dict(config["run_config"])
    run_config.update(
        {
            "pretrained_path": None,
            "max_epochs": 1,
            "batch_size": 1,
            "num_workers": 0,
            "frozen": False,
        }
    )

    tokenizer = load_tokenizer(tokenizer_path)
    model = ClosenessPredictor(
        dict(config["model_config"]), run_config, tokenizer
    )
    load_result = model.load_state_dict(load_state_dict(checkpoint_path), strict=True)

    if args.device == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device_name = args.device
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    device = torch.device(device_name)

    sequence = normalize_sequence(args.sequence)
    encoded = tokenizer(
        sequence,
        truncation=True,
        max_length=config["model_config"]["max_length"],
        return_tensors="pt",
    )
    model.eval()
    model.to(device)
    with torch.no_grad():
        logits = model(encoded["input_ids"].to(device))
        probabilities = torch.softmax(logits, dim=1)[0, 1].cpu().numpy()

    sequence_length = len(sequence)
    if probabilities.shape != (sequence_length, sequence_length):
        raise RuntimeError(
            f"unexpected contact-map shape {probabilities.shape} "
            f"for sequence length {sequence_length}"
        )
    if not np.isfinite(probabilities).all():
        raise RuntimeError("contact map contains non-finite values")

    asymmetry = float(np.abs(probabilities - probabilities.T).max())
    contact_map = (probabilities + probabilities.T) / 2.0
    np.fill_diagonal(contact_map, 0.0)
    binary = contact_map >= args.threshold
    pairs = [
        {
            "i": int(i),
            "j": int(j),
            "probability": float(contact_map[i, j]),
            "sequence": sequence[i] + sequence[j],
        }
        for i in range(sequence_length)
        for j in range(i + 4, sequence_length)
        if binary[i, j]
    ]
    pairs.sort(key=lambda item: item["probability"], reverse=True)

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    npy_path = output_dir / "contact_map.npy"
    plot_path = output_dir / "contact_map.png"
    json_path = output_dir / "contact_map.json"
    np.save(npy_path, contact_map)

    fig, ax = plt.subplots(figsize=(10, 10))
    image = ax.imshow(
        contact_map,
        cmap="magma",
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )
    ax.set_title("Predicted RNA Contact Map")
    ax.set_xlabel("Nucleotide Position")
    ax.set_ylabel("Nucleotide Position")
    fig.colorbar(image, ax=ax, label="Contact Probability")
    if sequence_length <= 80:
        ticks = np.arange(sequence_length)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(list(sequence), fontsize=6)
        ax.set_yticklabels(list(sequence), fontsize=6)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    result = {
        "model": str(checkpoint_path),
        "config": str(config_path),
        "device": str(device),
        "sequence": sequence,
        "sequence_length": sequence_length,
        "load": {
            "strict": True,
            "missing": list(load_result.missing_keys),
            "unexpected": list(load_result.unexpected_keys),
        },
        "shape": list(contact_map.shape),
        "probability_min": float(contact_map.min()),
        "probability_max": float(contact_map.max()),
        "probability_mean": float(contact_map.mean()),
        "raw_asymmetry_max": asymmetry,
        "threshold": args.threshold,
        "predicted_pair_count": len(pairs),
        "top_pairs": pairs[:50],
        "artifacts": {
            "npy": str(npy_path),
            "plot": str(plot_path),
            "json": str(json_path),
        },
    }
    json_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


def main() -> int:
    args = build_parser().parse_args()
    try:
        return run(args)
    except Exception as exc:
        print(f"contact-map prediction failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
