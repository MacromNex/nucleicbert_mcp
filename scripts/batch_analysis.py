#!/usr/bin/env python3
"""Run general or saliency analysis for multiple sequence files."""

import argparse
import json
import sys
from pathlib import Path

from general_inference import run_general_inference
from saliency_analysis import run_saliency_analysis


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", "-m", required=True)
    parser.add_argument("--sequence_files", nargs="+", required=True)
    parser.add_argument(
        "--analysis_type", choices=["general", "saliency"], default="general"
    )
    parser.add_argument("--include_saliency", action="store_true")
    parser.add_argument("--output", "-o", required=True)
    parser.add_argument("--tokenizer")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    tokenizer = args.tokenizer or str(
        Path(__file__).resolve().parents[1]
        / "examples/data/noncoding_seqs.json"
    )
    general_kwargs = {
        "tokenizer_file": tokenizer,
        "inference_config": {"device": args.device},
    }
    saliency_kwargs = {
        "tokenizer_file": tokenizer,
        "analysis_config": {"device": args.device},
    }
    results = []
    try:
        for input_file in args.sequence_files:
            entry = {"input_file": input_file, "analysis_type": args.analysis_type}
            if args.analysis_type == "saliency":
                entry["result"] = run_saliency_analysis(
                    model_file=args.model,
                    sequence_file=input_file,
                    methods=["gradient", "attention"],
                    **saliency_kwargs,
                )
            else:
                entry["result"] = run_general_inference(
                    model_file=args.model,
                    sequence_file=input_file,
                    **general_kwargs,
                )
                if args.include_saliency:
                    entry["saliency"] = run_saliency_analysis(
                        model_file=args.model,
                        sequence_file=input_file,
                        methods=["gradient", "attention"],
                        **saliency_kwargs,
                    )
            results.append(entry)
    except Exception as exc:
        print(f"Batch analysis failed: {exc}", file=sys.stderr)
        return 1

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({"results": results}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
