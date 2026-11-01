import importlib

import numpy as np


def test_analyze_sequence_respects_output_flags():
    module = importlib.import_module("general_inference")
    inference = module.NucleicBERTInference.__new__(module.NucleicBERTInference)
    inference.get_embeddings = lambda sequence: np.ones((2, 3))
    inference.get_attention_weights = lambda sequence: np.ones((2, 2))

    disabled = inference.analyze_sequence(
        "AUGC",
        include_embeddings=False,
        include_attention=False,
        include_composition=False,
    )
    enabled = inference.analyze_sequence(
        "AUGC",
        include_embeddings=True,
        include_attention=True,
        include_composition=True,
    )

    assert set(disabled) == {"sequence", "length"}
    assert {"composition", "embeddings", "attention"} <= set(enabled)


def test_run_general_inference_forwards_output_flags(tmp_path, monkeypatch):
    module = importlib.import_module("general_inference")
    observed = {}

    class FakeInference:
        def __init__(self, **kwargs):
            pass

        def analyze_sequence(
            self,
            sequence,
            include_embeddings=True,
            include_attention=True,
            include_composition=True,
        ):
            observed.update(
                {
                    "include_embeddings": include_embeddings,
                    "include_attention": include_attention,
                    "include_composition": include_composition,
                }
            )
            return {"sequence": sequence, "length": len(sequence)}

    model = tmp_path / "model.pt"
    model.write_bytes(b"placeholder")
    monkeypatch.setattr(module, "NucleicBERTInference", FakeInference)

    result = module.run_general_inference(
        model_file=model,
        sequence="AUGC",
        include_embeddings=False,
        include_attention=False,
        include_composition=False,
    )

    assert observed == {
        "include_embeddings": False,
        "include_attention": False,
        "include_composition": False,
    }
    assert result["result"]["sequence"] == "AUGC"
