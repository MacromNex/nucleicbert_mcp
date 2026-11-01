import csv
import importlib
import json
import pickle
import re
import sys
from pathlib import Path

import pytest
import numpy as np
import pandas as pd
import torch

from lib.model_config import NUCLEICBERT_MODEL_CONFIG
from predict_secondary_structure import (
    SecondaryStructureDataset,
    load_tokenizer,
    predict_single_structure,
)
from pretrain_model import SimpleRNADataset


PROJECT = Path(__file__).parents[1]
OFFICIAL_SECSTR_SHA256 = (
    "90b9af474693db3879830a455f4c25662d672dc0f4e9cdc61b90055e9b6d5e07"
)


@pytest.mark.parametrize("value", ["AUGC123", "AUGC-T", "AUGC X"])
def test_validation_does_not_drop_invalid_characters(value):
    import src.server as server

    result = server.validate_rna_sequence.fn(value)

    assert result["status"] == "success"
    assert result["valid"] is False


def test_validation_normalizes_case_and_dna_t_without_data_loss():
    import src.server as server

    result = server.validate_rna_sequence.fn("augct")

    assert result["valid"] is True
    assert result["sequence"] == "AUGCU"


def test_sample_file_parses_exactly_ten_sequences():
    io_module = importlib.import_module("lib.io")
    sequences = io_module.load_sequences(
        PROJECT / "examples/data/sample_sequences.txt"
    )

    assert len(sequences) == 10
    assert all(not sequence.startswith("#") for sequence in sequences)


def test_multiline_fasta_is_concatenated(tmp_path):
    io_module = importlib.import_module("lib.io")
    path = tmp_path / "multiline.fasta"
    path.write_text(">first\nAUGC\nAUGC\n>second\nGGG\n")

    assert io_module.load_sequences(path) == ["AUGCAUGC", "GGG"]


@pytest.mark.parametrize(
    "config_name",
    [
        "default_config.json",
        "inference_config.json",
        "pretrain_config.json",
        "saliency_config.json",
        "secondary_structure_config.json",
    ],
)
def test_json_model_configs_match_official_architecture(config_name):
    config = json.loads((PROJECT / "configs" / config_name).read_text())
    for key, value in NUCLEICBERT_MODEL_CONFIG.items():
        assert config["model_config"][key] == value


def test_script_default_configs_match_official_architecture():
    for module_name in (
        "general_inference",
        "saliency_analysis",
        "predict_secondary_structure",
        "pretrain_model",
    ):
        module = importlib.import_module(module_name)
        for key, value in NUCLEICBERT_MODEL_CONFIG.items():
            assert module.DEFAULT_CONFIG["model_config"][key] == value


def test_pretrain_cli_override_preserves_nested_defaults(capsys, monkeypatch):
    module = importlib.import_module("pretrain_model")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pretrain_model.py",
            "--input",
            str(PROJECT / "examples/data/train_data"),
            "--config",
            str(PROJECT / "configs/pretrain_config.json"),
            "--epochs",
            "1",
            "--batch_size",
            "1",
            "--dry_run",
        ],
    )

    module.main()
    output = capsys.readouterr().out
    merged = json.loads(output.split("\n", 1)[1])

    assert merged["run_config"]["batch_size"] == 1
    assert merged["run_config"]["max_epochs"] == 1
    assert merged["run_config"]["mask_lm_prob"] == 0.15
    assert merged["run_config"]["data_split_ratio"] == 0.8
    assert merged["run_config"]["num_workers"] == 2


def test_structure_cli_override_preserves_nested_defaults(capsys, monkeypatch):
    module = importlib.import_module("predict_secondary_structure")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "predict_secondary_structure.py",
            "--input",
            str(PROJECT / "examples/data/secstr_data.csv"),
            "--config",
            str(PROJECT / "configs/secondary_structure_config.json"),
            "--epochs",
            "1",
            "--batch_size",
            "1",
            "--dry_run",
        ],
    )

    module.main()
    output = capsys.readouterr().out
    merged = json.loads(output.split("\n", 1)[1])

    assert merged["run_config"]["batch_size"] == 1
    assert merged["run_config"]["max_epochs"] == 1
    assert merged["run_config"]["data_split_ratio"] == 0.8
    assert merged["run_config"]["num_workers"] == 2


def test_structure_cli_requires_model_for_prediction(monkeypatch):
    module = importlib.import_module("predict_secondary_structure")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "predict_secondary_structure.py",
            "--input",
            "AUGC",
            "--predict",
            "AUGC",
        ],
    )
    monkeypatch.setattr(
        module,
        "run_predict_secondary_structure",
        lambda **kwargs: pytest.fail("training must not start without --model"),
    )

    with pytest.raises(SystemExit) as exc_info:
        module.main()

    assert exc_info.value.code == 2


def test_secondary_structure_fixtures_are_length_consistent():
    with open(PROJECT / "examples/data/secstr_data.csv") as handle:
        rows = list(csv.DictReader(handle))

    assert rows
    for row in rows:
        assert len(row["sequence"]) == len(row["structure"])
        assert set(row["structure"]) <= {".", "(", ")"}
        assert row["structure"].count("(") == row["structure"].count(")")


def test_secondary_structure_text_fixture_is_length_consistent():
    lines = [
        line.strip()
        for line in (PROJECT / "examples/data/secondary_structure_sample.txt")
        .read_text()
        .splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    records = []
    current = []
    for line in lines:
        if line.startswith(">"):
            if current:
                records.append(current)
            current = []
        else:
            current.append(line)
    if current:
        records.append(current)

    assert records
    for sequence, structure in records:
        assert len(sequence) == len(structure)
        assert structure.count("(") == structure.count(")")


def test_official_pair_matrix_is_converted_to_dot_bracket():
    class MatrixModel:
        def predict(self, input_ids, attention_mask):
            matrix = np.zeros((4, 4), dtype=bool)
            matrix[0, 3] = matrix[3, 0] = True
            return [matrix]

    structure = predict_single_structure(
        MatrixModel(),
        "AUGC",
        load_tokenizer(PROJECT / "examples/data/noncoding_seqs.json"),
    )

    assert structure == "(..)"


def test_single_structure_prediction_does_not_pad_to_training_length():
    observed = {}

    class MatrixModel:
        def predict(self, input_ids, attention_mask):
            observed["shape"] = tuple(input_ids.shape)
            return [np.zeros((4, 4), dtype=bool)]

    predict_single_structure(
        MatrixModel(),
        "AUGC",
        load_tokenizer(PROJECT / "examples/data/noncoding_seqs.json"),
    )

    assert observed["shape"] == (1, 6)


def test_official_secstr_checkpoint_uses_hash_pinned_trusted_fallback(
    tmp_path, monkeypatch
):
    module = importlib.import_module("predict_secondary_structure")
    checkpoint = tmp_path / "secstr.ckpt"
    checkpoint.write_bytes(b"checkpoint")
    calls = []

    def fake_torch_load(path, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise pickle.UnpicklingError("unsupported tokenizer global")
        return {"state_dict": {"weight": 1}, "hyper_parameters": {}}

    monkeypatch.setattr(module.torch, "load", fake_torch_load)
    monkeypatch.setattr(
        module, "file_sha256", lambda path: OFFICIAL_SECSTR_SHA256
    )

    state_dict = module.load_secstr_state_dict(checkpoint)

    assert state_dict == {"weight": 1}
    assert calls[0]["weights_only"] is True
    assert calls[1]["weights_only"] is False
    assert calls[1]["mmap"] is True


def test_official_secstr_checkpoint_rejects_unpinned_trusted_fallback(
    tmp_path, monkeypatch
):
    module = importlib.import_module("predict_secondary_structure")
    checkpoint = tmp_path / "untrusted.ckpt"
    checkpoint.write_bytes(b"checkpoint")
    calls = []

    def fake_torch_load(path, **kwargs):
        calls.append(kwargs)
        raise pickle.UnpicklingError("unsupported tokenizer global")

    monkeypatch.setattr(module.torch, "load", fake_torch_load)
    monkeypatch.setattr(module, "file_sha256", lambda path: "0" * 64)

    with pytest.raises(RuntimeError, match="SHA-256"):
        module.load_secstr_state_dict(checkpoint)

    assert calls == [{"map_location": "cpu", "weights_only": True}]


def test_official_secstr_predictor_uses_inner_model_and_real_sequence():
    class OfficialStylePredictor:
        threshold = 0.5
        bert = object()

        def model(self, input_ids):
            logits = np.full((1, 5, 5), -20.0, dtype=np.float32)
            logits[0, 0, 4] = 20.0
            logits[0, 4, 0] = 20.0
            return torch.from_numpy(logits)

        def eval(self):
            return self

        def predict(self, input_ids, attention_mask):
            raise AssertionError("broken upstream predict path must not run")

    structure = predict_single_structure(
        OfficialStylePredictor(),
        "AUGGU",
        load_tokenizer(PROJECT / "examples/data/noncoding_seqs.json"),
    )

    assert structure == "(...)"


def test_official_secstr_prediction_disables_dropout():
    class OfficialStylePredictor:
        threshold = 0.5
        bert = object()

        def __init__(self):
            self.eval_called = False

        def eval(self):
            self.eval_called = True
            return self

        def model(self, input_ids):
            return torch.full((1, 5, 5), -20.0)

    model = OfficialStylePredictor()
    predict_single_structure(
        model,
        "AUGGU",
        load_tokenizer(PROJECT / "examples/data/noncoding_seqs.json"),
    )

    assert model.eval_called is True


def test_readme_secondary_structure_example_lengths_match():
    readme = (PROJECT / "README.md").read_text()
    blocks = re.findall(r"```bash\n(.*?)```", readme, re.DOTALL)
    prediction_blocks = [
        block
        for block in blocks
        if "predict_secondary_structure.py" in block
        and "--predict" in block
    ]
    pairs = []
    for block in prediction_blocks:
        sequences = re.findall(
            r"--(?:input|predict)\s+([ACGTU]+)", block
        )
        if len(sequences) == 2:
            pairs.append(sequences)

    assert pairs
    assert all(
        input_sequence == predicted_sequence
        for input_sequence, predicted_sequence in pairs
    )


def test_pretraining_dataset_matches_upstream_tuple_contract():
    tokenizer = load_tokenizer(PROJECT / "examples/data/noncoding_seqs.json")
    dataset = SimpleRNADataset(
        ["AUGC"], tokenizer, max_length=8, mask_prob=0.0
    )

    input_ids, labels = dataset[0]

    assert input_ids.shape == (8,)
    assert labels.shape == (8,)
    assert input_ids[0].item() == tokenizer.cls_token_id
    assert input_ids[5].item() == tokenizer.sep_token_id


def test_structure_dataset_matches_upstream_tuple_contract():
    tokenizer = load_tokenizer(PROJECT / "examples/data/noncoding_seqs.json")
    dataframe = pd.DataFrame(
        [{"sequence": "AUGC", "structure": "(..)"}]
    )
    dataset = SecondaryStructureDataset(
        dataframe, tokenizer, max_length=8
    )

    input_ids, target, attention_mask, sequence, structure = dataset[0]

    assert input_ids.shape == (8,)
    assert target.shape == (6, 6)
    assert target[0, 3].item() == 1.0
    assert target[3, 0].item() == 1.0
    assert attention_mask.shape == (8,)
    assert sequence == "AUGC"
    assert structure == "(..)"


@pytest.mark.parametrize("structure", [")(", "(()", "(.))"])
def test_structure_loader_rejects_unbalanced_notation(tmp_path, structure):
    module = importlib.import_module("predict_secondary_structure")
    path = tmp_path / "invalid.csv"
    path.write_text(f"sequence,structure\nAUGC,{structure}\n")

    with pytest.raises(ValueError):
        module.load_secstr_data(path)
