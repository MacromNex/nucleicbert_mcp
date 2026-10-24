import csv
import importlib
import json
import sys
from pathlib import Path

import pytest

from lib.model_config import NUCLEICBERT_MODEL_CONFIG


PROJECT = Path(__file__).parents[1]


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
