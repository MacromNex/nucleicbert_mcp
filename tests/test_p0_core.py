import importlib
import sys
import time
import types
from pathlib import Path

import pytest

from src.jobs.manager import JobManager


@pytest.mark.parametrize(
    "module_name",
    [
        "general_inference",
        "saliency_analysis",
        "predict_secondary_structure",
        "pretrain_model",
    ],
)
def test_tokenizer_sets_required_special_tokens(module_name):
    module = importlib.import_module(module_name)
    tokenizer = module.load_tokenizer(
        Path(__file__).parents[1] / "examples/data/noncoding_seqs.json"
    )

    assert tokenizer.pad_token == "[PAD]"
    assert tokenizer.unk_token == "[UNK]"
    assert tokenizer.mask_token == "[MASK]"
    assert tokenizer.cls_token == "[CLS]"
    assert tokenizer.sep_token == "[SEP]"

    encoded = tokenizer(
        "AUGC",
        truncation=True,
        padding="max_length",
        max_length=8,
        return_tensors="pt",
    )
    assert encoded["input_ids"].shape == (1, 8)


def test_loader_constructs_official_bert_and_checks_all_weights(monkeypatch, tmp_path):
    general_inference = importlib.import_module("general_inference")
    observed = {}

    class FakeBert:
        def __init__(self, *args, **kwargs):
            observed["args"] = args
            observed["kwargs"] = kwargs

        def load_state_dict(self, state_dict, strict):
            observed["state_dict"] = state_dict
            observed["strict"] = strict
            return types.SimpleNamespace(missing_keys=[], unexpected_keys=[])

        def to(self, device):
            observed["device"] = device
            return self

        def eval(self):
            observed["eval"] = True
            return self

    bert_module = types.ModuleType("nucleicbert.models.bert")
    bert_module.BERT = FakeBert
    bert_module.NB_CONFIG = {
        "vocab_size": 25,
        "hidden_size": 1024,
        "num_attention_heads": 32,
        "num_hidden_layers": 32,
        "dropout": 0.1,
        "max_length": 1024,
        "position_embedding": "learned",
    }

    monkeypatch.setitem(sys.modules, "nucleicbert", types.ModuleType("nucleicbert"))
    monkeypatch.setitem(
        sys.modules, "nucleicbert.models", types.ModuleType("nucleicbert.models")
    )
    monkeypatch.setitem(sys.modules, "nucleicbert.models.bert", bert_module)
    monkeypatch.setattr(
        general_inference.torch,
        "load",
        lambda *args, **kwargs: {"state_dict": {"weight": 1}},
    )

    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"test")
    model = general_inference.load_nucleicbert_model(model_path, device="cpu")

    assert observed["args"] == ()
    assert observed["kwargs"] == bert_module.NB_CONFIG
    assert observed["state_dict"] == {"weight": 1}
    assert observed["strict"] is True
    assert observed["device"] == "cpu"
    assert observed["eval"] is True
    assert model is not None


def test_predict_structure_single_supplies_input_file(monkeypatch):
    import src.server as server

    observed = {}

    def fake_run(*, input_file, output_file=None, model_file=None, predict_sequence=None):
        observed.update(
            {
                "input_file": input_file,
                "output_file": output_file,
                "model_file": model_file,
                "predict_sequence": predict_sequence,
            }
        )
        return {"result": {"sequence": predict_sequence, "predicted_structure": "...."}}

    fake_module = types.ModuleType("predict_secondary_structure")
    fake_module.run_predict_secondary_structure = fake_run
    monkeypatch.setitem(sys.modules, "predict_secondary_structure", fake_module)

    result = server.predict_structure_single.fn(
        model_file="/data1024/model.pt", sequence="AUGC"
    )

    assert result["status"] == "success"
    assert observed["input_file"] is not None


def _wait_for_terminal_status(manager, job_id, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = manager.get_job_status(job_id)
        if status.get("status") in {"completed", "failed", "cancelled"}:
            return status
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not reach a terminal status")


def test_successful_exit_without_result_artifact_is_failed(tmp_path, monkeypatch):
    script = tmp_path / "no_output.py"
    script.write_text("print('apparently successful')\n")
    monkeypatch.setenv(
        "PATH", str(Path(sys.executable).parent) + ":" + str(Path("/usr/bin"))
    )

    manager = JobManager(tmp_path / "jobs")
    submitted = manager.submit_job(str(script), {}, job_name="no-output")
    status = _wait_for_terminal_status(manager, submitted["job_id"])

    assert status["status"] == "failed"
    assert "output" in status["error"].lower()
