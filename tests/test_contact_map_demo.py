import os
import subprocess
import sys
from pathlib import Path


PROJECT = Path(__file__).parents[1]
UPSTREAM = Path(
    "/data1024/macromnex/runtime/nucleicbert_mcp/upstream/NucleicBERT"
)


def test_contact_map_demo_help_runs_without_private_plot_dependency():
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": f"{PROJECT / 'scripts'}:{UPSTREAM}",
            "NUCLEICBERT_REPO": str(UPSTREAM),
            "MPLCONFIGDIR": "/data1024/macromnex/cache/matplotlib",
        }
    )

    result = subprocess.run(
        [
            sys.executable,
            str(PROJECT / "examples/use_case_3_contact_map.py"),
            "--help",
        ],
        cwd=PROJECT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    assert "--sequence" in result.stdout
    assert "--model" in result.stdout


def test_contact_map_demo_rejects_invalid_threshold():
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": f"{PROJECT / 'scripts'}:{UPSTREAM}",
            "NUCLEICBERT_REPO": str(UPSTREAM),
            "MPLCONFIGDIR": "/data1024/macromnex/cache/matplotlib",
        }
    )

    result = subprocess.run(
        [
            sys.executable,
            str(PROJECT / "examples/use_case_3_contact_map.py"),
            "--model",
            "/does/not/exist.ckpt",
            "--sequence",
            "AUGC",
            "--threshold",
            "1.5",
        ],
        cwd=PROJECT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 1
    assert "threshold" in result.stderr.lower()
