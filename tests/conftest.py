import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
UPSTREAM_DIR = Path(
    "/data1024/macromnex/runtime/nucleicbert_mcp/upstream/NucleicBERT"
)

for path in (PROJECT_ROOT, SCRIPTS_DIR):
    value = str(path)
    if value not in sys.path:
        sys.path.insert(0, value)


@pytest.fixture(autouse=True)
def _upstream_environment(monkeypatch):
    monkeypatch.setenv("NUCLEICBERT_REPO", str(UPSTREAM_DIR))
