import subprocess
from pathlib import Path


PROJECT = Path(__file__).parents[1]


def test_quick_setup_dry_run_is_non_mutating_and_actionable():
    result = subprocess.run(
        ["bash", "quick_setup.sh", "--dry-run"],
        cwd=PROJECT,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    output = result.stdout + result.stderr
    assert "KIT-MBS/NucleicBERT" in output
    assert "v1.0.0" in output
    assert "requirements.txt" in output
    assert "repo/NucleicBERT" in output


def test_runtime_requirements_are_pinned_and_complete():
    requirements = PROJECT / "requirements.txt"
    assert requirements.is_file()
    lines = [
        line.strip()
        for line in requirements.read_text().splitlines()
        if line.strip() and not line.startswith(("#", "--"))
    ]

    assert lines
    assert all("==" in line for line in lines)
    joined = "\n".join(lines).lower()
    for package in (
        "fastmcp",
        "mcp",
        "torch",
        "transformers",
        "pytorch-lightning",
        "numpy",
        "pandas",
        "scikit-learn",
        "matplotlib",
        "seaborn",
    ):
        assert package in joined


def test_quick_setup_does_not_use_ignore_installed_or_unversioned_mamba_flags():
    script = (PROJECT / "quick_setup.sh").read_text()

    assert "--ignore-installed" not in script
    assert "git clone" in script
    assert "7beb6b38902ee963a2c514f39b69497fe9201ef9" in script
    assert ".bootstrap" in script
