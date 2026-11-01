import re
from pathlib import Path


PROJECT = Path(__file__).parents[1]
README = PROJECT / "README.md"


def bash_blocks() -> list[str]:
    return re.findall(r"```bash\n(.*?)```", README.read_text(), re.DOTALL)


def test_readme_has_no_stale_environment_instructions():
    text = README.read_text()

    assert "mamba " not in text
    assert "/home/xux/" not in text


def test_readme_secstr_commands_use_current_cli():
    matching = [
        block
        for block in bash_blocks()
        if "predict_secondary_structure.py" in block
    ]

    assert matching
    for block in matching:
        if "--dry_run" in block or "--help" in block:
            continue
        if "--epochs" in block:
            assert "--predict" not in block
            continue
        assert "--predict" in block
        assert "--input" in block
        assert "--sequence " not in block


def test_readme_script_paths_exist():
    referenced = set(re.findall(r"scripts/([A-Za-z0-9_]+\.py)", README.read_text()))

    assert referenced
    for filename in referenced:
        assert (PROJECT / "scripts" / filename).is_file(), filename
