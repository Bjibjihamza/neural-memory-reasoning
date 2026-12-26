"""Guard of the final experiments: nothing final runs before the protocol is frozen.

The protocol is frozen when ``freeze_problems()`` is empty: hypotheses written, every line
of the freeze checklist done, and ``status: frozen`` in ``configs/experiment_grid.yaml``.
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
GRID_PATH = ROOT / "configs/experiment_grid.yaml"
PROTOCOL_PATH = ROOT / "docs/EXPERIMENT_PROTOCOL.md"


def load_grid(path=GRID_PATH):
    """The approved settings, as a dictionary."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _section(text, title):
    if f"## {title}\n" not in text:
        return None
    return text.split(f"## {title}\n", 1)[1].split("\n## ", 1)[0]


def freeze_problems(grid_path=GRID_PATH, protocol_path=PROTOCOL_PATH):
    """List what is still missing before the final experiments. Empty when frozen."""
    text = Path(protocol_path).read_text(encoding="utf-8")
    hypotheses, checklist = _section(text, "Hypotheses"), _section(text, "Freeze checklist")
    if hypotheses is None or checklist is None:
        return ["The protocol has no 'Hypotheses' or no 'Freeze checklist' section"]

    problems = []
    if "TO WRITE" in hypotheses:
        problems.append("The hypotheses are not written")
    problems += [line[len("- [ ] "):] for line in checklist.splitlines() if line.startswith("- [ ] ")]
    if load_grid(grid_path)["status"] != "frozen":
        problems.append("experiment_grid.yaml does not say 'status: frozen'")
    return problems


def require_frozen(**paths):
    """Raise RuntimeError if the protocol is not frozen."""
    problems = freeze_problems(**paths)
    if problems:
        raise RuntimeError("The protocol is not frozen:\n- " + "\n- ".join(problems))


def check_run_allowed(run, **paths):
    """Final seeds are only for frozen final runs. Development uses other seeds."""
    if run["seed"] in load_grid(**{"path": paths["grid_path"]} if "grid_path" in paths else {})["training"]["seeds"]:
        require_frozen(**paths)


def load_test_examples(task):
    """QA examples of the official test file. Refused until the protocol is frozen."""
    require_frozen()
    from .data import flatten_stories, load_stories

    return flatten_stories(load_stories(task, "test"), f"{task}-test")
