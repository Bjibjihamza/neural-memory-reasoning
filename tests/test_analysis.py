import importlib.util
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")

PATH = Path(__file__).resolve().parents[1] / "experiments/lab09/analyze.py"
spec = importlib.util.spec_from_file_location("analyze", PATH)
analyze = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyze)


def test_p_value_and_limit_of_student_t():
    assert analyze.t_two_sided_p(analyze.T_LIMIT) == pytest.approx(0.05, abs=1e-6)
    assert analyze.t_two_sided_p(0) == 1
    assert analyze.t_two_sided_p(-4.604095) == pytest.approx(0.01, abs=1e-5)


def test_holm():
    corrected = analyze.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert corrected == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def fake(drop):
    """3-hop solves everything; on QA2, ``drop[seed]`` is lost with 20 distractors by content only."""
    rows, arrays = [], {}
    generator = np.random.default_rng(1)
    for task in ("QA1", "QA2", "QA3"):
        for model in ("1-hop", "2-hop", "3-hop"):
            for training in ("standard", "random_age"):
                for seed in range(5):
                    for condition in ("distractors", "age_shift"):
                        for level in (0, 20):
                            lost = drop[seed] if (task, model, condition, level) == ("QA2", "3-hop", "distractors", 20) else 0
                            values = np.ones(500, dtype=bool)
                            values[generator.choice(500, round(500 * lost), replace=False)] = False
                            arrays[(task, model, training, condition, level), seed] = values
                            rows.append({"task": task, "model": model, "training": training, "seed": seed,
                                         "condition": condition, "level": level, "accuracy": values.mean(),
                                         "status": "completed", "converged": True})
    stories = {task: np.repeat(np.arange(100), 5) for task in ("QA1", "QA2", "QA3")}
    return pd.DataFrame(rows), lambda key, seed: arrays[key, seed], stories


@pytest.mark.parametrize(("drop", "verdict"), [
    ([0.20, 0.22, 0.18, 0.21, 0.19], "supported"),
    ([0.02, 0.03, 0.02, 0.01, 0.02], "not supported"),
    ([0.00, 0.40, 0.00, 0.02, 0.30], "inconclusive"),
])
def test_primary_verdict(drop, verdict):
    results, correct, stories = fake(drop)
    table = analyze.test_hypotheses(results, correct, stories, range(5)).set_index("hypothesis")
    assert table.loc["P", "verdict"] == verdict
    assert table.loc["P", "mean"] == pytest.approx(np.mean(drop))
    assert table.loc["P", "story_low"] <= np.mean(drop) <= table.loc["P", "story_high"]
    assert table.loc["H1a", "verdict"] == "not supported"  # no difference at all


def test_a_missing_seed_is_never_a_success():
    results, correct, stories = fake([0.2, 0.22, 0.18, 0.21, 0.19])
    failed = (results["task"] == "QA2") & (results["model"] == "3-hop") & (results["seed"] == 3)
    results.loc[failed, "status"] = "failed"
    table = analyze.test_hypotheses(results, correct, stories, range(5)).set_index("hypothesis")
    assert table.loc["P", ["verdict", "seeds"]].tolist() == ["inconclusive", 4]
