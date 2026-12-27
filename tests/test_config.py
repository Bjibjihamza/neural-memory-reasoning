from pathlib import Path

import pytest
import yaml


def test_experiment_grid_has_both_memory_hops():
    root = Path(__file__).resolve().parents[1]
    grid = yaml.safe_load((root / "configs/experiment_grid.yaml").read_text())
    assert {m.get("hops") for m in grid["models"] if "hops" in m} == {1, 2, 3}
    assert grid["evaluation"]["distractor_counts"] == [0, 5, 10, 20]


def test_submission_has_required_fields_and_valid_description():
    root = Path(__file__).resolve().parents[1]
    if not (root / "reports/proposal/project-proposal.yml").exists():
        pytest.skip("the course proposal is not in the public package")
    p = yaml.safe_load((root / "reports/proposal/project-proposal.yml").read_text())
    assert set(p["proposal"]["dataset"]) == {"name", "source", "access_and_terms", "scope"}
    assert 40 <= len(p["description"].split()) <= 70
    assert (root / "reports/proposal" / p["thumbnail"]).exists()


def test_lab_09_configs_match_the_approved_protocol():
    root = Path(__file__).resolve().parents[1] / "configs"
    load = lambda name: yaml.safe_load((root / name).read_text(encoding="utf-8"))
    grid, one, three = load("experiment_grid.yaml"), load("one_hop.yaml"), load("three_hops.yaml")

    # the MemN2N models differ only by the number of hops
    assert {k for k in one if one[k] != three[k]} == {"hops"}
    two = load("two_hops.yaml")
    assert {k for k in one if one[k] != two[k]} == {"hops", "parameters"}
    assert two["parameters"]["QA2"] == one["parameters"]["QA2"]
    assert one["hop_matrix"] and one["temporal_encoding"]
    assert one["max_slots"] == one["clean_memory"] + max(grid["evaluation"]["distractor_counts"])
    assert grid["training"]["seeds"] == [42, 43, 44, 45, 46] and grid["training"]["restarts"] == 0
    assert "bag_of_words_baseline" not in grid["training_conditions"]["random_age"]["models"]


def test_config_parameter_counts_are_real():
    pytest.importorskip("torch")
    from memn2n.model import MemN2N

    root = Path(__file__).resolve().parents[1] / "configs"
    vocabulary = {"QA1": 21, "QA2": 35, "QA3": 36}
    for name in ("one_hop.yaml", "three_hops.yaml"):
        config = yaml.safe_load((root / name).read_text(encoding="utf-8"))
        for task, size in vocabulary.items():
            model = MemN2N(size, config["embedding_dim"], 0, config["hops"], max_slots=config["max_slots"],
                           init_std=config["init_std"], hop_matrix=config["hop_matrix"])
            assert sum(p.numel() for p in model.parameters()) == config["parameters"][task]
    baseline = yaml.safe_load((root / "baseline.yaml").read_text(encoding="utf-8"))
    assert baseline["parameters"] == {task: 3 * size * 32 for task, size in vocabulary.items()}
