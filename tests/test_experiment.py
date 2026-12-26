import json

import pytest

torch = pytest.importorskip("torch")

from torch.utils.data import TensorDataset

from memn2n import experiment
from memn2n.experiment import learning_rate, make_runs, run_name, run_status, train_run
from memn2n.protocol import freeze_problems, load_grid

GRID = load_grid()


@pytest.fixture
def data():
    generator = torch.Generator().manual_seed(0)
    stories = torch.randint(1, 21, (96, 6, 4), generator=generator)
    dataset = TensorDataset(stories, stories[:, 0, :3], stories[:, 0, 0])
    return {"word2id": {str(i): i for i in range(21)}, "train": dataset, "val": dataset}


def test_the_grid_has_85_different_runs():
    runs = make_runs(GRID)
    assert len(runs) == len({run_name(run) for run in runs}) == GRID["total_runs"] == 85
    two = [run for run in runs if run["model"] == "2-hop"]
    assert len(two) == 10 and {run["task"] for run in two} == {"QA2"}
    assert {run["training"] for run in two} == {"standard", "random_age"}
    assert not [run for run in runs if run["model"] == "BoW" and run["training"] == "random_age"]


def test_learning_rate_is_halved_every_25_epochs():
    rates = [learning_rate(epoch, GRID["training"]) for epoch in (1, 25, 26, 50, 51, 60)]
    assert rates == [0.01, 0.01, 0.005, 0.005, 0.0025, 0.0025]


@pytest.mark.parametrize(("model", "training"), [("BoW", "standard"), ("2-hop", "standard"), ("2-hop", "random_age")])
def test_interrupted_run_ends_exactly_like_a_full_run(tmp_path, data, model, training):
    # 27 epochs: the interruption at 25 is also a change of learning rate
    run = {"task": "QA2", "model": model, "training": training, "seed": 1}
    name = run_name(run)
    options = {"data": data, "num_epochs": 27}
    assert train_run(run, tmp_path / "full", **options) == "completed"

    for stop in (1, 25):
        assert train_run(run, tmp_path / "cut", stop_after=stop, **options) == "interrupted"
        assert run_status(run, tmp_path / "cut") == ("interrupted", stop)
    assert train_run(run, tmp_path / "cut", **options) == "completed"

    full, cut = (torch.load(tmp_path / folder / f"{name}.pt") for folder in ("full", "cut"))
    assert full["history"] == cut["history"] and len(full["history"]) == 27
    assert full["epoch"] == cut["epoch"]
    assert full["val_loss"] == min(h["val_loss"] for h in full["history"])
    assert all(torch.equal(full["model_state"][k], v) for k, v in cut["model_state"].items())
    assert not list((tmp_path / "cut").glob("*.state.pt")) and not list((tmp_path / "cut").glob("*.tmp"))


def test_completed_run_is_skipped_and_changed_settings_are_refused(tmp_path, data):
    run = {"task": "QA1", "model": "1-hop", "training": "standard", "seed": 1}
    assert train_run(run, tmp_path, data=data, num_epochs=2) == "completed"
    before = (tmp_path / f"{run_name(run)}.pt").read_bytes()
    assert train_run(run, tmp_path, data=data, num_epochs=2) == "skipped"
    assert (tmp_path / f"{run_name(run)}.pt").read_bytes() == before
    with pytest.raises(RuntimeError, match="completed with other settings"):
        train_run(run, tmp_path, data=data, num_epochs=3)

    run["seed"] = 2
    train_run(run, tmp_path, data=data, num_epochs=3, stop_after=1)
    with pytest.raises(RuntimeError, match="started with other settings"):
        train_run(run, tmp_path, data=data, num_epochs=4)


def test_error_while_saving_keeps_the_previous_epoch(tmp_path, data, monkeypatch):
    run = {"task": "QA1", "model": "BoW", "training": "standard", "seed": 1}
    train_run(run, tmp_path, data=data, num_epochs=4, stop_after=2)

    def broken(content, file):
        file.write(b"half a file")
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(experiment.torch, "save", broken)
        with pytest.raises(OSError, match="disk full"):
            train_run(run, tmp_path, data=data, num_epochs=4)
    assert run_status(run, tmp_path) == ("interrupted", 2)
    assert train_run(run, tmp_path, data=data, num_epochs=4) == "completed"


def test_failed_run_is_reported_and_never_repeated(tmp_path, data, monkeypatch):
    run = {"task": "QA1", "model": "BoW", "training": "standard", "seed": 1}
    with monkeypatch.context() as patch:
        patch.setattr(experiment, "evaluate", lambda *_: (float("nan"), 0.0))
        assert train_run(run, tmp_path, data=data, num_epochs=2) == "failed"
    assert run_status(run, tmp_path)[0] == "failed"
    assert "epoch 1" in json.loads((tmp_path / f"{run_name(run)}.failed.json").read_text())["reason"]
    assert train_run(run, tmp_path, data=data, num_epochs=2) == "skipped"


def test_random_ages_do_not_change_the_batches(tmp_path, data, monkeypatch):
    seen = {}
    original = experiment.train_epoch

    def spy(model, loader, *args):
        seen.setdefault(current, []).append(loader.generator.get_state())
        return original(model, loader, *args)

    monkeypatch.setattr(experiment, "train_epoch", spy)
    for current in ("standard", "random_age"):
        train_run({"task": "QA1", "model": "1-hop", "training": current, "seed": 1}, tmp_path, data=data, num_epochs=3)
    assert all(torch.equal(a, b) for a, b in zip(seen["standard"], seen["random_age"]))


def test_final_seeds_are_refused_before_the_freeze(tmp_path, data):
    if not freeze_problems():
        pytest.skip("protocol frozen")
    with pytest.raises(RuntimeError, match="not frozen"):
        train_run(make_runs(GRID)[0], tmp_path, data=data)
    assert not list(tmp_path.iterdir())
