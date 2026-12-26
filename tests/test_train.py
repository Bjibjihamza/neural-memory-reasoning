import pytest

torch = pytest.importorskip("torch")

from torch.utils.data import DataLoader, TensorDataset

from memn2n.evaluate import check_age_control, evaluate
from memn2n.model import MemN2N
from memn2n.train import fit, random_empty_ages


def test_fit_learns_and_saves_the_best_checkpoint(tmp_path):
    torch.manual_seed(0)
    stories = torch.randint(1, 8, (10, 3, 4))
    data = TensorDataset(stories, stories[:, 0, :3], stories[:, 0, 0])
    loader = DataLoader(data, batch_size=4)  # the last batch has 2 examples
    model = MemN2N(8, 16, pad_id=0, num_hops=1, max_slots=3, init_std=0.1)
    criterion = torch.nn.CrossEntropyLoss()
    path = tmp_path / "best.pt"

    history = fit(model, loader, loader, criterion, torch.optim.Adam(model.parameters(), lr=0.01),
                  num_epochs=30, path=path, info={"seed": 0}, verbose=False)
    assert history["val_loss"][-1] < history["val_loss"][0]

    checkpoint = torch.load(path)
    assert checkpoint["seed"] == 0
    assert checkpoint["val_loss"] == min(history["val_loss"])
    model.load_state_dict(checkpoint["model_state"])
    before = {k: v.clone() for k, v in model.state_dict().items()}
    assert evaluate(model, loader, criterion)[0] == pytest.approx(checkpoint["val_loss"])
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())

    # the loss is the mean over examples, not the mean of batch means
    logits = model(stories, stories[:, 0, :3])[0]
    assert evaluate(model, loader, criterion)[0] == pytest.approx(
        criterion(logits, stories[:, 0, 0]).item(), abs=1e-5)


def test_random_empty_ages_keep_the_order_and_the_range():
    stories = torch.zeros(200, 6, 3, dtype=torch.long)
    stories[:, :4] = 5  # 4 real sentences, 2 empty slots
    generator = torch.Generator().manual_seed(0)
    ages = random_empty_ages(stories, 20, generator)[:, :4]
    assert torch.all(ages[:, :-1] > ages[:, 1:])  # older sentences keep a larger age
    assert ages.min() >= 0 and ages.max() <= 3 + 20
    assert ages.max() > 10  # ages of long stories are really visited

    normal = random_empty_ages(stories, 0, generator)[:, :4]
    assert normal[0].tolist() == [3, 2, 1, 0]


def test_age_control_must_match_the_longer_story():
    clean = {"context_ids": ["1", "2", "4"]}
    longer = {"context_ids": ["d2", "1", "2", "d1", "4", "d3"]}
    check_age_control(clean, longer, [4, 3, 1, 0, 0])
    with pytest.raises(ValueError, match="Sentence 2"):
        check_age_control(clean, longer, [4, 2, 1])
    with pytest.raises(ValueError, match="Empty slots"):
        check_age_control(clean, longer, [4, 3, 1, 7])
    with pytest.raises(ValueError, match="same original"):
        check_age_control(clean, {"context_ids": ["d1", "2", "4"]}, [2, 1, 0])
