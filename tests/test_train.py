import pytest

torch = pytest.importorskip("torch")

from torch.utils.data import DataLoader, TensorDataset

from memn2n.evaluate import evaluate
from memn2n.model import MemN2N
from memn2n.train import fit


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
