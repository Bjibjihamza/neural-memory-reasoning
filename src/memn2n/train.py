"""Training loops from Lab 06.

They work with any model whose forward returns (logits, something).
"""
import torch

from .evaluate import evaluate


def train_one_epoch(model, loader, criterion, optimizer):
    """Update the model once per batch. Return (loss, accuracy) over the epoch."""
    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for stories, questions, answers in loader:
        optimizer.zero_grad()
        logits, attention = model(stories, questions)
        loss = criterion(logits, answers)
        loss.backward()
        optimizer.step()

        n = answers.size(0)  # the last batch is smaller
        total_loss += loss.item() * n
        correct += (logits.argmax(dim=-1) == answers).sum().item()
        total += n

    return total_loss / total, correct / total


def fit(model, train_loader, val_loader, criterion, optimizer, num_epochs, path=None, info=None, verbose=True):
    """Train for ``num_epochs`` and return the history.

    With ``path``, the epoch with the lowest validation loss is saved there.
    ``info`` is a dictionary added to the checkpoint (task, seed, settings...).
    """
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")

    for epoch in range(num_epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = evaluate(model, val_loader, criterion)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if path is not None and val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                **(info or {}),
                "model_state": model.state_dict(),
                "epoch": epoch + 1,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }, path)

        if verbose:
            print(f"epoch {epoch + 1} | train loss {train_loss:.4f} acc {train_acc:.3f}"
                  f" | val loss {val_loss:.4f} acc {val_acc:.3f}")

    return history


def random_empty_ages(stories, max_empty, generator, pad_id=0):
    """Ages of clean sentences with 0 to ``max_empty`` empty ages placed at random.

    Robustness intervention (ADR-010): the sentences do not change, only their ages do.
    Pass the result as ``ages`` to MemN2N. The normal ages are the reference condition.
    """
    batch, slots = stories.shape[:2]
    length = (stories != pad_id).any(dim=-1).sum(dim=1, keepdim=True)
    index = torch.arange(slots)
    normal = (length - 1 - index).clamp(min=0)

    count = torch.randint(0, max_empty + 1, (batch, 1), generator=generator)
    used = torch.arange(max_empty) < count
    gap = (torch.rand(batch, max_empty, generator=generator) * (length + 1)).long()
    later = (gap.unsqueeze(1) > index.view(1, slots, 1)) & used.unsqueeze(1)
    return normal + later.sum(dim=-1)
