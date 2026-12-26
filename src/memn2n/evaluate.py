"""Evaluation loop from Lab 06. Never updates the model."""
import torch


def evaluate(model, loader, criterion):
    """Return (loss, accuracy), both weighted by the number of examples."""
    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for stories, questions, answers in loader:
            logits, attention = model(stories, questions)
            loss = criterion(logits, answers)

            n = answers.size(0)
            total_loss += loss.item() * n
            correct += (logits.argmax(dim=-1) == answers).sum().item()
            total += n

    return total_loss / total, correct / total
