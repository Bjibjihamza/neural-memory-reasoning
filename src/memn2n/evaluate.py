"""Evaluation loop from Lab 06, and the check of the age-shift control. Never updates the model."""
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


def check_age_control(clean, longer, ages):
    """Check that the control gives each original sentence its exact age in the longer story.

    ``clean`` and ``longer`` are the examples as the model sees them, after the memory
    limit. ``ages`` are the control ages of the clean slots. Sentences are compared by
    ID, so two sentences with the same words cannot be confused. Raises ValueError.
    """
    ids, longer_ids = clean["context_ids"], longer["context_ids"]
    ages = [int(age) for age in ages]
    if any(ages[len(ids):]):
        raise ValueError("Empty slots must have age 0")
    kept = [i for i in longer_ids if i in set(ids)]
    if kept != ids:
        raise ValueError("The two stories do not contain the same original sentences")
    for name, age in zip(ids, ages):
        real_age = len(longer_ids) - 1 - longer_ids.index(name)
        if age != real_age:
            raise ValueError(f"Sentence {name}: control age {age}, but age {real_age} in the longer story")
