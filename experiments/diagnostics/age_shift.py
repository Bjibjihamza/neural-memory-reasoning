"""Age-shift diagnostic on QA1: how much of the accuracy drop needs no distractor?

Three conditions on the same validation questions:
- clean, level 0;
- age shift only: clean sentences with the ages they have in the longer story;
- distractors: the longer story itself.

Two training regimes, both on clean stories:
- "standard": normal ages (reference condition);
- "random_age": 0 to 20 empty ages placed at random between sentences (intervention).

Run from the project folder: python experiments/diagnostics/age_shift.py
The distractors come from Lab 08 (``memn2n.distractors``).

This is a diagnostic on validation data, not a final experiment.
"""
import argparse
import csv
from pathlib import Path

import torch

from memn2n.data import PAD_ID, build_vocab, encode_examples, load_train_val
from memn2n.distractors import add_distractors, shifted_ages
from memn2n.evaluate import check_age_control
from memn2n.model import MemN2N
from memn2n.train import random_empty_ages

LEVELS = [0, 5, 10, 20]
CLEAN_SLOTS = 10
MAX_SLOTS = CLEAN_SLOTS + max(LEVELS)
MAX_EMPTY_AGES = max(LEVELS)
FIELDS = ["task", "hops", "training", "seed", "level", "examples", "age_shift_accuracy", "distractor_accuracy"]


def train(data, vocab_size, hops, training, seed, epochs):
    stories, questions, answers = data
    torch.manual_seed(seed)
    model = MemN2N(vocab_size, 32, PAD_ID, hops, max_slots=MAX_SLOTS, init_std=0.1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for batch in torch.randperm(len(answers), generator=generator).split(32):
            ages = random_empty_ages(stories[batch], MAX_EMPTY_AGES, generator) if training == "random_age" else None
            optimizer.zero_grad()
            criterion(model(stories[batch], questions[batch], ages)[0], answers[batch]).backward()
            optimizer.step()
    return model.eval()


def accuracy(model, data, ages=None):
    stories, questions, answers = data
    with torch.no_grad():
        logits, _ = model(stories, questions, ages)
    return (logits.argmax(dim=-1) == answers).float().mean().item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "results/age_shift_qa1.csv")
    args = parser.parse_args()

    train_examples, val_examples = load_train_val("QA1")
    word2id = build_vocab(train_examples)
    versions = [add_distractors(example) for example in val_examples]
    train_data = encode_examples(train_examples, word2id, CLEAN_SLOTS).tensors
    clean = encode_examples([v[0] for v in versions], word2id, CLEAN_SLOTS).tensors
    longer = {n: encode_examples([v[n] for v in versions], word2id, MAX_SLOTS).tensors for n in LEVELS}
    ages = {n: torch.stack([shifted_ages(v, n, CLEAN_SLOTS) for v in versions]) for n in LEVELS}

    for n in LEVELS:
        for version, row in zip(versions, ages[n]):
            check_age_control(version[0], version[n], row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        for training in ("standard", "random_age"):
            for hops in (1, 3):
                for seed in args.seeds:
                    model = train(train_data, len(word2id), hops, training, seed, args.epochs)
                    for n in LEVELS:
                        row = {"task": "QA1", "hops": hops, "training": training, "seed": seed, "level": n,
                               "examples": len(versions),
                               "age_shift_accuracy": round(accuracy(model, clean, ages[n]), 4),
                               "distractor_accuracy": round(accuracy(model, longer[n]), 4)}
                        writer.writerow(row)
                        print(row, flush=True)


if __name__ == "__main__":
    main()
