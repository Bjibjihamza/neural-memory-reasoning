"""Convergence study on clean stories: which settings make the models learn?

One run = one line added to results/convergence.csv. Training and validation data only.
Development runs, not final experiments. Seeds 42 to 46 are kept for Lab 09.

Example, the recommended recipe on QA3 with 3 hops:
python experiments/diagnostics/convergence.py QA3 3-hop --hop-matrix --optimizer sgd --lr 0.01 --seed 1
"""
import argparse
import csv
from pathlib import Path

import torch
import torch.nn as nn

from memn2n.data import PAD_ID, build_vocab, encode_examples, load_train_val, longest_story
from memn2n.model import MemN2N
from memn2n.train import random_empty_ages

MEMORY_LIMIT = 50
MAX_EMPTY_AGES = 20
FIELDS = ["task", "model", "hop_matrix", "optimizer", "lr", "clip", "halve_every_25", "training", "seed", "epochs",
          "best_epoch", "val_accuracy", "last_val_accuracy", "min_train_loss", "first_epoch_above_55"]


class BagOfWords(nn.Module):
    """The Lab 07 baseline."""

    def __init__(self, vocab_size, embedding_dim, pad_id):
        super().__init__()
        self.E = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.W = nn.Linear(2 * embedding_dim, vocab_size, bias=False)
        self.pad_id = pad_id
        with torch.no_grad():
            for weight in self.parameters():
                weight.normal_(0, 0.1)
            self.E.weight[pad_id] = 0

    def average(self, words):
        mask = words != self.pad_id
        return self.E(words).sum(dim=1) / mask.sum(dim=1, keepdim=True)

    def forward(self, stories, questions, ages=None):
        joined = torch.cat([self.average(stories.flatten(start_dim=1)), self.average(questions)], dim=-1)
        return self.W(joined), None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["QA1", "QA2", "QA3"])
    parser.add_argument("model", choices=["BoW", "1-hop", "2-hop", "3-hop"])
    parser.add_argument("--hop-matrix", action="store_true")
    parser.add_argument("--optimizer", choices=["sgd", "adam"], default="sgd")
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--no-clip", action="store_true")
    parser.add_argument("--no-halving", action="store_true")
    parser.add_argument("--random-age", action="store_true")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "results/convergence.csv")
    args = parser.parse_args()

    train, val = load_train_val(args.task)
    word2id = build_vocab(train)
    slots = min(MEMORY_LIMIT, longest_story(train + val))
    stories, questions, answers = encode_examples(train, word2id, slots, keep_recent=True).tensors
    val_stories, val_questions, val_answers = encode_examples(val, word2id, slots, keep_recent=True).tensors
    lengths = (stories != PAD_ID).any(dim=-1).sum(dim=1)

    torch.manual_seed(args.seed)
    if args.model == "BoW":
        model = BagOfWords(len(word2id), 32, PAD_ID)
    else:
        model = MemN2N(len(word2id), 32, PAD_ID, int(args.model[0]), max_slots=MEMORY_LIMIT + MAX_EMPTY_AGES,
                       init_std=0.1, hop_matrix=args.hop_matrix)

    # The paper sums the loss over the batch for SGD. Adam uses the mean.
    summed = args.optimizer == "sgd"
    criterion = nn.CrossEntropyLoss(reduction="sum" if summed else "mean")
    optimizer = (torch.optim.SGD if summed else torch.optim.Adam)(model.parameters(), lr=args.lr)
    generator = torch.Generator().manual_seed(args.seed)
    history = []
    for epoch in range(args.epochs):
        if epoch and epoch % 25 == 0 and not args.no_halving:
            for group in optimizer.param_groups:
                group["lr"] /= 2
        total = 0.0
        for batch in torch.randperm(len(answers), generator=generator).split(32):
            x = stories[batch][:, :int(lengths[batch].max())]  # drop slots that are empty for all
            ages = random_empty_ages(x, MAX_EMPTY_AGES, generator) if args.random_age else None
            optimizer.zero_grad()
            loss = criterion(model(x, questions[batch], ages)[0], answers[batch])
            loss.backward()
            if not args.no_clip:
                nn.utils.clip_grad_norm_(model.parameters(), 40 if summed else 1.0)
            optimizer.step()
            total += loss.item() * (1 if summed else len(batch))
        with torch.no_grad():
            logits, _ = model(val_stories, val_questions)
            val_loss = nn.functional.cross_entropy(logits, val_answers).item()
            accuracy = (logits.argmax(dim=-1) == val_answers).float().mean().item()
        history.append((total / len(answers), val_loss, accuracy))
        print(f"epoch {epoch + 1} | train loss {history[-1][0]:.4f} | val loss {val_loss:.4f} acc {accuracy:.3f}")

    best = min(range(args.epochs), key=lambda i: history[i][1])
    row = {"task": args.task, "model": args.model, "hop_matrix": int(args.hop_matrix), "optimizer": args.optimizer,
           "lr": args.lr, "clip": int(not args.no_clip), "halve_every_25": int(not args.no_halving),
           "training": "random_age" if args.random_age else "standard", "seed": args.seed, "epochs": args.epochs,
           "best_epoch": best + 1, "val_accuracy": round(history[best][2], 4),
           "last_val_accuracy": round(history[-1][2], 4), "min_train_loss": round(min(h[0] for h in history), 4),
           "first_epoch_above_55": next((i + 1 for i, h in enumerate(history) if h[2] > 0.55), "")}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    new = not args.out.exists()
    with open(args.out, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
