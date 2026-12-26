"""Final runner of Lab 09: train the approved runs, one checkpoint per epoch.

This file contains a solution of the Lab 09 exercises. Solve the notebook first.

For each run, ``folder`` contains one of these files:
- ``<name>.state.pt``: interrupted or in progress. Training continues from its last epoch.
- ``<name>.pt``: completed. The run is skipped.
- ``<name>.failed.json``: the loss became nan or infinite. Reported, never repeated.
"""
import hashlib
import json
import math
import os
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from .data import PAD_ID, build_vocab, encode_examples, load_train_val, longest_story
from .distractors import LEVELS, MEMORY_LIMIT, add_distractors, keep_memory, shifted_ages
from .evaluate import check_age_control, evaluate
from .model import BagOfWords, MemN2N
from .protocol import ROOT, check_run_allowed, load_grid
from .train import random_empty_ages
from .world import read_story, solve

CODE_FILES = ["data.py", "model.py", "train.py", "evaluate.py", "experiment.py"]


# ---------------------------------------------------------------- list of runs

def make_runs(grid, seeds=None, tasks=None):
    """Every (task, model, training, seed) of the grid, reference condition first."""
    models = {m["name"]: m for m in grid["models"]}
    runs = []
    for training, condition in grid["training_conditions"].items():
        for task in tasks or grid["benchmark"]["tasks"]:
            for name in condition["models"]:
                if task in models[name]["tasks"]:
                    for seed in seeds or grid["training"]["seeds"]:
                        runs.append({"task": task, "model": models[name]["label"], "training": training, "seed": seed})
    return runs


def run_name(run):
    return f"{run['task']}_{run['model']}_{run['training']}_seed{run['seed']}"


def model_config(label, grid):
    entry = next(m for m in grid["models"] if m["label"] == label)
    return yaml.safe_load((ROOT / "configs" / entry["config"]).read_text(encoding="utf-8"))


def make_model(run, vocab_size, config):
    """New model. The training seed fixes its starting weights."""
    torch.manual_seed(run["seed"])
    if run["model"] == "BoW":
        return BagOfWords(vocab_size, config["embedding_dim"], PAD_ID, init_std=config["init_std"])
    return MemN2N(vocab_size, config["embedding_dim"], PAD_ID, config["hops"], max_slots=config["max_slots"],
                  init_std=config["init_std"], hop_matrix=config["hop_matrix"])


@lru_cache(maxsize=1)
def load_task(task):
    """Vocabulary and encoded clean data. Training and validation only."""
    train, val = load_train_val(task)
    word2id = build_vocab(train)
    slots = min(MEMORY_LIMIT, longest_story(train + val))
    return {"word2id": word2id, "val_examples": val,
            "train": encode_examples(train, word2id, slots, keep_recent=True),
            "val": encode_examples(val, word2id, slots, keep_recent=True)}


# ---------------------------------------------------------------- safe files

def replace_file(temporary, path):
    """Atomic: ``path`` is the old file or the new one, never half of it.

    OneDrive or an antivirus can hold the file for a moment, so we try again.
    """
    for wait in (0.1, 0.2, 0.5, 1, 2, 5, None):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if wait is None:
                raise
            time.sleep(wait)


def save_checkpoint(content, path):
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as file:
        torch.save(content, file)
        file.flush()
        os.fsync(file.fileno())
    replace_file(temporary, path)


def settings_id(run, grid, num_epochs):
    """Digest of everything that must not change between two parts of the same run."""
    folder = Path(__file__).parent
    code = {name: (folder / name).read_text(encoding="utf-8") for name in CODE_FILES}
    content = {
        "run": run, "epochs": num_epochs, "model": model_config(run["model"], grid),
        "training": {k: v for k, v in grid["training"].items() if k != "seeds"},
        "random_age": grid["training_conditions"]["random_age"]["empty_ages"],
        "code": code, "torch": str(torch.__version__), "threads": torch.get_num_threads(),
    }
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------- training

def learning_rate(epoch, settings):
    """Learning rate of an epoch, counted from 1."""
    return settings["learning_rate"] / 2 ** ((epoch - 1) // settings["halve_learning_rate_every"])


def train_epoch(model, loader, optimizer, max_norm, max_empty=0, age_generator=None):
    """One epoch with the summed loss. Return the average loss per example."""
    model.train()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss, total = 0.0, 0
    for stories, questions, answers in loader:
        used = int((stories != PAD_ID).any(dim=-1).sum(dim=1).max())
        stories = stories[:, :used]  # slots that are empty in the whole batch: no effect, only slower
        optimizer.zero_grad()
        if age_generator is None:
            logits, _ = model(stories, questions)
        else:
            logits, _ = model(stories, questions, random_empty_ages(stories, max_empty, age_generator, PAD_ID))
        loss = criterion(logits, answers)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        optimizer.step()
        total_loss += loss.item()
        total += len(answers)
    return total_loss / total


def train_run(run, folder, *, grid=None, data=None, num_epochs=None, stop_after=None, commit="", log=None):
    """Train one run, or continue it. Return "skipped", "completed", "failed" or "interrupted".

    ``stop_after``: stop after this epoch, as an interruption would. For tests and benchmarks.
    """
    check_run_allowed(run)
    grid = grid or load_grid()
    settings = grid["training"]
    num_epochs = num_epochs or settings["epochs"]
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    name = run_name(run)
    done, state_path, failed = folder / f"{name}.pt", folder / f"{name}.state.pt", folder / f"{name}.failed.json"
    identity = settings_id(run, grid, num_epochs)

    if failed.exists():
        return "skipped"
    if done.exists():
        if torch.load(done)["settings_id"] != identity:
            raise RuntimeError(f"{name} was completed with other settings, code or PyTorch version")
        state_path.unlink(missing_ok=True)
        return "skipped"

    data = data or load_task(run["task"])
    model = make_model(run, len(data["word2id"]), model_config(run["model"], grid))
    optimizer = torch.optim.SGD(model.parameters(), lr=settings["learning_rate"], momentum=settings["momentum"],
                                weight_decay=settings["weight_decay"])
    shuffle = torch.Generator().manual_seed(run["seed"])
    ages = torch.Generator().manual_seed(run["seed"] + settings["random_age_seed_offset"])
    best, history, commits, seconds, first = None, [], [], 0.0, 1

    if state_path.exists():
        state = torch.load(state_path)
        if state["settings_id"] != identity:
            raise RuntimeError(f"{name} was started with other settings, code or PyTorch version")
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        shuffle.set_state(state["shuffle_state"])
        ages.set_state(state["age_state"])
        best, history, commits, seconds = state["best"], state["history"], state["commits"], state["seconds"]
        first = state["epoch"] + 1
    if commit not in commits:
        commits = [*commits, commit]

    train_loader = DataLoader(data["train"], batch_size=settings["batch_size"], shuffle=True, generator=shuffle)
    val_loader = DataLoader(data["val"], batch_size=250)
    max_empty = grid["training_conditions"]["random_age"]["empty_ages"][1]

    for epoch in range(first, num_epochs + 1):
        start = time.perf_counter()
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(epoch, settings)
        train_loss = train_epoch(model, train_loader, optimizer, settings["max_gradient_norm"], max_empty,
                                 ages if run["training"] == "random_age" else None)
        val_loss, val_acc = evaluate(model, val_loader, nn.CrossEntropyLoss())  # clean stories, normal ages
        seconds += time.perf_counter() - start
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc})

        if not (math.isfinite(train_loss) and math.isfinite(val_loss)):
            temporary = failed.with_name(failed.name + ".tmp")
            reason = f"loss is not finite at epoch {epoch}"
            temporary.write_text(json.dumps({"run": run, "reason": reason, "history": history, "commits": commits,
                                             "settings_id": identity}, indent=1), encoding="utf-8")
            replace_file(temporary, failed)
            state_path.unlink(missing_ok=True)
            return "failed"

        if best is None or val_loss < best["val_loss"]:  # a tie keeps the earliest epoch
            best = {"epoch": epoch, "val_loss": val_loss, "val_acc": val_acc,
                    "model_state": {k: v.clone() for k, v in model.state_dict().items()}}
        save_checkpoint({"run": run, "settings_id": identity, "epoch": epoch, "model_state": model.state_dict(),
                         "optimizer_state": optimizer.state_dict(), "shuffle_state": shuffle.get_state(),
                         "age_state": ages.get_state(), "best": best, "history": history, "commits": commits,
                         "seconds": seconds}, state_path)
        if log:
            log(f"{name} | epoch {epoch}/{num_epochs} | train loss {train_loss:.4f} | val loss {val_loss:.4f}")
        if epoch == stop_after and epoch < num_epochs:
            return "interrupted"

    save_checkpoint({"run": run, "settings_id": identity, **best, "last_model_state": model.state_dict(), "history": history, "commits": commits,
                     "seconds": seconds, "word2id": data["word2id"], "torch": str(torch.__version__)}, done)
    state_path.unlink(missing_ok=True)
    return "completed"


def run_status(run, folder):
    """("completed" | "failed" | "interrupted" | "waiting", number of finished epochs)."""
    folder, name = Path(folder), run_name(run)
    if (folder / f"{name}.failed.json").exists():
        return "failed", 0
    if (folder / f"{name}.pt").exists():
        return "completed", len(torch.load(folder / f"{name}.pt")["history"])
    if (folder / f"{name}.state.pt").exists():
        return "interrupted", torch.load(folder / f"{name}.state.pt")["epoch"]
    return "waiting", 0


# ---------------------------------------------------------------- evaluation

def build_evaluation(task, examples, word2id):
    """Paired conditions for the eligible questions. Stops at the first integrity problem."""
    from .data import UNK_ID, encode

    versions = [v for v in map(add_distractors, examples) if v is not None]
    seen = {level: [keep_memory(v[level], level) for v in versions] for level in LEVELS}
    ages = {level: torch.stack([shifted_ages(v, level) for v in versions]) for level in LEVELS}
    for number, version in enumerate(versions):
        for level in LEVELS:
            example, memory = version[level], seen[level][number]
            added = [i for i in example["context_ids"] if i.startswith("d")]
            problems = []
            if len(added) != level:
                problems.append("wrong number of distractors")
            if solve(example["context"], example["question"]) != example["answer"]:
                problems.append("the answer changed")
            if read_story(example["context"])["problems"]:
                problems.append("contradiction")
            if any(UNK_ID in encode(sentence, word2id) for sentence in example["context"]):
                problems.append("unknown word")
            if not set(example["supporting_ids"] + added) <= set(memory["context_ids"]):
                problems.append("a supporting fact or a distractor is not in memory")
            if problems:
                raise ValueError(f"{task}, {example['source_story']}, question {example['question_id']}, "
                                 f"level {level}: {', '.join(problems)}")
            check_age_control(seen[0][number], memory, ages[level][number])
    slots = MEMORY_LIMIT + max(LEVELS)
    return {"longer": {level: encode_examples(seen[level], word2id, slots).tensors for level in LEVELS},
            "clean": encode_examples(seen[0], word2id, MEMORY_LIMIT).tensors, "ages": ages,
            "all": encode_examples(examples, word2id, MEMORY_LIMIT, keep_recent=True).tensors,
            "versions": versions, "questions": len(versions), "coverage": len(versions) / len(examples)}


def predict(model, tensors, ages=None):
    """Prediction, probability of the correct answer, and attention (or None) of every question."""
    stories, questions, answers = tensors
    model.eval()
    predictions, probabilities, attentions = [], [], []
    with torch.no_grad():
        for part in torch.arange(len(answers)).split(500):
            inputs = (stories[part], questions[part]) + (() if ages is None else (ages[part],))
            logits, attention = model(*inputs)
            predictions.append(logits.argmax(dim=-1))
            probabilities.append(torch.softmax(logits, dim=-1)[torch.arange(len(part)), answers[part]])
            attentions.append(attention)
    attention = None if attentions[0] is None else torch.cat(attentions)
    return torch.cat(predictions), torch.cat(probabilities), attention


def accuracy(model, tensors):
    return (predict(model, tensors)[0] == tensors[2]).double().mean().item()


def evaluate_run(run, folder, evaluation, grid=None, data=None, predictions_folder=None):
    """One row per condition and level, for the selected epoch of a completed run.

    With ``predictions_folder``, one ``.npz`` file keeps, for each condition and level, the
    prediction, the probability of the correct answer and the attention of every question.
    """
    grid = grid or load_grid()
    data = data or load_task(run["task"])
    checkpoint = torch.load(Path(folder) / f"{run_name(run)}.pt")
    model = make_model(run, len(checkpoint["word2id"]), model_config(run["model"], grid))
    model.load_state_dict(checkpoint["model_state"])
    clean_train = accuracy(model, data["train"].tensors)
    limit = grid["checkpoint"]["not_converged_below_clean_training_accuracy"]
    info = {**run, "status": "completed", "epoch": checkpoint["epoch"], "clean_train_accuracy": clean_train,
            "converged": clean_train >= limit, "questions": evaluation["questions"],
            "coverage": evaluation["coverage"], "clean_accuracy_all_questions": accuracy(model, evaluation["all"])}
    rows, arrays = [], {"answers": evaluation["clean"][2].numpy()}
    conditions = [("distractors", evaluation["longer"], None)]
    if run["model"] != "BoW":  # Bag-of-Words has no ages
        conditions.append(("age_shift", {level: evaluation["clean"] for level in LEVELS}, evaluation["ages"]))
    for condition, tensors, ages in conditions:
        for level in LEVELS:
            predicted, probability, attention = predict(model, tensors[level], None if ages is None else ages[level])
            correct = predicted == tensors[level][2]
            rows.append({**info, "condition": condition, "level": level, "accuracy": correct.double().mean().item()})
            arrays[f"{condition}_{level}_prediction"] = predicted.numpy().astype("int16")
            arrays[f"{condition}_{level}_probability"] = probability.numpy()
            if attention is not None:  # (questions, hops, slots)
                arrays[f"{condition}_{level}_attention"] = attention.numpy()
    if predictions_folder is not None:
        predictions_folder = Path(predictions_folder)
        predictions_folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(predictions_folder / f"{run_name(run)}.npz", **arrays)
    return rows
