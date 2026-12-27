"""Follow-up experiments of Lab 12.8. Rules: docs/FOLLOWUP_PROTOCOL.md.

check      tests that give no new result: draw 42 must repeat Lab 09, the training loop must repeat the frozen one
train      the 15 runs with the original random noise (12.8C)
evaluate   these 15 runs under the test conditions of Lab 09, once
draws      all models with 20 new distractor draws (12.8B)
questions  all models with random questions (12.8B)

Every command except check needs the frozen and committed protocol.
The code and the results of Lab 09 are only read, never changed.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

import numpy as np

np.linalg.inv(np.eye(2))  # NumPy before PyTorch, see experiments/lab09/analyze.py

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments/lab09")]

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

import run as lab09  # noqa: E402
from memn2n import experiment as frozen  # noqa: E402
from memn2n.data import PAD_ID, UNK_ID, encode, encode_examples  # noqa: E402
from memn2n.distractors import LEVELS, MEMORY_LIMIT, add_distractors, keep_memory  # noqa: E402
from memn2n.evaluate import evaluate  # noqa: E402
from memn2n.protocol import load_grid, load_test_examples  # noqa: E402
from memn2n.world import solve  # noqa: E402

HERE = Path(__file__).resolve().parent
PROTOCOL = ROOT / "docs/FOLLOWUP_PROTOCOL.md"
LAB09_MODELS = ROOT / "outputs/checkpoints/lab09_final"
LAB09_PREDICTIONS = ROOT / "outputs/predictions/lab09_final/test"
NEW_MODELS = ROOT / "outputs/checkpoints/lab12_original_rn"
PREDICTIONS = ROOT / "outputs/predictions/lab12_followup"

TASKS = ["QA1", "QA2", "QA3"]
SEEDS = [42, 43, 44, 45, 46]
DRAW_SEEDS = list(range(101, 121))
QUESTION_SEEDS = list(range(201, 206))
NOISE_SEED_OFFSET = 2000  # Lab 09 used 1000 for extended-RN
RN_RUNS = [{"task": t, "model": "3-hop", "training": "original_rn", "seed": s} for t in TASKS for s in SEEDS]


def require_frozen():
    """Stop if the protocol is not frozen, or if something that defines the experiment is not committed."""
    if "**Status: FROZEN" not in PROTOCOL.read_text(encoding="utf-8"):
        sys.exit("docs/FOLLOWUP_PROTOCOL.md is not frozen.")

    def git(*command):
        return subprocess.run(["git", *command], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()

    changed = git("status", "--porcelain", "src", "configs", "experiments/lab09", "experiments/lab12_followup/followup.py",
                  "experiments/lab12_followup/followup_analysis.py", "docs/FOLLOWUP_PROTOCOL.md", "docs/EXPERIMENT_PROTOCOL.md")
    if changed:
        sys.exit("Commit these files first:\n" + changed)
    return git("rev-parse", "HEAD")


# ---------------------------------------------------------------- 12.8C: original random noise

def original_noise_ages(stories, size, generator, pad_id=PAD_ID):
    """Ages of the released MemN2N code (MemN2N-babi-matlab/train.m), for one batch.

    A story of n sentences gets b empty positions, b uniform in 0..ceil(0.1 n). Its sentences keep their order and
    take a random subset of the n + b ages. An age beyond the memory size becomes the largest one.
    """
    batch, slots = stories.shape[:2]
    length = (stories != pad_id).any(dim=-1).sum(dim=1, keepdim=True)
    most = (length + 9) // 10  # ceil(0.1 n), exact
    blank = (torch.rand(batch, 1, generator=generator) * (most + 1)).long()
    keys = torch.rand(batch, slots + int(most.max()), generator=generator)
    places = torch.arange(keys.shape[1])
    order = keys.masked_fill(places >= length + blank, 2.0).argsort(dim=1)  # a random permutation of the n + b ages first
    chosen = order.masked_fill(places >= length, 10_000).sort(dim=1).values  # its first n values, youngest first
    youngest_first = (length - 1 - torch.arange(slots)).clamp(min=0)
    ages = chosen.gather(1, youngest_first).clamp(max=size - 1)
    return ages.masked_fill(torch.arange(slots) >= length, 0)


def weights_id(model):
    return hashlib.sha256(b"".join(v.numpy().tobytes() for v in model.state_dict().values())).hexdigest()


def check_pairing(run, checkpoint, data):
    """The run started from the weights of the no-RN run with the same seed, and saw the batches in the same order."""
    twin = frozen.make_model({**run, "training": "standard"}, len(data["word2id"]), frozen.model_config(run["model"], load_grid()))
    shuffle = torch.Generator().manual_seed(run["seed"])
    loader = DataLoader(torch.arange(len(data["train"])), batch_size=load_grid()["training"]["batch_size"], shuffle=True, generator=shuffle)
    for _ in checkpoint["history"]:
        for _ in loader:
            pass
    if checkpoint["start_weights"] != weights_id(twin) or not torch.equal(checkpoint["shuffle_state"], shuffle.get_state()):
        sys.exit(f"{frozen.run_name(run)} is not paired with its no-RN run")


def train_one(run, folder, *, data=None, num_epochs=None, noise=original_noise_ages, commit=""):
    """The loop of memn2n.experiment.train_run, with the frozen train_epoch. Only the ages are different."""
    grid = load_grid()
    settings = grid["training"]
    num_epochs = num_epochs or settings["epochs"]
    folder.mkdir(parents=True, exist_ok=True)
    done, failed = (folder / f"{frozen.run_name(run)}{end}" for end in (".pt", ".failed.json"))
    if done.exists() or failed.exists():
        return "skipped"
    data = data or frozen.load_task(run["task"])
    size = data["train"].tensors[0].shape[1]  # memory size of the released code: min(50, longest story)
    model = frozen.make_model(run, len(data["word2id"]), frozen.model_config(run["model"], grid))
    start_weights = weights_id(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=settings["learning_rate"], momentum=settings["momentum"],
                                weight_decay=settings["weight_decay"])
    shuffle = torch.Generator().manual_seed(run["seed"])
    ages = torch.Generator().manual_seed(run["seed"] + NOISE_SEED_OFFSET)
    train_loader = DataLoader(data["train"], batch_size=settings["batch_size"], shuffle=True, generator=shuffle)
    val_loader = DataLoader(data["val"], batch_size=250)
    best, history, start = None, [], time.perf_counter()

    before = frozen.random_empty_ages
    frozen.random_empty_ages = noise  # train_epoch calls it by this name
    try:
        for epoch in range(1, num_epochs + 1):
            for group in optimizer.param_groups:
                group["lr"] = frozen.learning_rate(epoch, settings)
            train_loss = frozen.train_epoch(model, train_loader, optimizer, settings["max_gradient_norm"], size, ages)
            val_loss, val_acc = evaluate(model, val_loader, nn.CrossEntropyLoss())  # clean stories, normal ages
            history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc})
            if not (math.isfinite(train_loss) and math.isfinite(val_loss)):
                failed.write_text(json.dumps({"run": run, "history": history, "commit": commit}), encoding="utf-8")
                return "failed"
            if best is None or val_loss < best["val_loss"]:
                best = {"epoch": epoch, "val_loss": val_loss, "val_acc": val_acc,
                        "model_state": {k: v.clone() for k, v in model.state_dict().items()}}
    finally:
        frozen.random_empty_ages = before
    frozen.save_checkpoint({"run": run, **best, "last_model_state": model.state_dict(), "history": history, "commits": [commit],
                            "start_weights": start_weights, "shuffle_state": shuffle.get_state(),
                            "seconds": time.perf_counter() - start, "word2id": data["word2id"],
                            "torch": str(torch.__version__)}, done)
    return "completed"


def work(run, commit):
    lab09.prepare_process(1)
    return train_one(run, NEW_MODELS, commit=commit)


def train(args):
    commit = require_frozen()
    guard = lab09.lock(NEW_MODELS)
    args.threads = 1
    with open(NEW_MODELS / "launches.jsonl", "a", encoding="utf-8") as file:
        file.write(json.dumps(lab09.describe_launch(args, commit, RN_RUNS)) + "\n")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        jobs = {pool.submit(work, run, commit): run for run in RN_RUNS}
        for number, job in enumerate(as_completed(jobs), 1):
            print(f"[{number}/{len(RN_RUNS)}] {frozen.run_name(jobs[job])}: {job.result()}", flush=True)
    guard.close()


def evaluate_new(args):
    require_frozen()
    out = HERE / "results_original_rn.csv"
    if out.exists():
        sys.exit(f"{out} already exists. Results are never overwritten.")
    missing = [frozen.run_name(r) for r in RN_RUNS if frozen.run_status(r, NEW_MODELS)[0] not in ("completed", "failed")]
    if missing:
        sys.exit(f"Not finished: {missing}")
    rows = []
    for task in TASKS:
        data = frozen.load_task(task)
        evaluation = frozen.build_evaluation(task, load_test_examples(task), data["word2id"])
        for run in (r for r in RN_RUNS if r["task"] == task):
            if frozen.run_status(run, NEW_MODELS)[0] == "failed":
                rows.append({**run, "status": "failed"})
            else:
                check_pairing(run, torch.load(NEW_MODELS / f"{frozen.run_name(run)}.pt"), data)
                rows += frozen.evaluate_run(run, NEW_MODELS, evaluation, data=data,
                                            predictions_folder=PREDICTIONS / "original_rn")
    with open(out, "x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, list(max(rows, key=len)))
        writer.writeheader()
        writer.writerows(rows)
    print("saved:", out)


# ---------------------------------------------------------------- 12.8B: new draws and random questions

def load_models(with_new):
    """{task: [(name, model)]} for the 85 models of Lab 09, and the completed models of 12.8C."""
    grid = load_grid()
    runs = [(r, LAB09_MODELS) for r in frozen.make_runs(grid)]
    if with_new:
        runs += [(r, NEW_MODELS) for r in RN_RUNS if frozen.run_status(r, NEW_MODELS)[0] == "completed"]
    models = {task: [] for task in TASKS}
    for run, folder in runs:
        checkpoint = torch.load(folder / f"{frozen.run_name(run)}.pt")
        model = frozen.make_model(run, len(checkpoint["word2id"]), frozen.model_config(run["model"], grid))
        model.load_state_dict(checkpoint["model_state"])
        models[run["task"]].append((frozen.run_name(run), model))
    return models


def one_draw(seed, models):
    """Predictions of every model for one distractor draw. The checks of Lab 09 run before any prediction."""
    arrays, digest = {}, hashlib.sha256()
    before = frozen.add_distractors
    frozen.add_distractors = partial(add_distractors, seed=seed)  # build_evaluation calls it by this name
    try:
        evaluations = {task: frozen.build_evaluation(task, load_test_examples(task), frozen.load_task(task)["word2id"])
                       for task in TASKS}
    finally:
        frozen.add_distractors = before
    for task, evaluation in evaluations.items():
        digest.update(json.dumps([v[20]["context"] for v in evaluation["versions"]]).encode())
        arrays[f"{task}|answers"] = evaluation["clean"][2].numpy().astype("int16")
        for name, model in models[task]:
            for level in LEVELS:
                arrays[f"{name}|distractors|{level}"] = frozen.predict(model, evaluation["longer"][level])[0].numpy().astype("int16")
                if "_BoW_" not in name:
                    arrays[f"{name}|age_shift|{level}"] = frozen.predict(
                        model, evaluation["clean"], evaluation["ages"][level])[0].numpy().astype("int16")
    return arrays, digest.hexdigest()


def compare_with_lab09(arrays, levels):
    """Number of prediction arrays that are identical to those of Lab 09. Stops at a difference."""
    same = 0
    for key, values in arrays.items():
        name, *cell = key.split("|")
        path = LAB09_PREDICTIONS / f"{name}.npz"
        if len(cell) == 2 and int(cell[1]) in levels and path.exists():
            with np.load(path) as saved:
                if not np.array_equal(saved[f"{cell[0]}_{cell[1]}_prediction"], values):
                    sys.exit(f"{key} differs from Lab 09")
            same += 1
    return same


def save_arrays(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    frozen.replace_file(temporary, path)


def draws(args):
    require_frozen()
    lab09.prepare_process(args.jobs)
    models = load_models(with_new=True)
    if sum(map(len, models.values())) != 85 + len(RN_RUNS) and not list(NEW_MODELS.glob("*.failed.json")):
        sys.exit("Train the runs of 12.8C first, so that every draw contains the same models.")
    for seed in DRAW_SEEDS:
        path = PREDICTIONS / f"draw{seed}.npz"
        if path.exists():
            continue
        arrays, digest = one_draw(seed, models)
        same = compare_with_lab09(arrays, levels=[0])  # the clean stories do not depend on the draw
        save_arrays(path, {**arrays, "sha256": np.array(digest)})
        print(f"draw {seed}: saved, {same} clean arrays identical to Lab 09, stories {digest[:12]}", flush=True)


def random_questions(task, seed):
    """Test examples with the question of another test example, always a different text. Uses no model.

    ``new_answer`` is the answer of the rule-based reader to the new question, or None if the story has no answer.
    """
    examples = load_test_examples(task)
    pool = [e["question"] for e in examples]
    result = []
    for e in examples:
        rng = random.Random(f"question-{seed}-{e['source_story']}-{e['question_id']}")
        question = e["question"]
        while question == e["question"]:
            question = rng.choice(pool)
        kept = keep_memory(e, 0)["context"]
        answers = {solve(e["context"], question), solve(kept, question)}
        result.append({**e, "question": question, "new_answer": answers.pop() if len(answers) == 1 else None})
    return result


def questions(args):
    require_frozen()
    lab09.prepare_process(args.jobs)
    models = load_models(with_new=True)
    for seed in QUESTION_SEEDS:
        path, arrays = PREDICTIONS / f"questions{seed}.npz", {}
        if path.exists():
            continue
        for task in TASKS:
            word2id, examples = frozen.load_task(task)["word2id"], random_questions(task, seed)
            assert not any(UNK_ID in encode(e["question"], word2id) for e in examples)
            tensors = encode_examples(examples, word2id, MEMORY_LIMIT, keep_recent=True).tensors
            original = encode_examples(load_test_examples(task), word2id, MEMORY_LIMIT, keep_recent=True).tensors
            arrays[f"{task}|old"] = tensors[2].numpy().astype("int16")
            arrays[f"{task}|new"] = np.array([word2id[e["new_answer"]] if e["new_answer"] else -1 for e in examples], "int16")
            for name, model in models[task]:
                arrays[f"{name}|random"] = frozen.predict(model, tensors)[0].numpy().astype("int16")
                arrays[f"{name}|original"] = frozen.predict(model, original)[0].numpy().astype("int16")
        save_arrays(path, arrays)
        print(f"questions {seed}: saved", flush=True)


# ---------------------------------------------------------------- tests without new results

def literal_noise(n, size, rng):
    """Direct translation of the noise in MemN2N-babi-matlab/train.m (Copyright 2015-present, Facebook, Inc., BSD license),
    for one story. Ages from 0, oldest sentence first. Used only to test our version."""
    nblank = rng.integers(0, math.ceil(n * 0.1) + 1)
    rt = rng.permutation(n + nblank) + 1
    rt[rt > size] = size
    return np.sort(rt[:n])[::-1] - 1


def check(args):
    lab09.prepare_process(args.jobs)
    # 1. the noise has the distribution of the released code
    rng, generator = np.random.default_rng(0), torch.Generator().manual_seed(0)
    for n, size in ((2, 10), (10, 10), (13, 50), (50, 50)):
        stories = torch.zeros(40_000, size, 1, dtype=torch.long)
        stories[:, :n] = 1
        ours = original_noise_ages(stories, size, generator)[:, :n].numpy()
        theirs = np.array([literal_noise(n, size, rng) for _ in range(40_000)])
        assert ours.max() == theirs.max() == min(n + math.ceil(n * 0.1), size) - 1 and (np.diff(ours, axis=1) <= 0).all()
        gap = max(abs((ours[:, k] == a).mean() - (theirs[:, k] == a).mean()) for k in range(n) for a in range(size))
        assert gap < 0.02, gap
        print(f"noise, {n} sentences: largest difference between the two age distributions {gap:.4f}")
    # 2. without noise, the loop gives exactly the weights of the frozen train_run (development seed, 2 epochs)
    def normal(stories, size, generator, pad_id=PAD_ID):
        length = (stories != pad_id).any(dim=-1).sum(dim=1, keepdim=True)
        return (length - 1 - torch.arange(stories.shape[1])).clamp(min=0)

    def drawn_but_not_used(stories, size, generator, pad_id=PAD_ID):
        original_noise_ages(stories, size, generator)
        return normal(stories, size, generator)

    with tempfile.TemporaryDirectory() as folder:
        for task in TASKS:
            run = {"task": task, "model": "3-hop", "training": "standard", "seed": 1}
            a, b, c = Path(folder) / "a", Path(folder) / "b", Path(folder) / "c"
            frozen.train_run(run, a, num_epochs=2)
            train_one(run, b, num_epochs=2, noise=drawn_but_not_used)  # drawing the noise disturbs nothing else
            first, second = (torch.load(f / f"{frozen.run_name(run)}.pt") for f in (a, b))
            assert first["history"] == second["history"]
            assert all(torch.equal(v, second["last_model_state"][k]) for k, v in first["last_model_state"].items())
            noisy = {**run, "training": "original_rn"}
            assert train_one(noisy, c, num_epochs=2) == "completed"
            third = torch.load(c / f"{frozen.run_name(noisy)}.pt")
            assert third["history"] != first["history"]
            check_pairing(noisy, third, frozen.load_task(task))
            print(f"{task}: noise drawn but not used: identical to the frozen loop; noisy run: same first weights and batch order")
    # 3. draw 42 repeats Lab 09
    models = load_models(with_new=False)
    start = time.perf_counter()
    arrays, _ = one_draw(42, models)
    print(f"draw 42: {compare_with_lab09(arrays, LEVELS)} arrays identical to Lab 09, {time.perf_counter() - start:.0f} s")
    # 4. random questions: numbers of questions, no model
    for task in TASKS:
        parts = [random_questions(task, seed) for seed in QUESTION_SEEDS]
        print(task, "| new question has an answer", [sum(e["new_answer"] is not None for e in p) for p in parts],
              "| and it differs from the old one", [sum(e["new_answer"] not in (None, e["answer"]) for e in p) for p in parts])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = {"check": check, "train": train, "evaluate": evaluate_new, "draws": draws, "questions": questions}
    parser.add_argument("command", choices=commands)
    parser.add_argument("--jobs", type=int, default=4, help="runs at the same time (train) or threads (other commands)")
    args = parser.parse_args()
    commands[args.command](args)


if __name__ == "__main__":
    main()
