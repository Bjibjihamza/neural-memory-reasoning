"""Command line of the Lab 09 runs. See experiments/lab09/README.md.

status     what is done, interrupted or waiting. Trains nothing.
benchmark  a few epochs per kind of run with a development seed: time and memory.
train      train or continue the runs. Refused for the final seeds before the freeze.
evaluate   evaluate the completed runs on validation or test. Test: frozen protocol, all runs done, once.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FINAL_DIR = ROOT / "outputs/checkpoints/lab09_final"
DEV_DIR = ROOT / "outputs/checkpoints/lab09_runner_dev"
DEV_SEEDS = [1, 2]


def side_folder(kind, folder):
    """outputs/<kind>/<name of the checkpoint folder>"""
    return ROOT / "outputs" / kind / Path(folder).name


def describe_launch(args, commit, runs):
    """Everything needed to describe the machine and the software in the paper."""
    import hashlib
    import platform
    from importlib.metadata import version

    import torch

    from memn2n.data import ARCHIVE_PATH

    return {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "command": sys.argv[1:], "runs": len(runs), "jobs": args.jobs,
            "threads": args.threads, "commit": commit, "python": platform.python_version(), "system": platform.platform(),
            "processor": platform.processor(), "logical_processors": os.cpu_count(), "cuda": torch.cuda.is_available(),
            "packages": {name: version(name) for name in ("torch", "numpy", "scikit-learn", "pandas", "PyYAML")},
            "dataset_sha256": hashlib.sha256(Path(ARCHIVE_PATH).read_bytes()).hexdigest()}


def prepare_process(threads):
    """Few threads and low priority, so that other programs stay fast."""
    import torch

    torch.set_num_threads(threads)
    if sys.platform == "win32":
        import ctypes

        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass(ctypes.c_void_p(kernel.GetCurrentProcess()), 0x4000)  # below normal
    else:
        os.nice(10)


def lock(folder):
    """Only one launcher per folder. The system frees the lock if the program stops."""
    folder.mkdir(parents=True, exist_ok=True)
    file = open(folder / "runner.lock", "w")  # noqa: SIM115
    try:
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit("Another launcher already uses this folder.")
    return file


def git_commit(final):
    def git(*command):
        return subprocess.run(["git", *command], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()

    changed = git("status", "--porcelain", "src", "configs", "experiments/lab09")
    if final and changed:
        sys.exit("Final runs need committed code and settings:\n" + changed)
    return git("rev-parse", "HEAD") + ("-modified" if changed else "")


def work(run, folder, epochs, threads, commit, verbose):
    prepare_process(threads)
    from memn2n.experiment import run_name, train_run

    logs = side_folder("logs", folder)
    logs.mkdir(parents=True, exist_ok=True)

    def log(text):
        with open(logs / f"{run_name(run)}.log", "a", encoding="utf-8") as file:
            file.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} | {text}\n")
        if verbose:
            print(text, flush=True)

    log(f"process {os.getpid()} starts or continues, commit {commit}")
    result = train_run(run, folder, num_epochs=epochs, commit=commit, log=log)
    log(result)
    return result


def train(args, runs, folder):
    from memn2n.experiment import run_name
    from memn2n.protocol import check_run_allowed

    for run in runs:
        check_run_allowed(run)
    commit = git_commit(final=not args.dev)
    guard = lock(folder)
    logs = side_folder("logs", folder)
    logs.mkdir(parents=True, exist_ok=True)
    with open(logs / "launches.jsonl", "a", encoding="utf-8") as file:
        file.write(json.dumps(describe_launch(args, commit, runs)) + "\n")
    start, count = time.perf_counter(), Counter()
    pool = ProcessPoolExecutor(max_workers=args.jobs)
    try:
        jobs = {pool.submit(work, run, folder, args.epochs, args.threads, commit, args.verbose): run for run in runs}
        for number, job in enumerate(as_completed(jobs), 1):
            result = job.result()  # an unexpected error stops everything; finished epochs are kept
            count[result] += 1
            print(f"[{number}/{len(runs)}] {run_name(jobs[job])}: {result}"
                  f" | {(time.perf_counter() - start) / 60:.1f} min", flush=True)
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        print("Stopped. Use the same command to continue.", flush=True)
        raise
    pool.shutdown()
    guard.close()
    print(dict(count))


def status(runs, folder):
    from memn2n.experiment import run_name, run_status

    states = {run_name(run): run_status(run, folder) for run in runs}
    print(f"{len(runs)} runs:", dict(Counter(state for state, _ in states.values())))
    for name, (state, epochs) in states.items():
        if state in ("interrupted", "failed"):
            print("-", name, state, f"after {epochs} epochs" if epochs else "")


def evaluate(args, runs, folder):
    from memn2n.experiment import build_evaluation, evaluate_run, load_task, run_status
    from memn2n.protocol import load_test_examples, require_frozen

    prepare_process(args.threads)
    if args.split == "test":
        require_frozen()
        if args.dev:
            sys.exit("Development runs are never evaluated on the test set.")
    out = (folder if args.dev else ROOT / "experiments/lab09") / f"results_{args.split}.csv"
    if out.exists():
        sys.exit(f"{out} already exists. Results are never overwritten.")
    states = [run_status(run, folder)[0] for run in runs]
    if set(states) - {"completed", "failed"}:
        sys.exit("Some runs are not finished. Use the status command.")

    tasks = list(dict.fromkeys(run["task"] for run in runs))
    evaluations = {}  # every integrity check passes before the first score
    out.with_name(f"data_{args.split}.csv").unlink(missing_ok=True)  # left by an evaluation that stopped
    for task in tasks:
        data = load_task(task)
        examples = data["val_examples"] if args.split == "validation" else load_test_examples(task)
        evaluations[task] = build_evaluation(task, examples, data["word2id"])
        print(task, "| questions", evaluations[task]["questions"], f"| coverage {evaluations[task]['coverage']:.1%}")
        describe_data(task, args.split, examples, evaluations[task], out.with_name(f"data_{args.split}.csv"))
    rows = []
    for task in tasks:
        for run, state in zip(runs, states):
            if run["task"] == task:
                rows += evaluate_run(run, folder, evaluations[task], predictions_folder=side_folder("predictions", folder) / args.split) if state == "completed" else [{**run, "status": state}]
    fields = list(max(rows, key=len))
    with open(out, "x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        writer.writerows(rows)
    print("saved:", out)


def describe_data(task, split, examples, evaluation, path):
    """Save the evaluated stories, and describe coverage, memory and overlap with training."""
    from memn2n.data import load_train_val
    from memn2n.distractors import DISTRACTOR_SEED, LEVELS, MEMORY_LIMIT

    def key(example):
        return (*example["context"], example["question"])

    versions = evaluation["versions"]
    content = {"task": task, "split": split, "distractor_seed": DISTRACTOR_SEED, "memory_limit": MEMORY_LIMIT,
               "levels": {level: [v[level] for v in versions] for level in LEVELS}}
    (ROOT / f"data/distractors/{task}_{split}_seed{DISTRACTOR_SEED}.json").write_text(json.dumps(content), encoding="utf-8")
    kept = {(v[0]["source_story"], v[0]["question_id"]) for v in versions}
    lengths = {True: [], False: []}
    for e in examples:
        lengths[(e["source_story"], e["question_id"]) in kept].append(len(e["context"]))
    trained = {key(e) for e in load_train_val(task)[0]}
    row = {"task": task, "split": split, "questions": len(examples), "eligible": len(versions),
           "mean_sentences_eligible": sum(lengths[True]) / len(lengths[True]),
           "mean_sentences_removed": sum(lengths[False]) / len(lengths[False]) if lengths[False] else "",
           "stories_cut_to_memory": sum(len(e["context"]) > MEMORY_LIMIT for e in examples),
           "also_in_training": sum(key(e) in trained for e in examples)}
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, row)
        if new:
            writer.writeheader()
        writer.writerow(row)


def benchmark(args):
    import psutil

    prepare_process(args.threads)
    from memn2n.experiment import load_task, make_runs, train_run
    from memn2n.protocol import load_grid

    grid = load_grid()
    process = psutil.Process()
    total = 0.0
    print("task model training | seconds per epoch | minutes per run")
    with tempfile.TemporaryDirectory() as folder:
        for run in make_runs(grid, seeds=[1]):
            data = load_task(run["task"])
            start = time.perf_counter()
            train_run(run, folder, data=data, stop_after=args.epochs or 2)
            epoch = (time.perf_counter() - start) / (args.epochs or 2)
            minutes = epoch * grid["training"]["epochs"] / 60
            total += minutes * len(grid["training"]["seeds"])
            print(f"{run['task']} {run['model']:5s} {run['training']:10s} | {epoch:5.2f} | {minutes:5.2f}", flush=True)
    memory = process.memory_info()
    print(f"peak memory of one process: {getattr(memory, 'peak_wset', memory.rss) / 1e9:.2f} GB")
    print(f"all final runs, one at a time: {total / 60:.1f} h at the present load")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["status", "benchmark", "train", "evaluate"])
    parser.add_argument("--dev", action="store_true", help="development seeds 1 and 2, separate folder")
    parser.add_argument("--task", choices=["QA1", "QA2", "QA3"], help="only this task")
    parser.add_argument("--jobs", type=int, default=1, help="runs at the same time")
    parser.add_argument("--threads", type=int, default=1, help="threads per run; keep 1 for all final runs")
    parser.add_argument("--epochs", type=int, help="development and benchmark only")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--verbose", action="store_true", help="print every epoch")
    args = parser.parse_args()

    if args.command == "benchmark":
        return benchmark(args)
    if not args.dev and args.epochs:
        parser.error("--epochs is not allowed for the final runs")
    if not args.dev and args.threads != 1:
        parser.error("the final runs use one thread, so that they can be repeated exactly")
    if not args.dev and args.task and args.command == "evaluate":
        parser.error("final runs are evaluated together")

    from memn2n.experiment import make_runs
    from memn2n.protocol import load_grid

    grid = load_grid()
    runs = make_runs(grid, seeds=DEV_SEEDS if args.dev else None, tasks=[args.task] if args.task else None)
    folder = DEV_DIR if args.dev else FINAL_DIR
    if args.command == "status":
        status(runs, folder)
    elif args.command == "train":
        train(args, runs, folder)
    else:
        evaluate(args, runs, folder)


if __name__ == "__main__":
    main()
