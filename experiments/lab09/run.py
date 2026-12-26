"""Command line of the Lab 09 runs. See experiments/lab09/README.md.

status     what is done, interrupted or waiting. Trains nothing.
benchmark  a few epochs per kind of run with a development seed: time and memory.
train      train or continue the runs. Refused for the final seeds before the freeze.
evaluate   evaluate the completed runs on validation or test. Test: frozen protocol, all runs done, once.
"""
import argparse
import csv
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
    from memn2n.experiment import train_run

    log = (lambda text: print(text, flush=True)) if verbose else None
    return train_run(run, folder, num_epochs=epochs, commit=commit, log=log)


def train(args, runs, folder):
    from memn2n.experiment import run_name
    from memn2n.protocol import check_run_allowed

    for run in runs:
        check_run_allowed(run)
    commit = git_commit(final=not args.dev)
    guard = lock(folder)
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
    for task in tasks:
        data = load_task(task)
        examples = data["val_examples"] if args.split == "validation" else load_test_examples(task)
        evaluations[task] = build_evaluation(task, examples, data["word2id"])
        print(task, "| questions", evaluations[task]["questions"], f"| coverage {evaluations[task]['coverage']:.1%}")
    rows = []
    for task in tasks:
        for run, state in zip(runs, states):
            if run["task"] == task:
                rows += evaluate_run(run, folder, evaluations[task]) if state == "completed" else [{**run, "status": state}]
    fields = list(max(rows, key=len))
    with open(out, "x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        writer.writerows(rows)
    print("saved:", out)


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
