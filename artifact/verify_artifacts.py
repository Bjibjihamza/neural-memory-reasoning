"""Verify the reproducibility package. Run it from the main folder of the code (Git clone or code.zip).

python artifact/verify_artifacts.py extract FOLDER    check the archives of FOLDER against SHA256SUMS.txt and unpack them here
python artifact/verify_artifacts.py files             level 0: every unpacked file has its published checksum
python artifact/verify_artifacts.py numbers           level 1: recompute the numbers of the paper from the predictions
python artifact/verify_artifacts.py evaluate          level 2: evaluate the 100 models again; needs bAbI, see README.md
        --draws 101 102 | all | none    new distractor draws to evaluate again (default: 101)
        --questions 201 | all | none    random question sets to evaluate again (default: 201)
        --threads 2

Every command ends with PASS or FAIL, and the exit code is 1 after FAIL. No published file is changed; level 1 writes only
reports/paper/checks/statistics_check.csv, which is made by the check itself.
"""
import argparse
import csv
import hashlib
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = ["predictions_core.zip", "stories.zip", "checkpoints.zip", "predictions_attention.zip"]
problems = []


def say(good, text):
    print("ok   " if good else "WRONG", text, flush=True)
    if not good:
        problems.append(text)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def contents():
    """{path: {archive: checksum}}. The prediction files of 100 runs exist with and without attention."""
    result = defaultdict(dict)
    with open(ROOT / "artifact/CONTENTS.csv", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            result[row["path"]][row["archive"]] = row["sha256"]
    return result


def extract(folder):
    folder, known = Path(folder), contents()
    sums = dict(reversed(line.split(maxsplit=1)) for line in (folder / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines())
    for name in ARCHIVES:
        if not (folder / name).exists():
            print("     ", name, "is not in the folder (only predictions_core.zip and stories.zip are needed for level 1)")
            continue
        if sha(folder / name) != sums.get(name):
            say(False, f"{name}: checksum")
            continue
        with zipfile.ZipFile(folder / name) as archive:
            listed = {path for path, versions in known.items() if name in versions}
            if set(archive.namelist()) != listed:
                say(False, f"{name}: other files than in CONTENTS.csv")
                continue
            new = kept = 0
            for path in archive.namelist():
                target = ROOT / path
                present = sha(target) if target.exists() else None
                if present is not None and present in (known[path][name], known[path].get("predictions_attention.zip")):
                    kept += 1  # the same file, or the complete one with attention
                elif present is not None and present not in known[path].values():
                    say(False, f"{path} exists and is different; it was not replaced")
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(archive.read(path))
                    new += 1
        say(True, f"{name}: checksum correct, {new} files unpacked, {kept} already here")


def files():
    known, count = contents(), defaultdict(int)
    for path, versions in known.items():
        if not (ROOT / path).exists():
            count["missing"] += 1
        else:
            present = sha(ROOT / path)
            found = [archive for archive, checksum in versions.items() if checksum == present]
            count[found[0] if found else "wrong"] += 1
            if not found:
                say(False, f"{path}: checksum")
    say(count["missing"] < len(known), f"unpacked files, by archive: {dict(count)}")
    recorded = {}  # lists written directly after the experiments
    for file, start in (("experiments/lab09/outputs_sha256.txt", ""), ("experiments/lab12_followup/outputs_sha256.txt", "outputs/")):
        for line in (ROOT / file).read_text(encoding="utf-8").splitlines():
            checksum, path = line.split(maxsplit=1)
            recorded[start + path.lstrip("*")] = checksum
    published = [p for p in known if p != "data/distractors/SOURCE.txt"]
    original = [p for p in published if recorded.get(p) == known[p].get("predictions_attention.zip", next(iter(known[p].values())))]
    say(len(original) == len(published), f"{len(original)} of {len(published)} published files equal the lists written after the experiments")


def numbers():
    for name, success in (("raw_check.py", "wrong: none"), ("followup_check.py", "wrong: none"), ("statistics_check.py", "wrong: none")):
        start = time.perf_counter()
        run = subprocess.run([sys.executable, str(ROOT / "reports/paper/checks" / name)], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        lines = [line for line in run.stdout.splitlines() if "wrong:" in line]
        say(run.returncode == 0 and len(lines) == 1 and success in lines[0],
            f"{name}: {lines[0] if lines else run.stderr[-500:]} ({time.perf_counter() - start:.0f} s)")
        for line in run.stdout.splitlines():
            if line.startswith("not checked"):
                print("     ", line)


def evaluate(args):
    import json

    import numpy as np

    np.linalg.inv(np.eye(2))  # NumPy before PyTorch, see experiments/lab09/analyze.py
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments/lab12_followup")]
    from memn2n.data import ARCHIVE_PATH

    expected = "84f5296ab9a1ad0dc9464e08c491d65cd08830fca3acae9ab86f75e0fb81573c"
    if not Path(ARCHIVE_PATH).exists() or sha(ARCHIVE_PATH) != expected:
        sys.exit(f"Put the official bAbI archive (link in artifact/README.md) at {Path(ARCHIVE_PATH).relative_to(ROOT)}.")
    import followup
    import pandas as pd
    import torch
    from memn2n import experiment
    from memn2n.protocol import load_grid, load_test_examples

    torch.set_num_threads(args.threads)
    total = {"values": 0, "different": 0}

    def compare(new, old, text):
        """Predictions must be the same. A few differences are accepted, because another processor rounds differently."""
        values = sum(v.size for v in new)
        different = sum(int((a != b).sum()) for a, b in zip(new, old))
        total["values"], total["different"] = total["values"] + values, total["different"] + different
        say(different <= 0.001 * values, f"{text}: {values:,} predictions, {different} different")

    published = pd.concat([pd.read_csv(ROOT / "experiments/lab09/results_test.csv"), pd.read_csv(ROOT / "experiments/lab12_followup/results_original_rn.csv")])
    published = published.set_index(["task", "model", "training", "seed", "condition", "level"])
    runs = [(r, followup.LAB09_MODELS, followup.LAB09_PREDICTIONS) for r in experiment.make_runs(load_grid())]
    runs += [(r, followup.NEW_MODELS, followup.PREDICTIONS / "original_rn") for r in followup.RN_RUNS]
    accuracy = probability = attention = 0.0
    identical = with_attention = 0
    with tempfile.TemporaryDirectory() as folder:
        for task in followup.TASKS:
            data = experiment.load_task(task)
            evaluation = experiment.build_evaluation(task, load_test_examples(task), data["word2id"])
            stories = json.loads((ROOT / f"data/distractors/{task}_test_seed42.json").read_text(encoding="utf-8"))["levels"]
            again = json.loads(json.dumps({level: [v[level] for v in evaluation["versions"]] for level in evaluation["versions"][0]}))
            say(again == stories, f"{task}: the {len(evaluation['versions'])} test stories, built again, equal the published stories")
            new, old = [], []
            for run, models, predictions in (r for r in runs if r[0]["task"] == task):
                name = f"{experiment.run_name(run)}.npz"
                for row in experiment.evaluate_run(run, models, evaluation, data=data, predictions_folder=folder):
                    accuracy = max(accuracy, abs(row["accuracy"] - published.loc[tuple(row[k] for k in published.index.names), "accuracy"]))
                with np.load(Path(folder) / name) as a, np.load(predictions / name) as b:
                    for key in b.files:
                        if key.endswith("_prediction") or key == "answers":
                            new.append(a[key]), old.append(b[key])
                        elif key.endswith("_probability"):
                            probability = max(probability, float(np.abs(a[key] - b[key]).max()))
                        else:
                            attention = max(attention, float(np.abs(a[key] - b[key]).max()))
                    with_attention += any(k.endswith("_attention") for k in b.files)
                identical += sha(Path(folder) / name) == sha(predictions / name)
                if run["training"] == "original_rn":  # same first weights and same order of the questions as its no-RN twin
                    followup.check_pairing(run, torch.load(models / f"{experiment.run_name(run)}.pt", weights_only=True), data)
            compare(new, old, f"{task}: {len(new) and sum(r[0]['task'] == task for r in runs)} models, first distractor draw")
    say(accuracy <= 0.005, f"largest difference of an accuracy: {accuracy:.4f}")
    say(probability < 0.01, f"largest difference of a probability: {probability:.1e}")
    if with_attention:
        say(attention < 0.01, f"largest difference of an attention weight: {attention:.1e} ({with_attention} files with attention)")
    print(f"      files identical byte for byte: {identical} of {len(runs)} (only possible with predictions_attention.zip and the same system)")
    print("      the 15 original-RN runs are paired with their no-RN runs")

    def chosen(values, everything):
        return [] if values == ["none"] else everything if values == ["all"] else [int(v) for v in values]

    draws, sets = chosen(args.draws, followup.DRAW_SEEDS), chosen(args.questions, followup.QUESTION_SEEDS)
    models = followup.load_models(with_new=True) if draws or sets else {}
    for seed in draws:
        start = time.perf_counter()
        arrays, digest = followup.one_draw(seed, models)
        with np.load(followup.PREDICTIONS / f"draw{seed}.npz") as saved:
            say(str(saved["sha256"]) == digest, f"draw {seed}: the distractor stories, built again, have the published checksum")
            say(set(arrays) == set(saved.files) - {"sha256"}, f"draw {seed}: same list of results")
            compare(list(arrays.values()), [saved[k] for k in arrays], f"draw {seed}, {time.perf_counter() - start:.0f} s")
    for seed in sets:
        new, old = [], []
        with np.load(followup.PREDICTIONS / f"questions{seed}.npz") as saved:
            for task in followup.TASKS:
                word2id, examples = experiment.load_task(task)["word2id"], followup.random_questions(task, seed)
                tensors = followup.encode_examples(examples, word2id, followup.MEMORY_LIMIT, keep_recent=True).tensors
                original = followup.encode_examples(load_test_examples(task), word2id, followup.MEMORY_LIMIT, keep_recent=True).tensors
                new.append(np.array([word2id[e["new_answer"]] if e["new_answer"] else -1 for e in examples])), old.append(saved[f"{task}|new"])
                for name, model in models[task]:
                    new.append(experiment.predict(model, tensors)[0].numpy()), old.append(saved[f"{name}|random"])
                    new.append(experiment.predict(model, original)[0].numpy()), old.append(saved[f"{name}|original"])
        compare(new, old, f"random questions {seed}")
    print(f"      in total {total['values']:,} predictions, {total['different']} different")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("extract", "files", "numbers", "evaluate"))
    parser.add_argument("folder", nargs="?", default=ROOT / "outputs/artifact")
    parser.add_argument("--draws", nargs="+", default=["101"])
    parser.add_argument("--questions", nargs="+", default=["201"])
    parser.add_argument("--threads", type=int, default=2)
    arguments = parser.parse_args()
    if arguments.command == "extract":
        extract(arguments.folder)
    elif arguments.command == "files":
        files()
    elif arguments.command == "numbers":
        numbers()
    else:
        evaluate(arguments)
    print("FAIL" if problems else "PASS")
    sys.exit(bool(problems))
