"""Analysis of Lab 09: summary tables, hypotheses and figures.

Written before the final runs. The hypotheses and the rules are those of docs/EXPERIMENT_PROTOCOL.md.
python experiments/lab09/analyze.py                       final results (test set)
python experiments/lab09/analyze.py --folder F --name N   other results, for example development
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

# Conda NumPy and pip PyTorch each bring an OpenMP library. NumPy must start first, or the
# program can crash on Windows. So: one NumPy operation here, and PyTorch only later.
np.linalg.inv(np.eye(2))

ROOT = Path(__file__).resolve().parents[2]
RUN = ["task", "model", "training", "seed"]
DRAWS = 10_000


def cell(sign, task, model, condition, level, training="standard"):
    return sign, task, model, training, condition, level


def total(sign, task, model):
    return [cell(sign, task, model, "distractors", 0), cell(-sign, task, model, "distractors", 20)]


def age(sign, task, model):
    return [cell(sign, task, model, "distractors", 0), cell(-sign, task, model, "age_shift", 20)]


def random_gain(task):
    return [cell(1, task, "3-hop", "distractors", 20, "random_age"), cell(-1, task, "3-hop", "distractors", 20)]


# name: (description, predicted minimum, terms). A comparison is a signed sum of accuracies.
HYPOTHESES = {
    "P": ("content part, 3-hop, QA2, 20 distractors", 0.05,
          [cell(1, "QA2", "3-hop", "age_shift", 20), cell(-1, "QA2", "3-hop", "distractors", 20)]),
    "H1a": ("clean accuracy, 3-hop - 1-hop, QA2", 0.20,
            [cell(1, "QA2", "3-hop", "distractors", 0), cell(-1, "QA2", "1-hop", "distractors", 0)]),
    "H1b": ("clean accuracy, 3-hop - 1-hop, QA3", 0.20,
            [cell(1, "QA3", "3-hop", "distractors", 0), cell(-1, "QA3", "1-hop", "distractors", 0)]),
    "H2a": ("total drop, 3-hop, QA2, 20 distractors", 0.05, total(1, "QA2", "3-hop")),
    "H2b": ("total drop, 3-hop, QA3, 20 distractors", 0.05, total(1, "QA3", "3-hop")),
    "H3": ("age part of 3-hop, QA1 - QA2", 0.10, age(1, "QA1", "3-hop") + age(-1, "QA2", "3-hop")),
    "H4a": ("random-age - standard, 3-hop, QA1, 20 distractors", 0.05, random_gain("QA1")),
    "H4b": ("random-age - standard, 3-hop, QA2, 20 distractors", 0.05, random_gain("QA2")),
    "H4c": ("random-age - standard, 3-hop, QA3, 20 distractors", 0.05, random_gain("QA3")),
    "H5": ("total drop, 2-hop - 3-hop, QA2, 20 distractors", 0.05, total(1, "QA2", "2-hop") + total(-1, "QA2", "3-hop")),
}


def t_two_sided_p(t):
    """Exact two-sided p-value of Student's t with 4 degrees of freedom."""
    x = abs(t) / math.sqrt(4 + t * t)
    return 1 - x * (1 + (1 - x * x) / 2)


T_LIMIT = 2.7764451052  # 97.5% point, 4 degrees of freedom


def holm(p_values):
    """Holm-corrected p-values, same keys."""
    corrected, largest = {}, 0.0
    for rank, name in enumerate(sorted(p_values, key=p_values.get)):
        largest = max(largest, min(1.0, (len(p_values) - rank) * p_values[name]))
        corrected[name] = largest
    return corrected


def story_interval(terms, seeds, correct, stories, draws=DRAWS):
    """Bootstrap over stories. ``correct(cell, seed)`` is a 0/1 array, one value per question."""
    generator = np.random.default_rng(0)
    result = np.zeros(draws)
    for task in dict.fromkeys(term[1] for term in terms):
        names, index = np.unique(stories[task], return_inverse=True)
        value = sum(term[0] * np.mean([correct(term[1:], seed) for seed in seeds], axis=0)
                    for term in terms if term[1] == task)
        sums, sizes = np.bincount(index, weights=value), np.bincount(index)
        for start in range(0, draws, 1000):
            drawn = generator.integers(0, len(names), (min(1000, draws - start), len(names)))
            result[start:start + len(drawn)] += sums[drawn].sum(axis=1) / sizes[drawn].sum(axis=1)
    return np.percentile(result, [2.5, 97.5])


def judge(name, mean, same_direction, seed_low, seed_high, story_low, minimum, p_holm, complete, interpretable):
    if not interpretable:
        return "not interpretable"
    if not complete:
        return "inconclusive"
    significant = name == "P" or p_holm < 0.05
    if mean >= minimum and same_direction and seed_low > 0 and story_low > 0 and significant:
        return "supported"
    return "not supported" if seed_high < minimum else "inconclusive"


def test_hypotheses(results, correct, stories, all_seeds, only_converged=False):
    done = results[results["status"] == "completed"]
    if only_converged:
        done = done[done["converged"].astype(str) == "True"]
    table = done.set_index(["task", "model", "training", "condition", "level", "seed"])["accuracy"]
    clean = done[(done["task"] == "QA2") & (done["model"] == "3-hop") & (done["training"] == "standard")
                 & (done["condition"] == "distractors") & (done["level"] == 0)]["accuracy"].mean()
    rows, p_values = {}, {}
    for name, (description, minimum, terms) in HYPOTHESES.items():
        seeds = [s for s in all_seeds if all((*term[1:], s) in table.index for term in terms)]
        row = {"hypothesis": name, "comparison": description, "predicted_minimum": minimum, "seeds": len(seeds)}
        if seeds:
            values = np.array([sum(term[0] * table[(*term[1:], s)] for term in terms) for s in seeds])
            row.update({"mean": values.mean(), "values": " ".join(f"{v:+.4f}" for v in values)})
            row["story_low"], row["story_high"] = story_interval(terms, seeds, correct, stories)
        if len(seeds) == 5:
            error = values.std(ddof=1) / math.sqrt(5)
            row.update({"sd": values.std(ddof=1), "seed_low": values.mean() - T_LIMIT * error,
                        "seed_high": values.mean() + T_LIMIT * error})
            p_values[name] = t_two_sided_p(values.mean() / error) if error > 0 else float(values.mean() == 0)
            row["p"] = p_values[name]
            row["same_direction"] = bool((values > 0).all())
        rows[name] = row
    corrected = holm({k: v for k, v in p_values.items() if k != "P"})
    for name, row in rows.items():
        row["p_holm"] = corrected.get(name)
        row["verdict"] = judge(name, row.get("mean", 0), row.get("same_direction", False), row.get("seed_low", 0),
                               row.get("seed_high", 0), row.get("story_low", 0), row["predicted_minimum"],
                               row["p_holm"], row["seeds"] == 5, name not in ("P", "H5") or clean >= 0.8)
    return pd.DataFrame(rows.values())


def make_effects(results):
    done = results[(results["status"] == "completed") & (results["model"] != "BoW")]
    wide = done.pivot(index=[*RUN, "level"], columns="condition", values="accuracy").reset_index()
    clean = wide[wide["level"] == 0][[*RUN, "distractors"]].rename(columns={"distractors": "clean"})
    effects = wide[wide["level"] > 0].merge(clean, on=RUN)
    effects["total_drop"] = effects["clean"] - effects["distractors"]
    effects["age_part"] = effects["clean"] - effects["age_shift"]
    effects["content_part"] = effects["age_shift"] - effects["distractors"]
    return effects


def draw(results, effects, history, out, label):
    import matplotlib.pyplot as plt

    from memn2n.figures import MODEL_COLORS, save_figure, set_style

    set_style()
    tasks = [t for t in ("QA1", "QA2", "QA3") if t in set(results["task"])]
    trainings = {"standard": "standard training", "random_age": "random-age training"}
    done = results[results["status"] == "completed"]

    fig, axes = plt.subplots(2, len(tasks), figsize=(3.6 * len(tasks), 6.2), sharex=True, sharey=True, squeeze=False)
    for line, (training, title) in enumerate(trainings.items()):
        for ax, task in zip(axes[line], tasks):
            for number, model in enumerate(MODEL_COLORS):
                for condition, style in (("age_shift", "--"), ("distractors", "-")):
                    part = done[(done["task"] == task) & (done["training"] == training) & (done["model"] == model)
                                & (done["condition"] == condition)]
                    if len(part):
                        mean = part.groupby("level")["accuracy"].mean()
                        ax.plot(mean.index, mean, style, color=MODEL_COLORS[model])
                        if condition == "distractors":
                            ax.scatter(part["level"] + (number - 1.5) * 0.35, part["accuracy"], s=9, alpha=0.6,
                                       color=MODEL_COLORS[model], linewidths=0)
            ax.set_title(f"{task}, {title}")
            ax.set_ylim(0, 1.03)
            ax.set_xticks([0, 5, 10, 20])
        axes[line][0].set_ylabel("Accuracy")
    for ax in axes[1]:
        ax.set_xlabel("Added distractors")
    handles = [plt.Line2D([], [], color=c, label=m) for m, c in MODEL_COLORS.items() if m in set(done["model"])]
    handles += [plt.Line2D([], [], color="#444444", label="distractors"),
                plt.Line2D([], [], color="#444444", linestyle="--", label="age shift only")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(label)
    fig.tight_layout()
    save_figure(fig, "fig09_accuracy", out)
    plt.close(fig)

    part = effects[(effects["level"] == 20)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (training, title) in zip(axes, trainings.items()):
        groups = [(t, m) for t in tasks for m in ("1-hop", "2-hop", "3-hop")
                  if len(part[(part["task"] == t) & (part["model"] == m) & (part["training"] == training)])]
        for x, (task, model) in enumerate(groups):
            values = part[(part["task"] == task) & (part["model"] == model) & (part["training"] == training)]
            for shift, column, color in ((-0.2, "age_part", "#8a8a8a"), (0.2, "content_part", "#0b4a38")):
                ax.bar(x + shift, 100 * values[column].mean(), width=0.36, color=color)
                ax.scatter([x + shift] * len(values), 100 * values[column], s=9, color="white", edgecolors="black",
                           linewidths=0.6, zorder=3)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(range(len(groups)), [f"{t}\n{m}" for t, m in groups])
        ax.grid(axis="x", visible=False)
        ax.set_title(title)
    axes[0].set_ylabel("Points lost with 20 distractors")
    axes[1].legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#8a8a8a", label="age part"),
                            plt.Rectangle((0, 0), 1, 1, color="#0b4a38", label="content part")])
    fig.suptitle(label)
    fig.tight_layout()
    save_figure(fig, "fig09_effects", out)
    plt.close(fig)

    fig, axes = plt.subplots(2, len(tasks), figsize=(3.6 * len(tasks), 5.6), sharex=True, sharey=True, squeeze=False)
    for line, (training, title) in enumerate(trainings.items()):
        for ax, task in zip(axes[line], tasks):
            for model, color in MODEL_COLORS.items():
                runs = history[(history["task"] == task) & (history["training"] == training) & (history["model"] == model)]
                for _, run in runs.groupby("seed"):
                    ax.plot(run["epoch"], run["val_acc"], color=color, linewidth=1, alpha=0.8)
            ax.set_title(f"{task}, {title}")
            ax.set_ylim(0, 1.03)
        axes[line][0].set_ylabel("Clean validation accuracy")
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    fig.legend(handles=handles[:-2], loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Training, one line per run")
    fig.tight_layout()
    save_figure(fig, "fig09_training", out)
    plt.close(fig)


def main():
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ROOT / "experiments/lab09/results_test.csv")
    parser.add_argument("--name", default="lab09_final", help="folder name in outputs/checkpoints and outputs/predictions")
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", type=Path, default=ROOT / "experiments/lab09")
    args = parser.parse_args()

    from memn2n.protocol import load_grid

    results = pd.read_csv(args.results)
    seeds = load_grid()["training"]["seeds"] if args.name == "lab09_final" else sorted(results["seed"].unique())
    folder = ROOT / "outputs/predictions" / args.name / args.split
    stories, cache = {}, {}
    for task in results["task"].unique():
        content = json.loads((ROOT / f"data/distractors/{task}_{args.split}_seed42.json").read_text(encoding="utf-8"))
        stories[task] = np.array([e["source_story"] for e in content["levels"]["0"]])

    def correct(key, seed):
        task, model, training, condition, level = key
        name = f"{task}_{model}_{training}_seed{seed}"
        if (name, condition, level) not in cache:
            with np.load(folder / f"{name}.npz") as arrays:
                cache[name, condition, level] = arrays[f"{condition}_{level}_prediction"] == arrays["answers"]
        return cache[name, condition, level]

    args.out.mkdir(parents=True, exist_ok=True)
    done = results[results["status"] == "completed"]
    summary = done.groupby(["task", "model", "training", "condition", "level"])["accuracy"].agg(
        ["mean", "std", "min", "max", "count"]).reset_index()
    effects = make_effects(results)
    history = []
    for path in sorted((ROOT / "outputs/checkpoints" / args.name).glob("*.pt")):
        if not path.name.endswith(".state.pt"):
            checkpoint = torch.load(path)
            history += [{**checkpoint["run"], **epoch, "selected": epoch["epoch"] == checkpoint["epoch"]}
                        for epoch in checkpoint["history"]]
    history = pd.DataFrame(history)
    per_run = results.drop_duplicates(RUN)[[c for c in [*RUN, "status", "epoch", "clean_train_accuracy", "converged",
                                                         "clean_accuracy_all_questions"] if c in results]]
    tables = {"summary": summary, "effects": effects, "runs": per_run, "training_history": history}
    if len(seeds) == 5:
        tables["hypotheses"] = test_hypotheses(results, correct, stories, seeds)
        tables["hypotheses_converged_only"] = test_hypotheses(results, correct, stories, seeds, only_converged=True)
        print(tables["hypotheses"].drop(columns=["values"]).to_string(index=False))
    for name, table in tables.items():
        table.to_csv(args.out / f"{name}.csv", index=False)
    label = "Test set, mean of 5 seeds; points: each seed" if args.name == "lab09_final" else "DEVELOPMENT, not a result"
    draw(results, effects, history, args.out / "figures", label)


if __name__ == "__main__":
    main()
