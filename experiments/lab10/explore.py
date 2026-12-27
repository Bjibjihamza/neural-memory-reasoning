"""Lab 10 pilot: why do changed sentence ages hurt? EXPLORATORY, validation data only.

This file contains a solution of the Lab 10 exercises. Solve the notebook first.

It reads the final checkpoints of Lab 09 and never changes them. No training.
python experiments/lab10/explore.py       writes the tables and figures of experiments/lab10/pilot/
"""
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

np.linalg.inv(np.eye(2))  # NumPy must start before PyTorch, see experiments/lab09/analyze.py

import torch  # noqa: E402

from memn2n.data import PAD_ID, load_train_val  # noqa: E402
from memn2n.distractors import keep_memory, question_target  # noqa: E402
from memn2n.experiment import build_evaluation, load_task, make_model, model_config, run_name  # noqa: E402
from memn2n.protocol import load_grid  # noqa: E402
from memn2n.world import parse_sentence  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FINAL_DIR = ROOT / "outputs/checkpoints/lab09_final"
SEEDS = [42, 43, 44, 45, 46]
TASKS = ["QA1", "QA2", "QA3"]
TRAININGS = ["standard", "random_age"]
KINDS = ["anchor", "other support", "same object", "same person, move", "other"]


def load_final_model(task, model, training, seed):
    run = {"task": task, "model": model, "training": training, "seed": seed}
    checkpoint = torch.load(FINAL_DIR / f"{run_name(run)}.pt")
    network = make_model(run, len(checkpoint["word2id"]), model_config(model, load_grid()))
    network.load_state_dict(checkpoint["model_state"])
    return network.eval()


def trace(model, stories, questions, ages, value_ages=None):
    """Forward pass that keeps the question vector of each hop.

    ``ages`` (batch, slots) are used by T_A; ``value_ages`` by T_C, the same ages if None.
    Return logits, attention (batch, hops, slots), question vectors (batch, hops, d).
    """
    value_ages = ages if value_ages is None else value_ages
    valid = (stories != PAD_ID).any(dim=-1)
    with torch.no_grad():
        m = model.A(stories).sum(dim=2) + model.T_A(ages)
        c = model.C(stories).sum(dim=2) + model.T_C(value_ages)
        u = model.B(questions).sum(dim=1)
        vectors, attention = [], []
        for _ in range(model.num_hops):
            vectors.append(u)
            scores = (u.unsqueeze(1) * m).sum(dim=-1).masked_fill(~valid, float("-inf"))
            p = torch.softmax(scores, dim=1)
            u = model.H(u) + (p.unsqueeze(-1) * c).sum(dim=1)
            attention.append(p)
        return model.W(u), torch.stack(attention, dim=1), torch.stack(vectors, dim=1)


def supporting_slots(example):
    """(slot of the anchor, slots of the other supporting facts).

    The anchor is the supporting fact about the object (take or drop). QA1 has only one fact.
    """
    slots = [example["context_ids"].index(i) for i in example["supporting_ids"]]
    objects = [s for s in slots if parse_sentence(example["context"][s])["action"] != "move"]
    anchor = objects[0] if objects else slots[0]
    assert len(objects) <= 1 and (objects or len(slots) == 1)
    return anchor, [s for s in slots if s != anchor]


def role_ages(examples):
    """Age of the anchor and of the other facts, one row per fact."""
    rows = []
    for example in examples:
        anchor, others = supporting_slots(example)
        last = len(example["context"]) - 1
        rows.append(("anchor", last - anchor))
        rows += [("other support", last - s) for s in others]
    return pd.DataFrame(rows, columns=["role", "age"])


def sentence_kinds(example):
    """One of KINDS for each sentence."""
    anchor, others = supporting_slots(example)
    facts = [parse_sentence(s) for s in example["context"]]
    target, person = question_target(example["question"]), facts[anchor]["person"]
    kinds = []
    for slot, fact in enumerate(facts):
        if slot == anchor:
            kinds.append("anchor")
        elif slot in others:
            kinds.append("other support")
        elif fact["action"] != "move" and fact["thing"] == target:
            kinds.append("same object")
        elif fact["action"] == "move" and fact["person"] == person:
            kinds.append("same person, move")
        else:
            kinds.append("other")
    return kinds


def prepare(task):
    """Validation questions, normal and shifted ages, slot of the anchor."""
    data = load_task(task)
    evaluation = build_evaluation(task, data["val_examples"], data["word2id"])
    memories = [keep_memory(v[0], 0) for v in evaluation["versions"]]
    stories, questions, answers = evaluation["clean"]
    return {"stories": stories, "questions": questions, "answers": answers, "ages": evaluation["ages"],
            "longer": evaluation["longer"], "memories": memories, "versions": evaluation["versions"],
            "anchor": torch.tensor([supporting_slots(m)[0] for m in memories]),
            "words": {i: w for w, i in data["word2id"].items()}}


def is_correct(model, data, ages, value_ages=None):
    return trace(model, data["stories"], data["questions"], ages, value_ages)[0].argmax(dim=-1) == data["answers"]


def move_ages(data, amount, where="all"):
    """Add ``amount`` to normal ages. Order never changes.

    "all": every sentence. "after": a gap just after the anchor, so the anchor and older sentences
    move. "before": the same gap just before the anchor, so only older sentences move.
    """
    slots, anchor = torch.arange(data["stories"].shape[1]), data["anchor"].unsqueeze(1)
    moved = {"all": slots >= 0, "after": slots <= anchor, "before": slots < anchor}[where]
    valid = (data["stories"] != PAD_ID).any(dim=-1)
    return torch.where(valid, data["ages"][0] + amount * moved, 0).clamp(max=69)


def recency_curve(model, data):
    """(hops, ages): average over questions of u . T_A[age], on clean stories."""
    vectors = trace(model, data["stories"], data["questions"], data["ages"][0])[2]
    return (vectors.mean(dim=0) @ model.T_A.weight.T).detach().numpy()


def attention_by_kind(attention, kinds):
    """(hops, kinds): average attention mass on each kind of sentence."""
    mass = np.zeros((attention.shape[1], len(KINDS)))
    names = np.full((len(kinds), attention.shape[2]), "", dtype=object)
    for line, story in enumerate(kinds):
        names[line, :len(story)] = story
    for column, kind in enumerate(KINDS):
        mass[:, column] = (attention.numpy() * (names == kind)[:, None]).sum(axis=2).mean(axis=0)
    return mass


def error_type(prediction, example):
    facts = [parse_sentence(s) for s in example["context"]]
    person = facts[supporting_slots(example)[0]]["person"]
    moves = [f for f in facts if f["action"] == "move"]
    if prediction in {f["thing"] for f in moves if f["person"] == person}:
        return "another place of the same person"
    if prediction in {f["thing"] for f in moves}:
        return "place of another person"
    return "not a place of the story"


def study():
    tables = {name: [] for name in ("role_ages", "interventions", "attention", "recency", "errors")}
    for task in TASKS:
        data = prepare(task)
        for source, examples in (("training, clean", load_train_val(task)[0]),
                                 ("validation, clean", [v[0] for v in data["versions"]]),
                                 ("validation, 20 distractors", [v[20] for v in data["versions"]])):
            for role, group in role_ages(examples).groupby("role")["age"]:
                tables["role_ages"].append({"task": task, "source": source, "role": role, "facts": len(group),
                                            "median": group.median(), "p99": group.quantile(0.99), "max": group.max(),
                                            "share_above_4": (group > 4).mean()})
        clean, shifted = data["ages"][0], data["ages"][20]
        far = shifted[torch.arange(len(clean)), data["anchor"]] > 4
        kinds = [sentence_kinds(m) for m in data["memories"]]
        for training in TRAININGS:
            for seed in SEEDS:
                model = load_final_model(task, "3-hop", training, seed)
                run = {"task": task, "training": training, "seed": seed}

                def add(name, correct):
                    tables["interventions"].append({**run, "intervention": name, "questions": len(correct),
                                                    "accuracy": correct.double().mean().item()})

                add("clean", is_correct(model, data, clean))
                correct = is_correct(model, data, shifted)
                add("age shift 20", correct)
                add("age shift 20, anchor age 0-4", correct[~far])
                add("age shift 20, anchor age 5+", correct[far])
                add("age shift 20, T_A only", is_correct(model, data, shifted, clean))
                add("age shift 20, T_C only", is_correct(model, data, clean, shifted))
                for amount in (1, 2, 3, 5, 10):
                    for where in ("all", "after", "before"):
                        add(f"+{amount} {where}", is_correct(model, data, move_ages(data, amount, where)))
                for condition, ages in (("clean", clean), ("age shift 20", shifted)):
                    logits, attention, _ = trace(model, data["stories"], data["questions"], ages)
                    for hop, line in enumerate(attention_by_kind(attention, kinds), 1):
                        tables["attention"].append({**run, "condition": condition, "hop": hop, **dict(zip(KINDS, line))})
                    predicted = logits.argmax(dim=-1)
                    wrong = (predicted != data["answers"]).nonzero().flatten().tolist()
                    found = Counter(error_type(data["words"][int(predicted[i])], data["versions"][i][0]) for i in wrong)
                    tables["errors"] += [{**run, "condition": condition, "type": t, "count": n} for t, n in found.items()]
                for hop, line in enumerate(recency_curve(model, data), 1):
                    tables["recency"] += [{**run, "hop": hop, "age": age, "score": s} for age, s in enumerate(line)]
    return {name: pd.DataFrame(rows) for name, rows in tables.items()}


def draw(tables, out):
    import matplotlib.pyplot as plt

    from memn2n.figures import save_figure, set_style

    set_style()
    colors = {"standard": "#4a3aa7", "random_age": "#a79bea"}
    labels = {"standard": "standard training", "random_age": "random-age training"}
    note = "EXPLORATORY, validation data, 3-hop. Thin lines and points: each of the 5 seeds"

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharex=True)
    part = tables["recency"][tables["recency"]["task"] == "QA2"]
    for hop, ax in enumerate(axes, 1):
        ax.axvspan(-0.5, 4.5, color="#e9e9e9", zorder=0)
        for training in TRAININGS:
            lines = part[(part["hop"] == hop) & (part["training"] == training)].pivot(index="age", columns="seed", values="score")
            ax.plot(lines.index[:31], lines[:31], color=colors[training], linewidth=0.7, alpha=0.5)
            ax.plot(lines.index[:31], lines.mean(axis=1)[:31], color=colors[training], label=labels[training])
        ax.set_title(f"hop {hop}")
        ax.set_xlabel("Sentence age")
    axes[0].set_ylabel("Attention score due to age")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle("QA2. Gray: ages of the object fact in training (0 to 4)\n" + note, fontsize=10)
    fig.tight_layout()
    save_figure(fig, "fig10_pilot_recency", out)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    table = tables["interventions"]
    for ax, task in zip(axes, TASKS):
        for training in TRAININGS:
            for where, style in (("after", "-"), ("before", "--")):
                names = ["clean"] + [f"+{k} {where}" for k in (1, 2, 3, 5, 10)]
                lines = table[(table["task"] == task) & (table["training"] == training)].pivot(
                    index="intervention", columns="seed", values="accuracy").loc[names]
                x = [0, 1, 2, 3, 5, 10]
                ax.plot(x, lines.mean(axis=1), style, color=colors[training])
                ax.scatter(np.repeat(x, 5), lines.to_numpy().flatten(), s=8, color=colors[training], alpha=0.6, linewidths=0)
        ax.set_title(task)
        ax.set_ylim(0, 1.03)
        ax.set_xlabel("Empty ages added")
    axes[0].set_ylabel("Accuracy")
    handles = [plt.Line2D([], [], color=colors[t], label=labels[t]) for t in TRAININGS]
    handles += [plt.Line2D([], [], color="#444444", label="gap just after the object fact"),
                plt.Line2D([], [], color="#444444", linestyle="--", label="same gap just before it")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle(note, fontsize=10)
    fig.tight_layout()
    save_figure(fig, "fig10_pilot_gap", out)
    plt.close(fig)


if __name__ == "__main__":
    torch.set_num_threads(2)
    folder = ROOT / "experiments/lab10/pilot"
    folder.mkdir(parents=True, exist_ok=True)
    results = study()
    for name, table in results.items():
        table.to_csv(folder / f"{name}.csv", index=False)
    draw(results, folder)
