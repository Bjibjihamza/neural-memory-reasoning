"""Inventory and print proofs from one list: python reports/paper/figures/make_proof.py

Writes FIGURES.md, proof_color.pdf and proof_gray.pdf (A4, figures at 100 %). Needs pdflatex.
Captions are read from ../floats/, the files that the paper uses. Edit them there, not in FIGURES.md.
"""
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
# file, columns, place, status, data
FIGURES = [
    ("fig01_age_only_control", 1, "Section 1", "Method", "Generated story, saved in `data/control_example.json`"),
    ("fig02_architecture", 2, "Section 3", "Method", "None; equations checked against `src/memn2n/model.py`"),
    ("fig03_pipeline", 2, "Section 5", "Method", "Git history, `docs/EXPERIMENT_PROTOCOL.md`"),
    ("fig04_hypotheses", 2, "Section 6", "Confirmatory", "`lab09/hypotheses.csv`"),
    ("fig05_primary", 1, "Section 6", "Confirmatory (frozen) and post-hoc", "`lab11/results/three_hop_parts_by_seed.csv`, `posthoc_P_three_intervals.csv`, `posthoc_P_without_one_seed.csv`"),
    ("fig06_accuracy", 2, "Section 7", "Exploratory", "`lab09/results_test.csv`, `lab09/runs.csv` (learning criterion)"),
    ("fig07_contrasts", 2, "Section 7", "Exploratory; contains P (confirmatory)", "`lab09/effects.csv`"),
    ("fig08_mitigation", 1, "Section 7", "Confirmatory (b: H4a--c); exploratory (a)", "`lab09/results_test.csv`"),
    ("fig09_anchor_ages", 2, "Section 8", "Post-hoc", "(a--c) ages counted in the stories, `data/anchor_ages.csv`; (d) `lab10/results/posthoc_test_accuracy_by_anchor_age_qa2.csv`"),
    ("fig10_gap", 2, "Section 8", "Post-hoc", "`lab10/results/posthoc_test_interventions.csv`"),
    ("fig11_recency", 2, "Section 8", "Post-hoc", "`lab10/results/recency_curves.csv`"),
    ("fig12_attention", 2, "Section 8", "Post-hoc", "(a, b) `data/attention_examples.json`; (c) `lab10/results/attention_by_kind.csv`"),
    ("fig13_original_rn", 2, "Section 9", "Follow-up (rules fixed before running), next to Lab 09 values", "`lab12_followup/results_original_rn.csv`, `lab09/results_test.csv`"),
    ("fig14_draws", 2, "Section 9", "Follow-up (rules fixed before running)", "`lab12_followup/draws.csv`, `draws_each.csv`"),
    ("fig15_questions", 2, "Section 9", "Follow-up (rules fixed before running)", "`lab12_followup/questions_each_seed.csv`"),
    ("fig16_anchor_followup", 2, "Section 9", "Post-hoc, unplanned", "`lab12_followup/unplanned_by_anchor_age.csv`"),
    ("figA1_training", 2, "Appendix", "Method", "`lab09/training_history.csv`"),
    ("figA2_word_order", 1, "Appendix", "Method", "None; constructed example"),
    ("figA3_data", 2, "Appendix", "Method", "`data/story_statistics.csv`; (b) equals `diagnostics/lab08/lab08_distractor_statistics.csv`"),
    ("figA4_recency_all", 2, "Appendix", "Post-hoc", "`lab10/results/recency_curves.csv`"),
    ("figA5_gap_validation", 2, "Appendix", "Post-hoc", "`lab10/results/interventions.csv`"),
    ("figA6_attention_success", 2, "Appendix", "Post-hoc", "(a, b) `data/attention_examples.json`; (c) `lab10/results/retrieval_qa2.csv`"),
    ("figA7_development", 2, "Appendix", "Development", "`diagnostics/results/convergence.csv`"),
    ("figA8_errors", 2, "Appendix", "Post-hoc", "`lab10/results/errors.csv`, `known_or_new_anchor_age.csv`"),
]

HEAD = r"""\documentclass[11pt,a4paper,twocolumn]{article}
\usepackage[T1]{fontenc}\usepackage{newtxtext,newtxmath}\usepackage{graphicx}
\usepackage[a4paper,margin=2.5cm,columnsep=0.6cm]{geometry}
\usepackage[font=small,labelfont=bf]{caption}
\setcounter{topnumber}{9}\setcounter{dbltopnumber}{9}\setcounter{totalnumber}{9}
\renewcommand{\topfraction}{1}\renewcommand{\dbltopfraction}{1}\renewcommand{\textfraction}{0}
\renewcommand{\floatpagefraction}{0.7}\renewcommand{\dblfloatpagefraction}{0.6}
\begin{document}
\noindent\textbf{%s proof.} All figures at their final size: print at 100\,\%%. Captions are drafts. Text of the paper is 11\,pt, like this line.
"""


def caption_of(name):
    """Caption of a float, with the commands of the paper replaced by plain LaTeX."""
    text = (HERE.parent / "floats" / f"{name}.tex").read_text(encoding="utf-8")
    text = " ".join(re.search(r"\\caption\{(.*)\}\n\s*\\label", text, re.S)[1].split())
    text = re.sub(r"\\cref\{fig:(\w+)\}", lambda m: "Figure~" + NUMBERS[m[1]], text)
    text = re.sub(r"\\hop\{(\d)\}", r"\1-hop", text)
    text = re.sub(r"\\QA\{(\d)\}", r"QA\1", text)
    for command, plain in ((r"\evidence", r"\textit"), (r"\citet{sukhbaatar2015end}", r"Sukhbaatar et al.\ (2015)"), (r"\noRN", "no-RN"), (r"\origRN", "original RN"), (r"\extRN", "extended-RN"),
                           (r"\memnn", "MemN2N"), (r"\BoW", "BoW classifier"), (r"\budget", "N"), (r"\age", r"\tau"), (r"\pp", "~pp")):
        text = text.replace(command + "{}", plain).replace(command, plain)
    return text


def folder(name):
    return "appendix" if name.startswith("figA") else "main"


def write_proof(kind):
    body = [HEAD % {"color": "Color", "gray": "Grayscale"}[kind]]
    appendix = False
    for name, columns, *_ in FIGURES:
        caption = caption_of(name)
        if name.startswith("figA") and not appendix:
            appendix = True
            body.append(r"\clearpage\setcounter{figure}{0}\renewcommand{\thefigure}{A\arabic{figure}}")
        env = "figure*" if columns == 2 else "figure"
        path = f"{folder(name)}/{name}" + (".pdf" if kind == "color" else "_gray.png")
        width = "" if kind == "color" else f"[width={160 if columns == 2 else 77}mm]"
        body.append(rf"\begin{{{env}}}[tp]\centering\includegraphics{width}{{{path}}}\caption{{{caption}}}\end{{{env}}}")
    body.append(r"\clearpage\end{document}")
    tex = HERE / f"proof_{kind}.tex"
    tex.write_text("\n".join(body), encoding="utf-8")
    for _ in range(2):
        run = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name], cwd=HERE, capture_output=True, text=True, stdin=subprocess.DEVNULL, errors="replace")
    print(*[line for line in run.stdout.splitlines() if line.startswith("!") or "Output written" in line or "Overfull" in line], sep="\n")
    for suffix in (".aux", ".log", ".tex"):
        tex.with_suffix(suffix).unlink(missing_ok=True)


def markdown(text):
    text = re.sub(r"\\(?:textit|emph)\{([^}]*)\}", r"*\1*", text)
    for a, b in ((r"(a--c)", "(a–c)"), (r"(b--g)", "(b–g)"), ("{,}", ","), (r"\%", "%"), (r"et al.\ ", "et al. "), ("~", " "), (r",\,", ", "), (r"\ ", " ")):
        text = text.replace(a, b)
    return text


def write_inventory():
    lines = ["# Figures of the paper", "",
             "**Status: Figures 1 to 12 and A1 to A8 approved by the team on 2026-12-27. Figure 3 (Lab 12 added) and Figures 13 to 16 (follow-up) are waiting for review.** Written by `make_proof.py`. Captions are edited in [`../floats/`](../floats/), the files that the paper uses.", "",
             "- **Rules of the look:** [DESIGN_SYSTEM.md](DESIGN_SYSTEM.md). **Print proofs, 100% size:** [color](proof_color.pdf), [grayscale](proof_gray.pdf).",
             "- Each figure exists as PDF, SVG, `_preview.png` and `_gray.png`. Data paths start at `experiments/`, or at this folder for `data/`.",
             "- Drawing trains no model and changes no result file. The old figures of the labs are still in place.", "",
             "## Overview", "", "| Fig. | File | Width | Place | Status | Data |", "|---|---|---|---|---|---|"]
    for name, columns, place, status, data in FIGURES:
        lines.append(f"| {label(name)} | [{name.split('_', 1)[1]}]({folder(name)}/{name}.pdf) | {columns} col. | {place} | {status.replace('--', '–')} | {data.replace('--', '–')} |")
    lines += ["", "## What covers which lab", "", "| Labs | Figures |", "|---|---|",
              "| 01–02 data, vocabulary | A3 (story length) |", "| 03–05 embeddings, attention, MemN2N | 2 |", "| 06 training loop | A1 |",
              "| 07 baselines, and the development that followed | A2, A7 |", "| 08 distractors and age-only control | 1, A3 |",
              "| 09 final runs | 4, 6, 7, 8, A1 |", "| 10 mechanism | 9, 10, 11, 12, A4, A5, A6, A8 |", "| 11 statistics | 4, 5 |", "| 12 follow-up experiments | 13, 14, 15, 16 |", "| all | 3 |", "",
              "## Differences with the approved plan", "",
              "- **Fig. 8 is new:** extended-RN has its own figure, one column wide. The old Figs. 8 to 11 became 9 to 12. The main text has 12 figures instead of 11.",
              "- **Fig. 1** shows the three versions as columns of ages beside one story.",
              "- **Figs. A7 and A8 are new.** A7 shows part of the convergence study (Table A6). A8 shows results that the text of Section 8 needs.",
              "- **Fig. 9 (a–c) uses the test questions,** like (d). Older than age 4: 62%, 54% and 37%. The validation values in Lab 10 are 62%, 54% and 35%.",
              "- `PAPER_PLAN.md` has the new numbers. Fig. 11 may move to the appendix if space becomes an issue.", "",
              "**Not drawn, on purpose:** the test with only `T_A` or only `T_C` changed (invalid), all pilots and one-seed figures, and the figures of old settings.", "",
              "## How to build", "", "| Command | Does |", "|---|---|",
              "| `python fig_data.py` | writes `data/`; needs the dataset and one checkpoint; already done |", "| `python make_figures.py` | draws all figures from saved tables |",
              "| `python check_figures.py` | compares 395 drawn numbers with the raw test results, and 221 of Figs. 13 to 15 with the raw predictions of Lab 12; looks for cut or overlapping text |",
              "| `python check_files.py` | checks size, fonts and vector content of the files |", "| `python make_proof.py` | writes this file and the proofs |", "", "## Draft captions", ""]
    for name, *_ in FIGURES:
        lines += [f"**Figure {label(name)}.** {markdown(caption_of(name))}", ""]
    (HERE / "FIGURES.md").write_text("\n".join(lines), encoding="utf-8")


def label(name):
    number = name.split("_")[0][3:]
    return number if number.startswith("A") else str(int(number))


NUMBERS = {re.search(r"\\label\{fig:(\w+)\}", (HERE.parent / "floats" / f"{name}.tex").read_text(encoding="utf-8"))[1]: label(name) for name, *_ in FIGURES}

if __name__ == "__main__":
    write_inventory()
    for kind in ("color", "gray"):
        write_proof(kind)
