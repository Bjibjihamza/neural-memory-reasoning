"""Inventory and print proofs from one list: python reports/paper/figures/make_proof.py

Writes FIGURES.md, proof_color.pdf and proof_gray.pdf (A4, figures at 100 %). Needs pdflatex.
Captions are drafts in LaTeX. Edit them here, not in FIGURES.md.
"""
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOT_CAUSAL = r"The two contrasts add up to the total loss by construction and are not independent causal effects."
SAME_MODELS = r"Chosen after the test results, with the same trained models."

# file, columns, planned place, status, data, draft caption
FIGURES = [
    ("fig01_age_only_control", 1, "Section 1", "Method", "Generated story, saved in `data/control_example.json`",
     r"The matched age-only control. A validation story of QA2 with $N=5$ distractors. Adding sentences changes the content \emph{and} the ages of the old sentences. The control keeps the clean sentences and gives each one the age it has in the longer story. Numbers: ages $\tau_i$, 0 for the last sentence. Dashes: the sentence is absent, so the memory has no such entry. The anchor supporting fact tells who last took or dropped the object."),
    ("fig02_architecture", 2, "Section 3", "Method", "None; equations checked against `src/memn2n/model.py`",
     r"MemN2N with sentence ages. (a)~One hop. $\mathbf{B}$ is used once, to build $\mathbf{u}^1$ from the question. Each sentence is the sum of its word vectors, without word-position encoding, plus the learned vector of its age (teal). (b)~Variants, trained separately; 2-hop on QA2 only. $\hat{\mathbf{y}}$ is the probability distribution over the vocabulary, $\hat a$ its most probable word. The example is the first question of the QA2 test file."),
    ("fig03_pipeline", 2, "Section 5", "Method", "Git history, `docs/EXPERIMENT_PROTOCOL.md`",
     r"The study, from Lab 01 to Lab 11, and the status of its results. Filled circles: questions used at each stage. Lab 01 read the test files only to report their sizes: stories, questions, mean number of sentences and of supporting facts. No model was run on them before Lab 09, the first formal test evaluation after the protocol freeze. Commit 66c95f6 contains the frozen hypotheses, minimum effects, rules and analysis; a1bee59 marks it as frozen and is the version that trained the 85 runs. These are commits in our repository, not a public registration. The post-hoc claims were also committed before their check, but they use test questions and models that were already evaluated."),
    ("fig04_hypotheses", 2, "Section 6", "Confirmatory", "`lab09/hypotheses.csv`",
     r"\textit{Confirmatory, test questions.} The primary hypothesis P and the nine secondary ones, at $N=20$ except H1, for no-RN training except H4. Differences are computed inside each of the 5 seeds. Black: 95\% Student interval over seeds. Gray: 95\% bootstrap interval over stories. Supported: mean at least the predicted minimum, same direction in the 5 seeds, both intervals without 0 and, for H1 to H5, Holm-corrected $p<0.05$. Not supported: upper limit of the seed interval below the predicted minimum. H1 and H4a confirm effects seen in development."),
    ("fig05_primary", 1, "Section 6", "Confirmatory (frozen) and post-hoc", "`lab11/results/three_hop_parts_by_seed.csv`, `posthoc_P_three_intervals.csv`, `posthoc_P_without_one_seed.csv`",
     r"\textit{Primary hypothesis: confirmatory result and post-hoc sensitivity.} Content contrast of 3-hop, no-RN, QA2, $N=20$, 1{,}000 test questions. (a)~The five seeds; two of them reach the predicted minimum of 5~pp. (b)~The frozen intervals and, in gray, post-hoc ones. Without seed 44, 45 or 46, the interval includes 0. The hypothesis is supported by our rules, but its size is uncertain."),
    ("fig06_accuracy", 2, "Section 7", "Exploratory", "`lab09/results_test.csv`, `lab09/runs.csv` (learning criterion)",
     r"\textit{Exploratory view of the test results.} Mean accuracy of 5 seeds against the distractor budget $N$, the number of added distractor sentences (1{,}000 test questions for QA1 and QA2, 959 for QA3). Vertical bars: smallest to largest seed. Dashed: age-only control. Thin: clean \emph{training} accuracy below 60\%, the learning criterion of the frozen protocol. The BoW classifier has no sentence ages, so extended-RN does not apply to it. Brackets in (b): contrasts of 3-hop at $N=20$, in percentage points (pp). Markers are moved sideways by $\pm0.45$ sentence for legibility; all models are tested at $N=0,5,10,20$."),
    ("fig07_contrasts", 2, "Section 7", "Exploratory; contains P (confirmatory)", "`lab09/effects.csv`",
     r"\textit{Exploratory, test questions; the value marked P is confirmatory.} Age and content contrasts at $N=20$, mean and each of the 5 seeds. " + NOT_CAUSAL + r" The content contrast is measured at the shifted ages. Below the line: models that did not learn the clean task, whose small losses do not mean robustness."),
    ("fig08_mitigation", 1, "Section 7", "Confirmatory (b: H4a--c); exploratory (a)", "`lab09/results_test.csv`",
     r"\textit{Confirmatory in (b), hypotheses H4a to H4c; exploratory in (a). Test questions.} Accuracy of 3-hop with no-RN and extended-RN training. Lines join the same seed. Numbers: mean gain. Extended-RN is a stronger form of the random noise of Sukhbaatar et al.\ (2015), which our no-RN condition leaves out."),
    ("fig09_anchor_ages", 2, "Section 8", "Post-hoc", "(a--c) ages counted in the stories, `data/anchor_ages.csv`; (d) `lab10/results/posthoc_test_accuracy_by_anchor_age_qa2.csv`",
     r"\textit{Post-hoc exploratory.} (a--c)~Age of the anchor supporting fact in the 9{,}000 training questions of each task and in the test questions with $N=20$. For extended-RN, one random draw of the training procedure. (d)~Accuracy by age of the anchor when empty ages are added just after it, 1{,}000 test questions, mean and range of 5 seeds. Along each line, from left to right, the points contain the same 265, 223, 202, 179 and 131 questions, whose anchor had age 0, 1, 2, 3 and 4 before the change; the numbers are the same for every seed. For gaps of 1 to 3, accuracy falls between ages 4 and 5. With a gap of 5, the anchor at age 5 was the last sentence, and accuracy is still 90\%: the age alone does not explain everything. " + SAME_MODELS),
    ("fig10_gap", 2, "Section 8", "Post-hoc", "`lab10/results/posthoc_test_interventions.csv`",
     r"\textit{Post-hoc exploratory, test questions.} (a)~The same gap of empty ages is placed just after or just before the anchor; the sentences do not change. (b--g)~Accuracy of 3-hop, mean and range of 5 seeds. With no-RN, the gap costs more when the anchor gets older. On QA1, a gap of 5 costs more than a gap of 10. On QA3, the difference varies between seeds (5 to 21~pp for a gap of 5). " + SAME_MODELS),
    ("fig11_recency", 2, "Section 8", "Post-hoc", "`lab10/results/recency_curves.csv`",
     r"\textit{Post-hoc exploratory, validation questions.} Part of the attention score of hop~1 that comes from the age alone, $\mathbf{u}^1\cdot\mathbf{T}_A(\tau)$, averaged over questions. 3-hop, 5 seeds. Higher means more attention for the same sentence. Vertical scales differ between panels. On QA1, ages 5 to 9 occur in training but never for the anchor; their no-RN score is lower than that of ages never seen. QA3 varies more between seeds."),
    ("fig12_attention", 2, "Section 8", "Post-hoc", "(a, b) `data/attention_examples.json`; (c) `lab10/results/attention_by_kind.csv`",
     r"\textit{Post-hoc exploratory, validation questions.} Attention of the 3-hop no-RN model on QA2. The \emph{anchor} is the supporting fact about the object: the last time it was taken or dropped. (a,\,b)~Seed 42, first of 44 questions with 6 to 10 sentences that become wrong under the age-only control. Values below 0.05 are not printed. (c)~Attention of hop~1, summed over the sentences of each kind and then averaged over all 1{,}000 validation questions; a question without an older event about the object counts as 0. One line per seed. Attention shows where the model reads, not how it reasons."),
    ("figA1_training", 2, "Appendix", "Method", "`lab09/training_history.csv`",
     r"\textit{Training of the 85 final runs.} Clean validation accuracy by epoch, one line per run. Markers: epoch with the lowest clean validation loss, used for all results. In (a), the lines of 1-hop and 3-hop coincide."),
    ("figA2_word_order", 1, "Appendix", "Method", "None; constructed example",
     r"An order-sensitive limitation of the BoW classifier. Two constructed stories with the same words and different answers give the same input to the classifier."),
    ("figA3_data", 2, "Appendix", "Method", "`data/story_statistics.csv`; (b) equals `diagnostics/lab08/lab08_distractor_statistics.csv`",
     r"\textit{Data.} (a)~Sentences before the question, cumulative share of the 9{,}000 training questions of each task. The memory keeps the last 50 sentences. (b)~Mean depth of the oldest supporting fact, counted in sentences from the question (1 = last sentence). (c)~Relative position of the distractors. (b,\,c)~Validation questions: 1{,}000 for QA1 and QA2, 965 for QA3."),
    ("figA4_recency_all", 2, "Appendix", "Post-hoc", "`lab10/results/recency_curves.csv`",
     r"\textit{Post-hoc exploratory, validation questions.} As Figure~11, for the three hops. Panels (a--c) repeat Figure~11. Vertical scales differ between panels."),
    ("figA5_gap_validation", 2, "Appendix", "Post-hoc", "`lab10/results/interventions.csv`",
     r"\textit{Post-hoc exploratory, validation questions.} The analysis of Figure~10 where it was first made, before the seven claims were written (1{,}000 questions for QA1 and QA2, 965 for QA3)."),
    ("figA6_attention_success", 2, "Appendix", "Post-hoc", "(a, b) `data/attention_examples.json`; (c) `lab10/results/retrieval_qa2.csv`",
     r"\textit{Post-hoc exploratory, validation questions.} As Figure~12, for a question that stays correct. (a,\,b)~Seed 42, first of 137 questions with 6 to 10 sentences that stay correct although the anchor becomes older than age 4. (c)~3-hop no-RN on QA2, age-only control at $N=20$: accuracy when the sentence with the most attention in hop~1 is the anchor (found) or not (missed). One triangle per seed; bars: means."),
    ("figA7_development", 2, "Appendix", "Development", "`diagnostics/results/convergence.csv`",
     r"\textit{Development, not a result.} Clean validation accuracy of 3-hop, no-RN, before the protocol was frozen. One triangle per run (68 of the 132 development runs, 40 or 60 epochs, development seeds that are not used in the final runs). SGD recipe: learning rate 0.01, halved every 25 epochs, with gradient clipping. Without $\mathbf{H}$, 3-hop did not learn QA2."),
    ("figA8_errors", 2, "Appendix", "Post-hoc", "`lab10/results/errors.csv`, `known_or_new_anchor_age.csv`",
     r"\textit{Post-hoc exploratory, validation questions.} 3-hop, age-only control at $N=20$. (a)~Kinds of wrong answers with no-RN, the 5 seeds together, so one question can count up to five times. (b)~Accuracy when the anchor keeps an age between 0 and 4, seen in no-RN training, or becomes older. One marker per seed. With a known age, QA2 still falls to 88\% with no-RN: the age of the anchor does not explain the whole loss."),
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


def folder(name):
    return "appendix" if name.startswith("figA") else "main"


def write_proof(kind):
    body = [HEAD % {"color": "Color", "gray": "Grayscale"}[kind]]
    appendix = False
    for name, columns, _, _, _, caption in FIGURES:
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
    for a, b in ((r"(a--c)", "(a–c)"), (r"(b--g)", "(b–g)"), ("{,}", ","), (r"\%", "%"), (r"et al.\ ", "et al. "), ("~", " "), (r",\,", ", ")):
        text = text.replace(a, b)
    return text


def write_inventory():
    lines = ["# Figures of the paper", "",
             "**Status: 12 main and 8 appendix figures approved by the team on 2026-12-27.** Written by `make_proof.py`; edit the captions there.", "",
             "- **Rules of the look:** [DESIGN_SYSTEM.md](DESIGN_SYSTEM.md). **Print proofs, 100% size:** [color](proof_color.pdf), [grayscale](proof_gray.pdf).",
             "- Each figure exists as PDF, SVG, `_preview.png` and `_gray.png`. Data paths start at `experiments/`, or at this folder for `data/`.",
             "- No model was trained and no result file was changed. The old figures of the labs are still in place.", "",
             "## Overview", "", "| Fig. | File | Width | Place | Status | Data |", "|---|---|---|---|---|---|"]
    for name, columns, place, status, data, _ in FIGURES:
        lines.append(f"| {label(name)} | [{name.split('_', 1)[1]}]({folder(name)}/{name}.pdf) | {columns} col. | {place} | {status.replace('--', '–')} | {data.replace('--', '–')} |")
    lines += ["", "## What covers which lab", "", "| Labs | Figures |", "|---|---|",
              "| 01–02 data, vocabulary | A3 (story length) |", "| 03–05 embeddings, attention, MemN2N | 2 |", "| 06 training loop | A1 |",
              "| 07 baselines, and the development that followed | A2, A7 |", "| 08 distractors and age-only control | 1, A3 |",
              "| 09 final runs | 4, 6, 7, 8, A1 |", "| 10 mechanism | 9, 10, 11, 12, A4, A5, A6, A8 |", "| 11 statistics | 4, 5 |", "| all | 3 |", "",
              "## Differences with the approved plan", "",
              "- **Fig. 8 is new:** extended-RN has its own figure, one column wide. The old Figs. 8 to 11 became 9 to 12. The main text has 12 figures instead of 11.",
              "- **Fig. 1** shows the three versions as columns of ages beside one story.",
              "- **Figs. A7 and A8 are new.** A7 shows part of the convergence study (Table A6). A8 shows results that the text of Section 8 needs.",
              "- **Fig. 9 (a–c) uses the test questions,** like (d). Older than age 4: 62%, 54% and 37%. The validation values in Lab 10 are 62%, 54% and 35%.",
              "- `PAPER_PLAN.md` has the new numbers. Fig. 11 may move to the appendix if space becomes an issue.", "",
              "**Not drawn, on purpose:** the test with only `T_A` or only `T_C` changed (invalid), all pilots and one-seed figures, and the figures of old settings.", "",
              "## How to build", "", "| Command | Does |", "|---|---|",
              "| `python fig_data.py` | writes `data/`; needs the dataset and one checkpoint; already done |", "| `python make_figures.py` | draws all figures from saved tables |",
              "| `python check_figures.py` | compares 395 drawn numbers with values computed again from the raw test results; looks for cut or overlapping text |",
              "| `python check_files.py` | checks size, fonts and vector content of the files |", "| `python make_proof.py` | writes this file and the proofs |", "", "## Draft captions", ""]
    for name, *_, caption in FIGURES:
        lines += [f"**Figure {label(name)}.** {markdown(caption)}", ""]
    (HERE / "FIGURES.md").write_text("\n".join(lines), encoding="utf-8")


def label(name):
    number = name.split("_")[0][3:]
    return number if number.startswith("A") else str(int(number))


if __name__ == "__main__":
    write_inventory()
    for kind in ("color", "gray"):
        write_proof(kind)
