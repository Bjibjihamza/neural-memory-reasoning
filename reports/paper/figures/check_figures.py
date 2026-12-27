"""Checks of the final figures: python reports/paper/figures/check_figures.py

1. Drawn values against numbers computed again from the raw test results (620 rows), not from the tables the figures read.
2. Text outside the page or on top of other text.

The exported files are checked by check_files.py.
"""
import warnings

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import make_figures as mf  # noqa: E402
import paperstyle as ps  # noqa: E402
from matplotlib.text import Text  # noqa: E402

raw = pd.read_csv(mf.LAB09 / "results_test.csv").set_index(["task", "model", "training", "condition", "level", "seed"]).accuracy.sort_index()


def acc(task, model, training, condition, level):
    return raw[task, model, training, condition, level].loc[mf.SEEDS].to_numpy()


def contrasts(task, model, training):
    clean, age, full = (acc(task, model, training, c, n) for c, n in (("distractors", 0), ("age_shift", 20), ("distractors", 20)))
    return clean - age, age - full


def drawn(fig, size):
    """Every line or point set of ``size`` values: sorted x and sorted y."""
    lines = [line for ax in fig.axes for line in ax.lines]
    return [np.sort(np.asarray(v, float)) for line in lines for v in (line.get_xdata(), line.get_ydata()) if len(v) == size]


def contains(fig, values, what):
    values = np.sort(np.asarray(values, float))
    assert any(np.allclose(v, values, atol=1e-9) for v in drawn(fig, len(values))), f"{what} is not drawn"


def check_values(figs):
    full = lambda *key: acc(*key, "distractors", 20)  # noqa: E731
    clean = lambda *key: acc(*key, "distractors", 0)  # noqa: E731
    no, ext = "standard", "random_age"
    expected = {"P": contrasts("QA2", "3-hop", no)[1],
                "H1a": clean("QA2", "3-hop", no) - clean("QA2", "1-hop", no), "H1b": clean("QA3", "3-hop", no) - clean("QA3", "1-hop", no),
                "H2a": clean("QA2", "3-hop", no) - full("QA2", "3-hop", no), "H2b": clean("QA3", "3-hop", no) - full("QA3", "3-hop", no),
                "H3": contrasts("QA1", "3-hop", no)[0] - contrasts("QA2", "3-hop", no)[0],
                **{f"H4{c}": full(t, "3-hop", ext) - full(t, "3-hop", no) for c, t in zip("abc", mf.TASKS)},
                "H5": sum(contrasts("QA2", "2-hop", no)) - sum(contrasts("QA2", "3-hop", no))}
    count = 0
    for name, values in expected.items():  # hypotheses.csv keeps four decimals
        assert any(np.allclose(v, np.sort(100 * values), atol=0.0051) for v in drawn(figs["fig04"], 5)), name
        assert any(np.isclose(line.get_xdata()[0], 100 * values.mean()) for line in figs["fig04"].axes[0].lines if len(line.get_xdata()) == 1), name
        count += 6
    points = [line.get_xdata()[0] for line in figs["fig05"].axes[0].lines if len(line.get_xdata()) == 1]
    assert np.allclose(points, 100 * expected["P"])
    for (task, model, training, condition), g in raw.groupby(level=[0, 1, 2, 3]):
        contains(figs["fig06"], g.groupby("level").mean().loc[mf.mp.LEVELS], (task, model, training, condition))
        count += 4
        if model != "BoW" and condition == "distractors":
            for part in contrasts(task, model, training):
                contains(figs["fig07"], 100 * part, (task, model, training))
                count += 5
    for task in mf.TASKS:
        for training in (no, ext):
            for level in (0, 20):
                contains(figs["fig08"], acc(task, "3-hop", training, "distractors", level), task)
                count += 5
    # the gap of 0 in Fig. 10 must be the clean test accuracy of Lab 09
    for task in mf.TASKS:
        for training in (no, ext):
            first = [line.get_ydata()[0] for ax in figs["fig10"].axes for line in ax.lines if len(line.get_ydata()) == 6]
            assert np.isclose(first, clean(task, "3-hop", training).mean()).any()
            count += 1
    print(f"values: {count + 5} drawn numbers agree with the raw results")


def check_layout(name, fig):
    fig.set_dpi(300)
    fig.canvas.draw()
    hidden = set()  # tick labels outside the axis limits exist but are not drawn
    for axis in (a for ax in fig.axes for a in (ax.xaxis, ax.yaxis)):
        low, high = sorted(axis.get_view_interval())
        hidden |= {t for tick in axis.get_major_ticks() if not low <= tick.get_loc() <= high for t in (tick.label1, tick.label2)}
    renderer, (w, h) = fig.canvas.get_renderer(), fig.canvas.get_width_height()
    boxes = {}
    for text in fig.findobj(Text):
        if text not in hidden and text.get_visible() and text.get_text().strip() and text.get_window_extent(renderer).width > 0:
            boxes[text] = text.get_window_extent(renderer)
    boxes = list(boxes.items())
    for i, (a, x) in enumerate(boxes):
        if min(x.x0, x.y0) < -0.5 or x.x1 > w + 0.5 or x.y1 > h + 0.5:
            print(f"{name}: outside the page: {a.get_text()!r}")
        for b, y in boxes[i + 1:]:
            if min(x.x1, y.x1) - max(x.x0, y.x0) > 3 and min(x.y1, y.y1) - max(x.y0, y.y0) > 8:
                print(f"{name}: overlap: {a.get_text()!r} / {b.get_text()!r}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    ps.set_style()
    ps.save = lambda *args: None  # draw only, write nothing
    figs = {name: draw() for name, draw in mf.FIGURES.items()}
    for name, fig in figs.items():
        check_layout(name, fig)
    check_values(figs)
