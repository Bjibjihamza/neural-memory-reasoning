"""Rough planning value for the Discussion: how many seeds would a new test of H5 need? Trains nothing.

python reports/paper/checks/planning_facts.py      writes planning_facts.csv next to this file

Two-sided paired t-test at the 5% level, 80% power, true difference of 5 points (the minimum of H5),
standard deviation between seeds as observed in Lab 09. With five seeds this standard deviation is
itself uncertain, so its 95% interval is used as well. This is not a power analysis of Lab 09.
The differences between seeds are assumed independent and normal. The test compares with zero: it does not
establish an effect of at least 5 points, and it is only one of the criteria used for H5 (no Holm correction here).
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
EFFECT = 5.0
text = (HERE.parent / "tables/numbers.tex").read_text(encoding="utf-8")
seeds = [float(re.search(rf"\\defres\{{H5\.s{s}\}}\{{(.*)\}}", text).group(1).replace("$-$", "-")) for s in range(42, 47)]


def seeds_needed(sd):
    for n in range(2, 1000):
        limit = stats.t.ppf(0.975, n - 1)
        shift = EFFECT / sd * np.sqrt(n)
        if stats.nct.sf(limit, n - 1, shift) + stats.nct.cdf(-limit, n - 1, shift) >= 0.8:
            return n


sd = np.std(seeds, ddof=1)
low, high = (sd * np.sqrt(4 / stats.chi2.ppf(q, 4)) for q in (0.975, 0.025))
table = pd.DataFrame([{"case": c, "sd between seeds (points)": round(v, 2), "seeds needed": seeds_needed(v)}
                      for c, v in (("observed", sd), ("lower 95% limit", low), ("upper 95% limit", high))])
table.to_csv(HERE / "planning_facts.csv", index=False)
print(table)
