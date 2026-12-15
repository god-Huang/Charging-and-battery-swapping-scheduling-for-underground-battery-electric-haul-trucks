"""stats_utils.py -- statistical helpers shared by the campaign drivers.

Pure functions only: confidence intervals, paired tests, Holm adjustment,
McNemar coverage tests and the run-record loader. Extracted so that the released
package needs nothing beyond numpy/scipy/pandas to recompute the reported
numbers.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from config import PROJECT_ROOT

DATA = PROJECT_ROOT / "data"

METRICS = ["shift_tons", "sr_combined", "sr_load", "sr_dump", "neff_ratio",
           "neff_mean", "wq_mean", "wq_p90", "cycles_eol", "deg_rate", "soh_end",
           "dod_avg", "cr_avg", "swap_frac", "link_wait_mean", "covered"]

PRIMARY_ENDPOINT = "shift_tons"


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval (not Wald)."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def mean_ci(x: np.ndarray) -> tuple[float, float, float, float]:
    """mean, ci_lo, ci_hi (t-based 95%), std."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return (float("nan"),) * 4
    m = float(x.mean())
    sd = float(x.std(ddof=1)) if n > 1 else 0.0
    h = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n) if n > 1 else 0.0
    return m, m - h, m + h, sd


def paired_test(a: np.ndarray, b: np.ndarray, alternative: str) -> dict[str, Any]:
    """Paired comparison a vs b; t when the differences look normal, else Wilcoxon."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    d = a - b
    n = len(d)
    out: dict[str, Any] = {"n": n, "mean_diff": float(d.mean()) if n else float("nan"),
                           "effect_size_dz": float("nan"), "ci_lo": float("nan"),
                           "ci_hi": float("nan"), "test": "none", "statistic": float("nan"),
                           "pval": float("nan")}
    if n < 3:
        return out
    sd = d.std(ddof=1)
    out["effect_size_dz"] = float(d.mean() / sd) if sd > 0 else 0.0
    h = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
    out["ci_lo"], out["ci_hi"] = float(d.mean() - h), float(d.mean() + h)
    normal = True
    if 3 <= n <= 5000 and sd > 0:
        normal = stats.shapiro(d).pvalue > 0.05
    if np.all(d == 0):
        out.update(test="identical", statistic=0.0, pval=1.0)
        return out
    if normal:
        res = stats.ttest_rel(a, b, alternative=alternative)
        out.update(test="paired_t", statistic=float(res.statistic), pval=float(res.pvalue))
    else:
        try:
            res = stats.wilcoxon(a, b, alternative=alternative, zero_method="wilcox")
            out.update(test="wilcoxon", statistic=float(res.statistic), pval=float(res.pvalue))
        except ValueError:
            out.update(test="wilcoxon_invalid", pval=1.0)
    return out


def holm_correction(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj.tolist()


def mcnemar_exact(cov_a: np.ndarray, cov_b: np.ndarray) -> dict[str, Any]:
    """Paired Bernoulli comparison using the exact binomial test throughout."""
    cov_a = np.asarray(cov_a).astype(int)
    cov_b = np.asarray(cov_b).astype(int)
    n10 = int(np.sum((cov_a == 1) & (cov_b == 0)))
    n01 = int(np.sum((cov_a == 0) & (cov_b == 1)))
    k, n = min(n10, n01), n10 + n01
    p = 1.0 if n == 0 else float(stats.binomtest(k, n, 0.5, alternative="two-sided").pvalue)
    return {"test": "mcnemar_exact_binomial", "pval": p,
            "discordant": [n10, n01], "n_discordant": n}


def mcnemar_test(cov_a: np.ndarray, cov_b: np.ndarray) -> dict[str, Any]:
    """Paired Bernoulli comparison of coverage, always in the exact form."""
    cov_a = np.asarray(cov_a).astype(int)
    cov_b = np.asarray(cov_b).astype(int)
    n10 = int(np.sum((cov_a == 1) & (cov_b == 0)))
    n01 = int(np.sum((cov_a == 0) & (cov_b == 1)))
    k, n = min(n10, n01), n10 + n01
    if n == 0:
        return {"test": "mcnemar_exact", "statistic": 0.0, "pval": 1.0,
                "discordant": [n10, n01]}
    p = float(stats.binomtest(k, n, 0.5, alternative="two-sided").pvalue)
    return {"test": "mcnemar_exact", "statistic": float(k), "pval": p,
            "discordant": [n10, n01]}


def load_runs(data_dir: Path = DATA) -> pd.DataFrame:
    rows = []
    for fp in sorted((data_dir / "runs").glob("*.json")):
        d = json.loads(fp.read_text(encoding="utf-8"))
        if d.get("status") != "ok":
            continue
        if d["config_name"] in ("SMOKE", "PILOT"):
            continue
        m = d["metrics"]
        rows.append({"config_id": d["config_id"], "config": d["config_name"],
                     "scheduler": d["scheduler"], "rep": d["rep"], "seed": d["seed"],
                     "wall_sec": d["wall_sec"],
                     **{k: m.get(k, float("nan")) for k in METRICS},
                     "n_timeouts": m.get("n_timeouts", 0), "n_solves": m.get("n_solves", 0),
                     "solve_sec_median": m.get("solve_sec_median", 0.0)})
    return pd.DataFrame(rows)
