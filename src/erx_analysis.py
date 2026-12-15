"""erx_analysis.py -- analysis + verification of the ERX revision experiments.

Every number reported in the revised manuscript is recomputed here from the
raw run files / CSVs (no cached values). Outputs:

  results/tables_erx/*.csv     machine-readable tables
  results/erx_analysis_report.txt   human-readable report with cross-checks

Sections
  S1  certificate tightness: s_c > 0 frequency, sigma_ub/sigma_X, issuance
  S2  certificate variant comparison on M02 (paired against frozen B5)
  S3  B7 deterministic throughput-maximising baseline
  S4  terminal SoC condition
  S5  truck-independence check (empirical covariance vs independence)
  S6  n = 100 statistical validation (+ eps = 0.05 power)
  S7  sensitivity to E_r / P_c / e_cycle
  S8  finite-source vs Erlang-C queueing (analytic) vs DES
  S9  reproducibility cross-check (ERX_N100 vs frozen revision runs)
  S10 certificate margin at the horizon scale actually enforced
  S11 moment-calibrated certificate across targets on held-out seeds
  S12 epsilon = 0.05 summary
  S13 measured simulated/modelled moment ratios (B5_CAL calibration constants)
  S14 degradation-weight mechanism: sessions per truck, DoD, queue, availability
"""
from __future__ import annotations

import json
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ExpConfig, PROJECT_ROOT  # noqa: E402
import baselines  # noqa: E402
from queueing_bounds import compute_bounds, finite_source_bounds  # noqa: E402

DATA = PROJECT_ROOT / "data"
ERX = DATA / "erx_revision"
REV = DATA / "revision"
OUT = PROJECT_ROOT / "results" / "tables_erx"
REPORT = PROJECT_ROOT / "results" / "erx_analysis_report.txt"
_lines: list[str] = []


def say(msg: str = "") -> None:
    print(msg)
    _lines.append(msg)


# ----------------------------------------------------------------- utilities
def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = [0.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        prev = max(prev, val)
        adj[idx] = prev
    return adj


def paired(a: np.ndarray, b: np.ndarray) -> dict:
    """Paired contrast a-b: mean, CI, t, Wilcoxon, dz."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    d = a - b
    n = len(d)
    out = {"n": n, "mean_a": float(a.mean()), "mean_b": float(b.mean()),
           "delta": float(d.mean()), "sd_delta": float(d.std(ddof=1)) if n > 1 else float("nan")}
    if n > 1 and d.std(ddof=1) > 0:
        se = d.std(ddof=1) / math.sqrt(n)
        tcrit = stats.t.ppf(0.975, n - 1)
        out["ci_lo"] = out["delta"] - tcrit * se
        out["ci_hi"] = out["delta"] + tcrit * se
        t = stats.ttest_rel(a, b)
        out["t"] = float(t.statistic)
        out["p_t"] = float(t.pvalue)
        out["dz"] = float(d.mean() / d.std(ddof=1))
    else:
        out.update({"ci_lo": float("nan"), "ci_hi": float("nan"), "t": float("nan"),
                    "p_t": float("nan"), "dz": float("nan")})
    try:
        w = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided")
        out["p_wilcoxon"] = float(w.pvalue)
    except Exception:
        out["p_wilcoxon"] = float("nan")
    return out


def load_metrics() -> pd.DataFrame:
    frames = []
    if (ERX / "metrics.csv").exists():
        e = pd.read_csv(ERX / "metrics.csv")
        e["source"] = "erx"
        frames.append(e)
    if (REV / "metrics.csv").exists():
        r = pd.read_csv(REV / "metrics.csv")
        r["source"] = "revision"
        frames.append(r)
    if (DATA / "runs").exists():
        rows = []
        for fp in sorted((DATA / "runs").glob("*.json")):
            d = json.loads(fp.read_text(encoding="utf-8"))
            rows.append({"config": d["config_name"], "config_id": d["config_id"],
                         "scheduler": d["scheduler"], "rep": d["rep"],
                         "seed": d["seed"], **d["metrics"], "source": "base"})
        if rows:
            frames.append(pd.DataFrame(rows))
    return pd.concat(frames, ignore_index=True)


def load_solve() -> pd.DataFrame:
    frames = []
    for p, tag in ((ERX / "solve_times.csv", "erx"), (REV / "solve_times.csv", "revision")):
        if p.exists():
            d = pd.read_csv(p)
            d["source"] = tag
            frames.append(d)
    return pd.concat(frames, ignore_index=True)


# ------------------------------------------------------------------- S1
def s1_certificate(solve: pd.DataFrame) -> pd.DataFrame:
    say("=" * 100)
    say("S1  certificate tightness: s_c > 0 frequency, sigma_ub/sigma_X ratio, issuance")
    say("=" * 100)
    rows = []
    cant = solve[solve["scheduler"].isin(["B5", "B5_T1", "B5_AD", "B5_TS", "B5_FIN", "B5_CAL"])
                 & solve["sigma_ub_model"].notna()]
    for (src, cfg, sch), g in cant.groupby(["source", "config", "scheduler"]):
        sc = g["slack_c"].astype(float)
        if "sigma_x_model" in g and g["sigma_x_model"].notna().any():
            sx = g["sigma_x_model"].astype(float)
        else:  # frozen runs: recover sigma_X from the stored variance
            sx = np.sqrt(g["v_var_model"].astype(float).clip(lower=0))
        ratio = (g["sigma_ub_model"].astype(float) / sx).replace([np.inf, -np.inf], np.nan)
        rows.append({
            "source": src, "config": cfg, "scheduler": sch, "steps": len(g),
            "frac_s_c_pos": float((sc > 1e-6).mean()),
            "mean_s_c": float(sc.mean()),
            "sigma_ub_over_sigma_x": float(ratio.mean()),
            "cert_issued_rate": (float(g["cert_issued"].dropna().astype(bool).mean())
                                 if "cert_issued" in g and g["cert_issued"].notna().any()
                                 else float("nan")),
            "mean_cert_margin": float(g["cert_margin"].mean()) if "cert_margin" in g else float("nan"),
            "mean_planned_X": float(g["planned_X"].mean()),
        })
    df = pd.DataFrame(rows).sort_values(["config", "scheduler"])
    df.to_csv(OUT / "s1_certificate_stats.csv", index=False)
    say(df.round(4).to_string(index=False))
    say()
    return df


# ------------------------------------------------------------------- S2/S3
def variant_table(m: pd.DataFrame, configs: dict[str, tuple[str, str]]) -> pd.DataFrame:
    """configs: label -> (config_name, scheduler)."""
    rows = []
    for label, (cfg, sch) in configs.items():
        g = m[(m.config == cfg) & (m.scheduler == sch)].sort_values("rep")
        if not len(g):
            continue
        n = len(g)
        k = int(g["covered"].sum())
        lo, hi = wilson(k, n)
        row = {"variant": label, "config": cfg, "scheduler": sch, "n": n,
               "tons_mean": float(g.shift_tons.mean()),
               "tons_sd": float(g.shift_tons.std(ddof=1)) if n > 1 else float("nan"),
               "coverage": k / n, "wilson_lo": lo, "wilson_hi": hi,
               "sr_mean": float(g.sr_combined.mean()),
               "neff_ratio": float(g.neff_ratio.mean()),
               "wq_p90": float(g.wq_p90.mean()),
               "cycles_eol": float(g.cycles_eol.mean()),
               "cycles_eol_efc": float(g.cycles_eol_efc.mean()) if "cycles_eol_efc" in g else float("nan"),
               "plan_shift_tons": float(g.plan_shift_tons.mean()) if "plan_shift_tons" in g else float("nan"),
               "exec_loss_rate": float(g.exec_loss_rate.mean()) if "exec_loss_rate" in g else float("nan"),
               "mu_X_model_mean": float(g.mu_X_model_mean.mean()) if "mu_X_model_mean" in g else float("nan"),
               "emp_window_mean": float(g.emp_window_mean.mean()) if "emp_window_mean" in g else float("nan"),
               "n_timeouts": float(g.n_timeouts.mean()),
               "solve_sec_median": float(g.solve_sec_median.mean())}
        rows.append(row)
    return pd.DataFrame(rows)


def s2_s3_variants(m: pd.DataFrame, solve: pd.DataFrame) -> None:
    say("=" * 100)
    say("S2/S3  certificate variants, terminal SoC, finite-source queue and B7 on M02 (n=30, CRN)")
    say("=" * 100)
    cfgs = {
        "B5 (frozen family)": ("REV_D055", "B5"),
        "B5_T1 (single tangent, prev var)": ("ERX_CERT", "B5_T1"),
        "B5_AD (adaptive cuts = SOC)": ("ERX_CERT", "B5_AD"),
        "B5_TS (terminal SoC)": ("ERX_CERT", "B5_TS"),
        "B5_FIN (finite-source queue)": ("ERX_CERT", "B5_FIN"),
        "B5_CAL (calibrated moments)": ("ERX_CALD055", "B5_CAL"),
        "B7 (max-throughput MILP)": ("ERX_CERT", "B7"),
        "B2 (deterministic MILP)": ("REV_M02", "B2"),
        "B4 (deg-agnostic)": ("REV_M02", "B4"),
        "B1 (rule)": ("ERX_N100", "B1"),
    }
    df = variant_table(m, cfgs)
    df.to_csv(OUT / "s2_variant_table.csv", index=False)
    cols = ["variant", "n", "tons_mean", "tons_sd", "coverage", "wilson_lo", "wilson_hi",
            "plan_shift_tons", "exec_loss_rate", "cycles_eol", "n_timeouts"]
    say(df[cols].round(3).to_string(index=False))
    say()
    # paired contrasts against frozen B5
    base = m[(m.config == "REV_D055") & (m.scheduler == "B5")].set_index("rep")
    rows, pvals = [], []
    for label, (cfg, sch) in cfgs.items():
        if label.startswith("B5 (frozen"):
            continue
        g = m[(m.config == cfg) & (m.scheduler == sch)].set_index("rep")
        common = base.index.intersection(g.index)
        if len(common) < 5:
            continue
        r = paired(base.loc[common, "shift_tons"].to_numpy(), g.loc[common, "shift_tons"].to_numpy())
        r.update({"contrast": f"B5 - {label}", "n": len(common)})
        cov_a = base.loc[common, "covered"].astype(int).to_numpy()
        cov_b = g.loc[common, "covered"].astype(int).to_numpy()
        r["cov_B5"] = float(cov_a.mean())
        r["cov_other"] = float(cov_b.mean())
        rows.append(r)
        pvals.append(r["p_t"])
    if rows:
        adj = holm(pvals)
        for r, p in zip(rows, adj):
            r["p_holm"] = p
        pdf = pd.DataFrame(rows)
        pdf.to_csv(OUT / "s2_paired_vs_B5.csv", index=False)
        say(pdf[["contrast", "n", "delta", "ci_lo", "ci_hi", "t", "p_t", "p_holm",
                 "p_wilcoxon", "cov_B5", "cov_other"]].round(4).to_string(index=False))
        say()


# ------------------------------------------------------------------- S4
def s4_terminal_soc() -> None:
    say("=" * 100)
    say("S4  terminal SoC condition: end-of-shift SoC and plan/execution effect")
    say("=" * 100)
    rows = []
    for tag, cfg, sch in (("B5", "REV_D055", "B5"), ("B5_TS", "ERX_CERT", "B5_TS"),
                          ("B5_T1", "ERX_CERT", "B5_T1"), ("B7", "ERX_CERT", "B7")):
        fps = sorted((ERX / "runs").glob(f"{cfg}_{sch}_rep*.json")) + \
              sorted((REV / "runs").glob(f"{cfg}_{sch}_rep*.json"))
        soc, dod, chg = [], [], []
        for fp in fps:
            d = json.loads(fp.read_text(encoding="utf-8"))
            b = pd.DataFrame(d["battery_obs"])
            if "soc_end" not in b.columns:
                continue
            soc.append(float(b["soc_end"].mean()))
            dod.append(float(b["DoD_avg"].mean()))
            chg.append(float(b["charge_kwh"].mean()))
        if not soc:
            continue
        rows.append({"variant": tag, "n": len(soc), "soc_end_mean": float(np.mean(soc)),
                     "soc_end_min": float(np.min(soc)), "dod_avg": float(np.mean(dod)),
                     "charge_kwh_per_truck": float(np.mean(chg))})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "s4_terminal_soc.csv", index=False)
    say(df.round(4).to_string(index=False))
    say()


# ------------------------------------------------------------------- S5
def s5_independence() -> None:
    say("=" * 100)
    say("S5  truck-independence check: empirical Var(sum) vs sum Var over 80-min windows")
    say("=" * 100)
    rows = []
    for cfg, sch in (("REV_D055", "B5"), ("ERX_CERT", "B5_T1"), ("ERX_CERT", "B7")):
        fps = sorted((ERX / "runs").glob(f"{cfg}_{sch}_rep*.json")) + \
              sorted((REV / "runs").glob(f"{cfg}_{sch}_rep*.json"))
        ratios, corrs, ns = [], [], []
        for fp in fps:
            d = json.loads(fp.read_text(encoding="utf-8"))
            c = d["config"]
            H = c["H"] * c["Delta"]
            N = c["N"]
            ev = pd.DataFrame(d["events"])
            ev = ev[ev["type"] == "dump"]
            if not len(ev):
                continue
            t0 = c["T_warm"]
            windows = []
            t = t0
            while t + H <= c["T_shift"]:
                windows.append((t, t + H))
                t += H
            if len(windows) < 3:
                continue
            mat = np.zeros((len(windows), N))
            for wi, (a, b) in enumerate(windows):
                sel = ev[(ev.t_min >= a) & (ev.t_min < b)]
                for ti in range(N):
                    mat[wi, ti] = (sel.truck_i == ti).sum()
            var_sum = float(np.var(mat.sum(axis=1), ddof=1))
            sum_var = float(np.sum(np.var(mat, axis=0, ddof=1)))
            if sum_var > 0:
                ratios.append(var_sum / sum_var)
            cs = []
            for i, j in combinations(range(N), 2):
                if mat[:, i].std() > 0 and mat[:, j].std() > 0:
                    cs.append(float(np.corrcoef(mat[:, i], mat[:, j])[0, 1]))
            if cs:
                corrs.append(float(np.mean(cs)))
            ns.append(len(windows))
        if ratios:
            rows.append({"config": cfg, "scheduler": sch, "reps": len(ratios),
                         "windows_per_rep": float(np.mean(ns)),
                         "var_sum_over_sum_var": float(np.mean(ratios)),
                         "mean_pairwise_corr": float(np.mean(corrs)) if corrs else float("nan")})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "s5_independence.csv", index=False)
    say(df.round(4).to_string(index=False))
    say("Reading: a ratio of 1.0 and a mean pairwise correlation of 0 would support the")
    say("independence assumption; a ratio > 1 quantifies the variance inflation the")
    say("moment model omits when trucks share the single lane.")
    say()


# ------------------------------------------------------------------- S6
def s6_n100(m: pd.DataFrame) -> None:
    say("=" * 100)
    say("S6  n = 100 statistical validation (M02) and eps = 0.05 power")
    say("=" * 100)
    g = m[m.config == "ERX_N100"]
    rows = []
    for sch in sorted(g.scheduler.unique()):
        s = g[g.scheduler == sch].sort_values("rep")
        n = len(s)
        k = int(s.covered.sum())
        lo, hi = wilson(k, n)
        rows.append({"scheduler": sch, "n": n, "tons_mean": float(s.shift_tons.mean()),
                     "tons_sd": float(s.shift_tons.std(ddof=1)),
                     "coverage": k / n, "wilson_lo": lo, "wilson_hi": hi,
                     "cycles_eol": float(s.cycles_eol.mean())})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "s6_n100_summary.csv", index=False)
    say(df.round(4).to_string(index=False))
    say()
    base = g[g.scheduler == "B5"].set_index("rep")
    rows, pvals = [], []
    for sch in ["B1", "B2", "B4", "B7"]:
        o = g[g.scheduler == sch].set_index("rep")
        common = base.index.intersection(o.index)
        if len(common) < 5:
            continue
        r = paired(base.loc[common, "shift_tons"].to_numpy(), o.loc[common, "shift_tons"].to_numpy())
        r["contrast"] = f"B5 - {sch}"
        r["n"] = len(common)
        rows.append(r)
        pvals.append(r["p_t"])
    if rows:
        for r, p in zip(rows, holm(pvals)):
            r["p_holm"] = p
        pdf = pd.DataFrame(rows)
        pdf.to_csv(OUT / "s6_n100_paired.csv", index=False)
        say(pdf[["contrast", "n", "delta", "ci_lo", "ci_hi", "t", "p_t", "p_holm",
                 "p_wilcoxon", "dz"]].round(4).to_string(index=False))
        say()
    # eps = 0.05 coverage at n = 100
    rows = []
    for cfg, sch, eps in (("ERX_EPS005", "B5", 0.05), ("ERX_EPS005_T1", "B5_T1", 0.05)):
        e = m[(m.config == cfg) & (m.scheduler == sch)]
        if not len(e):
            continue
        k = int(e.covered.sum())
        n = len(e)
        lo, hi = wilson(k, n)
        rows.append({"config": cfg, "scheduler": sch, "epsilon": eps, "n": n,
                     "coverage": k / n, "wilson_lo": lo, "wilson_hi": hi,
                     "tolerance": 1 - eps - 0.03,
                     "not_rejected": bool(lo >= 1 - eps - 0.03),
                     "tons_mean": float(e.shift_tons.mean())})
        say(f"eps={eps}, {sch}, n={n}: coverage {k/n:.3f} [{lo:.3f}, {hi:.3f}] "
            f"(tolerance {1-eps-0.03:.2f})")
    if rows:
        pd.DataFrame(rows).to_csv(OUT / "s12_eps005.csv", index=False)
    say()


# ------------------------------------------------------------------- S7
def s7_sensitivity(m: pd.DataFrame) -> None:
    say("=" * 100)
    say("S7  sensitivity to battery capacity E_r, bay power P_c and cycle energy e_cycle")
    say("=" * 100)
    cfgs = [("E_r x0.8 (422 kWh)", "ERX_SENS_ER080"), ("E_r base (528 kWh)", "REV_D055"),
            ("E_r x1.2 (634 kWh)", "ERX_SENS_ER120"),
            ("P_c 350 kW", "ERX_SENS_PC350"), ("P_c 500 kW (base)", "REV_D055"),
            ("P_c 650 kW", "ERX_SENS_PC650"),
            ("e_cycle 41 kWh", "ERX_SENS_EC41"), ("e_cycle 51 kWh (base)", "REV_D055"),
            ("e_cycle 61 kWh", "ERX_SENS_EC61")]
    rows = []
    for label, cfg in cfgs:
        for sch in ("B5", "B1"):
            g = m[(m.config == cfg) & (m.scheduler == sch)]
            if not len(g):
                continue
            n = len(g)
            k = int(g.covered.sum())
            lo, hi = wilson(k, n)
            rows.append({"setting": label, "config": cfg, "scheduler": sch, "n": n,
                         "tons_mean": float(g.shift_tons.mean()),
                         "tons_sd": float(g.shift_tons.std(ddof=1)) if n > 1 else float("nan"),
                         "coverage": k / n, "wilson_lo": lo, "wilson_hi": hi,
                         "cycles_eol": float(g.cycles_eol.mean()),
                         "wq_p90": float(g.wq_p90.mean()),
                         "neff_ratio": float(g.neff_ratio.mean()),
                         "exec_loss_rate": float(g.exec_loss_rate.mean()) if "exec_loss_rate" in g else float("nan")})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "s7_sensitivity.csv", index=False)
    say(df.round(3).to_string(index=False))
    say()


# ------------------------------------------------------------------- S8
def s8_queueing(m: pd.DataFrame) -> None:
    say("=" * 100)
    say("S8  finite-source M/M/K//N vs Erlang-C vs DES queueing")
    say("=" * 100)
    spec = [("M02 (N=6, 3 bays, 500 kW)", "REV_D055", 6, 3, 500.0, 3, 0.55),
            ("M05_C2 (N=6, 2 bays, 350 kW)", "M05_C2", 6, 2, 350.0, 3, 0.55),
            ("M06_C1 (N=6, 1 bay, 1000 kW)", "M06_C1", 6, 1, 1000.0, 3, 0.55),
            ("M05b (N=6, 1 bay, 350 kW)", "M05b_UNST", 6, 1, 350.0, 3, 0.55),
            ("M01 (N=10, 3 bays, 500 kW)", "M01_BASE10", 10, 3, 500.0, 4, 0.50)]
    rows = []
    for label, cfgname, N, C, Pc, Bst, rho in spec:
        cfg = ExpConfig(config_id=0, N=N, C=C, P_c=Pc, B_stock=Bst, rho_D=rho,
                        fast_mode=True, H=16, K=20)
        b = compute_bounds(cfg)
        fs = finite_source_bounds(cfg)
        g = m[(m.config == cfgname) & (m.scheduler == "B5")]
        rows.append({
            "config": label, "N": N, "K_c": C,
            "erlang_wq": b.wq_analytic, "erlang_rho": b.rho,
            "finite_wq": fs.wq, "finite_rho_eff": fs.rho_eff,
            "finite_p_wait": fs.p_wait,
            "des_wq_mean": float(g.wq_mean.mean()) if len(g) else float("nan"),
            "des_wq_p90": float(g.wq_p90.mean()) if len(g) else float("nan"),
            "erlang_f_queue": b.wq_analytic / ((cfg.deg.soc_hi - cfg.deg.soc_lo) * cfg.deg.E_r / cfg.dist.e_cycle_mu * cfg.cyc_time),
            "finite_f_queue": fs.wq / ((cfg.deg.soc_hi - cfg.deg.soc_lo) * cfg.deg.E_r / cfg.dist.e_cycle_mu * cfg.cyc_time),
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "s8_queueing.csv", index=False)
    say(df.round(4).to_string(index=False))
    say()


# ------------------------------------------------------------------- S9
def s9_repro(m: pd.DataFrame) -> None:
    say("=" * 100)
    say("S9  reproducibility cross-check: ERX_N100 (new code path) vs frozen revision runs")
    say("=" * 100)
    pairs = [("B5", "REV_D055", "ERX_N100"), ("B2", "REV_M02", "ERX_N100"),
             ("B4", "REV_M02", "ERX_N100")]
    rows = []
    for sch, old_cfg, new_cfg in pairs:
        a = m[(m.config == old_cfg) & (m.scheduler == sch)].set_index("rep")
        b = m[(m.config == new_cfg) & (m.scheduler == sch)].set_index("rep")
        common = a.index.intersection(b.index)
        if not len(common):
            continue
        da = a.loc[common, "shift_tons"].to_numpy()
        db = b.loc[common, "shift_tons"].to_numpy()
        diff = np.abs(da - db)
        rows.append({"scheduler": sch, "n_pairs": len(common),
                     "exact_match_frac": float((diff < 1e-9).mean()),
                     "mean_abs_diff_t": float(diff.mean()),
                     "max_abs_diff_t": float(diff.max()),
                     "mean_old": float(da.mean()), "mean_new": float(db.mean())})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "s9_reproducibility.csv", index=False)
    say(df.round(4).to_string(index=False))
    say("Note: step-level solver timeouts (5 s wall clock) can flip between runs, so a")
    say("small share of non-identical replications is expected and is documented in the")
    say("manuscript's reproducibility section; the mean shift is the reported quantity.")
    say()


# ------------------------------------------------------------------- S10
def s10_validity_domain(m: pd.DataFrame, solve: pd.DataFrame) -> None:
    """Certificate validity domain recomputed on the scale the MILP enforces.

    The MILP constraint is mu_h - kappa*sigma_ub,h >= D_h with D_h = D_shift/6
    (horizon scale). Multiplying by 6 gives 6*mu_h - 6*kappa*sigma_ub,h >= D_shift,
    i.e. the standard deviation must scale by 6, NOT by sqrt(6). The earlier
    offline analysis used the sqrt(6) convention, which is only valid if the six
    horizons of a shift are independent; the DES contradicts that (shared lane,
    persistent queue and battery states), so the sqrt(6) margins are optimistic.
    """
    say("=" * 100)
    say("S10  certificate validity domain at the horizon scale actually enforced")
    say("=" * 100)
    rows = []
    cant = solve[solve["scheduler"].isin(["B5", "B5_T1", "B5_AD", "B5_TS", "B5_FIN", "B5_CAL"])
                 & solve["mu_X_model"].notna()]
    for (src, cfg, sch), g in cant.groupby(["source", "config", "scheduler"]):
        mu = g["mu_X_model"].astype(float)
        sd = g["sigma_ub_model"].astype(float)
        D_h = g["D_horizon"].astype(float)
        sc = g["slack_c"].astype(float)
        if "cert_margin" in g and g["cert_margin"].notna().any():
            margin_h = g["cert_margin"].astype(float)
            kappa = float("nan")
        else:
            # recover kappa from the binding rows: slack_c = D_h - mu + kappa*sd
            bind = sc > 1e-6
            if bind.any():
                kappa = float(((sc[bind] - D_h[bind] + mu[bind]) / sd[bind]).median())
            else:
                kappa = 3.0
            margin_h = mu - kappa * sd - D_h
        D_shift = D_h * 6.0
        rows.append({
            "source": src, "config": cfg, "scheduler": sch, "steps": len(g),
            "kappa": kappa,
            "frac_steps_certified": float((margin_h >= -1e-6).mean()),
            "mean_margin_h": float(margin_h.mean()),
            "mean_margin_shift_x6": float((6.0 * margin_h).mean()),
            "mean_margin_shift_sqrt6": float((6.0 * mu - math.sqrt(6.0) * kappa * sd - D_shift).mean()),
        })
    df = pd.DataFrame(rows).sort_values(["config", "scheduler"])
    df.to_csv(OUT / "s10_validity_domain.csv", index=False)
    say(df.round(3).to_string(index=False))
    say("Reading: mean_margin_shift_x6 is the shift-scale margin consistent with the")
    say("constraint the MILP enforces; mean_margin_shift_sqrt6 is the earlier offline")
    say("convention (sqrt(6) standard-deviation scaling) and is optimistic whenever the")
    say("six horizons of a shift are positively correlated.")
    say()


# ------------------------------------------------------------------- S11
def s11_calibrated(m: pd.DataFrame, solve: pd.DataFrame) -> None:
    """Moment-calibrated certificate: issuance and empirical coverage by target."""
    say("=" * 100)
    say("S11  moment-calibrated certificate (B5_CAL): issuance vs empirical coverage")
    say("=" * 100)
    rows = []
    for cfg in sorted(set(m[m.config.str.startswith("ERX_CAL")].config)):
        for sch in sorted(set(m[m.config == cfg].scheduler)):
            g = m[(m.config == cfg) & (m.scheduler == sch)]
            s = solve[(solve.config == cfg) & (solve.scheduler == sch)]
            if not len(g):
                continue
            n = len(g)
            k = int(g.covered.sum())
            lo, hi = wilson(k, n)
            row = {"config": cfg, "scheduler": sch, "n": n,
                   "D_target": float(g.D_target.mean()),
                   "tons_mean": float(g.shift_tons.mean()),
                   "coverage": k / n, "wilson_lo": lo, "wilson_hi": hi,
                   "cycles_eol": float(g.cycles_eol.mean())}
            if len(s) and "cert_issued" in s:
                row["cert_issued_rate"] = float(s["cert_issued"].astype(bool).mean())
                row["mean_cert_margin_h"] = float(s["cert_margin"].mean())
                row["sigma_ub_over_sigma_x"] = float((s["sigma_ub_model"] / s["sigma_x_model"]).mean())
            rows.append(row)
    df = pd.DataFrame(rows)
    if not len(df):
        say("no calibrated-certificate runs present yet (ERX_CALD* pending)")
        say()
        return
    df = df.sort_values(["scheduler", "D_target"])
    df.to_csv(OUT / "s11_calibrated.csv", index=False)
    say(df.round(4).to_string(index=False))
    say()
    # paired contrast B5 vs B5_CAL on identical held-out seeds at rho_D = 0.55
    a = m[(m.config == "ERX_CALD055") & (m.scheduler == "B5")].set_index("rep")
    b = m[(m.config == "ERX_CALD055") & (m.scheduler == "B5_CAL")].set_index("rep")
    common = a.index.intersection(b.index)
    if len(common) >= 5:
        r = paired(a.loc[common, "shift_tons"].to_numpy(), b.loc[common, "shift_tons"].to_numpy())
        r["contrast"] = "B5 - B5_CAL (held-out seeds, rho_D=0.55)"
        r["n"] = len(common)
        r["cov_B5"] = float(a.loc[common, "covered"].mean())
        r["cov_B5_CAL"] = float(b.loc[common, "covered"].mean())
        pd.DataFrame([r]).to_csv(OUT / "s11_paired.csv", index=False)
        say(pd.DataFrame([r])[["contrast", "n", "delta", "ci_lo", "ci_hi", "p_t",
                              "p_wilcoxon", "cov_B5", "cov_B5_CAL"]].round(4).to_string(index=False))
        say()


def s13_calibration_factors(m: pd.DataFrame) -> None:
    """Measured simulated/modelled moment ratios: the constants used by B5_CAL."""
    say("S13  measured simulated-to-modelled moment ratios (calibration constants for B5_CAL)")
    b5 = m[(m.scheduler == "B5") & m["mu_X_model_mean"].notna() & m["emp_window_mean"].notna()]
    rows = []
    for name, sub in (("REV_D055 (base config, calibration set seeds 2001-2030)",
                       b5[b5.config == "REV_D055"]),
                      ("frozen target sweep (REV_D055-D095)", b5[b5.config.str.startswith("REV_D")]),
                      ("all frozen B5 configurations", b5)):
        if not len(sub):
            continue
        mu_e, mu_m = float(sub.emp_window_mean.mean()), float(sub.mu_X_model_mean.mean())
        sd_e = math.sqrt(float(sub.emp_window_var.mean()))
        sd_m = math.sqrt(float(sub.v_var_model_mean.mean()))
        rows.append({"set": name, "n_runs": len(sub), "mu_emp": mu_e, "mu_model": mu_m,
                     "mu_ratio": mu_e / mu_m, "mu_overstatement_pct": 100.0 * (mu_m / mu_e - 1.0),
                     "sd_emp": sd_e, "sd_model": sd_m, "sd_ratio": sd_e / sd_m})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "s13_calibration_factors.csv", index=False)
    say(df.round(4).to_string(index=False))
    say(f"B5_CAL constants in baselines.py: moment_mu_scale="
        f"{baselines.PRESETS['B5_CAL']['moment_mu_scale']}, moment_sd_scale="
        f"{baselines.PRESETS['B5_CAL']['moment_sd_scale']}")
    base = df.iloc[0]
    say(f"consistency: |mu_scale - base ratio| = "
        f"{abs(baselines.PRESETS['B5_CAL']['moment_mu_scale'] - base.mu_ratio):.4f}; "
        f"|sd_scale - base ratio| = "
        f"{abs(baselines.PRESETS['B5_CAL']['moment_sd_scale'] - base.sd_ratio):.4f}")
    say()


def s14_wdeg_mechanism() -> None:
    """Charging-session consolidation behind the w_deg life/throughput trade-off (referee 1, point 5)."""
    import glob
    say("S14  degradation-weight mechanism: sessions, depth of discharge, queue and availability")
    rows = []
    for cfg, w in (("PAR_w0", 0.0), ("PAR_w01", 0.1), ("M02_BASE6", 0.5),
                   ("PAR_w1", 1.0), ("PAR_w2", 2.0)):
        fs = sorted(glob.glob(str(DATA / "runs" / f"{cfg}_B5_rep*.json")))
        if not fs:
            continue
        acc = {k: [] for k in ("tons", "cover", "life", "wq_p90", "neff", "dod", "crate", "sess")}
        for fp in fs:
            j = json.loads(Path(fp).read_text(encoding="utf-8"))
            mt = j["metrics"]
            acc["tons"].append(mt["shift_tons"])
            acc["cover"].append(mt["covered"])
            acc["life"].append(mt["cycles_eol"])
            acc["wq_p90"].append(mt["wq_p90"])
            acc["neff"].append(mt["neff_ratio"])
            bo = j["battery_obs"]
            acc["dod"].append(np.mean([b["DoD_avg"] for b in bo]))
            acc["crate"].append(np.mean([b["C_rate_avg"] for b in bo]))
            n_truck = len(bo)
            acc["sess"].append(sum(1 for q in j["queue_times"] if q["mode"] == "chg") / n_truck)
        rows.append({"config": cfg, "w_deg": w, "n": len(fs),
                     "tons_mean": np.mean(acc["tons"]), "coverage": np.mean(acc["cover"]),
                     "cycles_eol": np.mean(acc["life"]), "wq_p90": np.mean(acc["wq_p90"]),
                     "neff_ratio": np.mean(acc["neff"]), "dod_avg": np.mean(acc["dod"]),
                     "crate_avg": np.mean(acc["crate"]), "chg_sessions_per_truck": np.mean(acc["sess"])})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "s14_wdeg_mechanism.csv", index=False)
    say(df.round(4).to_string(index=False))
    if len(df) >= 2:
        w0, w01 = df[df.w_deg == 0.0].iloc[0], df[df.w_deg == 0.1].iloc[0]
        say(f"w_deg 0 -> 0.1: sessions/truck {w0.chg_sessions_per_truck:.2f} -> "
            f"{w01.chg_sessions_per_truck:.2f}, DoD {w0.dod_avg:.3f} -> {w01.dod_avg:.3f}, "
            f"queue p90 {w0.wq_p90:.2f} -> {w01.wq_p90:.2f} min, N_eff ratio {w0.neff_ratio:.3f} -> "
            f"{w01.neff_ratio:.3f}, throughput {w0.tons_mean:.1f} -> {w01.tons_mean:.1f} t/shift, "
            f"life {w0.cycles_eol:.0f} -> {w01.cycles_eol:.0f} cycles")
        tail = df[df.w_deg >= 0.1]
        say(f"w_deg >= 0.1 spread: throughput {tail.tons_mean.min():.1f}-{tail.tons_mean.max():.1f} "
            f"t/shift, life {tail.cycles_eol.min():.0f}-{tail.cycles_eol.max():.0f} cycles")
    say()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    m = load_metrics()
    solve = load_solve()
    say(f"loaded {len(m)} run-metric rows, {len(solve)} solve-step rows")
    s1_certificate(solve)
    s2_s3_variants(m, solve)
    s4_terminal_soc()
    s5_independence()
    s6_n100(m)
    s7_sensitivity(m)
    s8_queueing(m)
    s9_repro(m)
    s10_validity_domain(m, solve)
    s11_calibrated(m, solve)
    s13_calibration_factors(m)
    s14_wdeg_mechanism()
    REPORT.write_text("\n".join(_lines), encoding="utf-8")
    print(f"\nreport written to {REPORT}")


if __name__ == "__main__":
    main()
