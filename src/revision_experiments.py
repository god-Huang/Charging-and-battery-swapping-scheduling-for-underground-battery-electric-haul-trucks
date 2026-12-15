"""revision_experiments.py -- Major-revision campaign (E1-E8) + analyses.

Responds to review_extracted.md P0/P1 items. ALL numbers are produced by real
DES+MILP runs (simpy 4.1.2 / scipy 1.18.1 HiGHS) or deterministic offline
computation from stored run data. Single new code_hash for the whole campaign;
the frozen 870-run campaign (data/runs/, hash 2d3a891bbd10f753) is NOT touched.

Experiments
  E1  D_target scan on M02 (rho_D 0.55..0.95, 9 points x 30 reps, B5 cantelli)
  E2  B6 safety-margin baselines (deterministic MILP, D*(1+delta), delta 5/10/20%)
  E3  plan-vs-execution throughput decomposition (B2, B5; +B6 descriptive)
  E4  degradation-coefficient +/-20% sensitivity (offline)
  E5  N scan (N=8/12/14, B5, M02 otherwise; +N=6/10 anchors)
  E6  model moments vs empirical moments + coverage sensitivity (9 configs re-run)
  E7  lane-capacity throughput upper bound vs trivial fault-only bound (offline)
  E8  30-s solver time-limit robustness for B5 vs B2 on M02
  plus: certificate validity domain (D-1), B4-vs-PAR_w0 paired isolation (C-3),
        haul-cycle consistency check (B-2), two life definitions (D-4),
        cross-version reproducibility audit.

CRN: every M02-family entry uses config_id=2 -> seed=2000+rep, identical DES
random streams across E1/E2/E3/E5/E8 and the B4/PAR_w0 isolation; re-runs of
other configs keep their original config_id/seed.

Usage (bash/msys, forward slashes):
  python src/revision_experiments.py --smoke
  python src/revision_experiments.py --jobs 6                 # full campaign (resumable)
  python src/revision_experiments.py --aggregate-only
  python src/revision_experiments.py --analyze-only
  python src/revision_experiments.py --verify --seed 2001 [--scheduler B5]
  python src/revision_experiments.py --verify-auto            # timeout-free runs
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ExpConfig, DegConfig, PROJECT_ROOT  # noqa: E402
from degradation import ah_eol  # noqa: E402
from queueing_bounds import compute_bounds, lane_throughput_upper_bound  # noqa: E402
from run_experiments import run_one, _versions, _code_hash, _json_default  # noqa: E402
from stats_utils import (paired_test, holm_correction, wilson_ci, mcnemar_test,  # noqa: E402
                         mean_ci, load_runs, PRIMARY_ENDPOINT)

DATA = PROJECT_ROOT / "data"
REV = DATA / "revision"
REV_RUNS = REV / "runs"
RESULTS = PROJECT_ROOT / "results"
TABLES = RESULTS / "tables"
log = logging.getLogger("revision")

# metrics that depend on wall-clock solver cutoffs / machine load and are
# therefore EXCLUDED from the reproducibility hash (documented; result metrics
# are all included).
TIMING_KEYS = {"n_timeouts", "solve_sec_median"}


# --------------------------------------------------------------------- spec
def campaign_spec() -> list[dict]:
    base = yaml.safe_load((PROJECT_ROOT / "configs" / "main.yaml").read_text(encoding="utf-8"))["base"]
    entries: list[dict] = []

    def add(name, cid, overrides, scheds, reps=30):
        entries.append({"name": name, "config_id": cid, "base": base,
                        "overrides": overrides, "schedulers": scheds, "reps": reps})

    # E1: D_target scan (CRN across points: config_id=2)
    for rho in (0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95):
        add(f"REV_D{int(round(rho*100)):03d}", 2, {"rho_D": rho}, ["B5"])
    # E2: B6 safety-margin baselines (paired with REV_D055 B5)
    add("REV_B6", 2, {}, ["B6_d05", "B6_d10", "B6_d20"])
    # E3: B2 re-run (plan-exec) + B4 re-run (B4/PAR_w0 isolation, life defs)
    add("REV_M02", 2, {}, ["B2", "B4"])
    # C-3 isolation: deg_aware=True with w_deg=0 (== PAR_w0 definition) on M02 seeds
    add("REV_W0", 2, {"w_deg": 0.0}, ["B5"])
    # E5: N scan
    for n in (8, 12, 14):
        add(f"REV_N{n:02d}", 2, {"N": n}, ["B5"])
    # E6 / certificate validity domain: re-run B5 on the frozen cantelli configs
    add("M01_BASE10", 1, {"N": 10, "B_stock": 4, "rho_D": 0.5}, ["B5"])
    add("M07_FAULT", 7, {"dist": {"mtbf_h": 30.0}}, ["B5"])
    add("M08_ACCEL", 8, {"deg": {"regime": "accelerated"}}, ["B5"])
    add("M09a_EPS005", 9, {"epsilon": 0.05}, ["B5"])
    add("M09b_EPS020", 10, {"epsilon": 0.20}, ["B5"])
    add("M05_C2", 20, {"C": 2, "P_c": 350.0}, ["B5"])
    add("M06_C1", 21, {"C": 1, "P_c": 1000.0, "S": 2, "tau_s": 3.0, "B_stock": 4}, ["B5"])
    add("M05b_UNST", 22, {"C": 1, "P_c": 350.0}, ["B5"])
    # E8: 30-s time limit robustness (B5 vs B2, M02)
    add("REV_T30", 2, {"time_limit": 30.0}, ["B5", "B2"])
    return entries


def make_cfg(entry: dict) -> ExpConfig:
    kw = dict(entry["base"])
    kw.update(entry["overrides"])
    kw["config_id"] = entry["config_id"]
    kw["name"] = entry["name"]
    kw["reps"] = entry["reps"]
    return ExpConfig(**kw)


def _worker(args: tuple) -> dict:
    cfg_d, sched, rep = args
    cfg = ExpConfig(**cfg_d)
    return run_one(cfg, sched, rep, runs_dir=REV_RUNS, extended=True)


def expand_jobs(only: list[str] | None, reps: int | None) -> list[tuple]:
    jobs = []
    for e in campaign_spec():
        if only and e["name"] not in only:
            continue
        cfg = make_cfg(e)
        r = reps or e["reps"]
        for s in e["schedulers"]:
            for rep in range(1, r + 1):
                jobs.append((cfg.to_dict(), s, rep))
    return jobs


def run_campaign(jobs: int, only: list[str] | None, reps: int | None) -> None:
    REV_RUNS.mkdir(parents=True, exist_ok=True)
    all_jobs = expand_jobs(only, reps)
    todo = []
    for cfg_d, s, rep in all_jobs:
        fp = REV_RUNS / f"{cfg_d['name']}_{s}_rep{rep:03d}.json"
        if fp.exists():
            try:
                if json.loads(fp.read_text(encoding="utf-8")).get("status") == "ok":
                    continue
            except json.JSONDecodeError:
                pass
        todo.append((cfg_d, s, rep))
    meta = {"start_utc": datetime.now(timezone.utc).isoformat(),
            "code_hash": _code_hash(), "versions": _versions(),
            "n_jobs_total": len(all_jobs), "n_pending": len(todo), "workers": jobs,
            "seed_scheme": "config_id*1000+rep; M02-family config_id=2 (CRN)",
            "solver": "HiGHS via scipy.optimize.milp; time_limit=5s (30s for REV_T30); mip_rel_gap=0.01; threads=1"}
    (REV / "campaign_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("revision campaign: %d jobs total, %d pending, workers=%d, code_hash=%s",
             len(all_jobs), len(todo), jobs, meta["code_hash"])
    t0 = time.perf_counter()
    done = 0
    if jobs <= 1:
        for j in todo:
            r = _worker(j)
            done += 1
            log.info("[%d/%d] %s %s rep%d %.1fs tons=%.0f", done, len(todo),
                     r["config_name"], r["scheduler"], r["rep"], r["wall_sec"],
                     r["metrics"]["shift_tons"])
    else:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            futs = {ex.submit(_worker, j): j for j in todo}
            for fut in as_completed(futs):
                j = futs[fut]
                try:
                    r = fut.result()
                    done += 1
                    if done % 15 == 0 or done == len(todo):
                        log.info("[%d/%d] elapsed %.0fs | last %s %s rep%d %.1fs tons=%.0f",
                                 done, len(todo), time.perf_counter() - t0,
                                 r["config_name"], r["scheduler"], r["rep"],
                                 r["wall_sec"], r["metrics"]["shift_tons"])
                except Exception:
                    log.exception("job failed: %s", j)
    meta["end_utc"] = datetime.now(timezone.utc).isoformat()
    meta["wall_sec"] = time.perf_counter() - t0
    (REV / "campaign_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("campaign wall = %.0f s (%.1f min)", meta["wall_sec"], meta["wall_sec"] / 60)


# ---------------------------------------------------------------- aggregate
def aggregate() -> pd.DataFrame:
    files = sorted(REV_RUNS.glob("*.json"))
    if not files:
        log.warning("no revision runs to aggregate")
        return pd.DataFrame()
    thr, batt, solve, queue, metrics, logrows = [], [], [], [], [], []
    hashes = set()
    for fp in files:
        d = json.loads(fp.read_text(encoding="utf-8"))
        if d.get("status") != "ok":
            log.warning("skip non-ok run %s", fp.name)
            continue
        keys = {"config": d["config_name"], "config_id": d["config_id"],
                "scheduler": d["scheduler"], "rep": d["rep"]}
        m = d["metrics"]
        hashes.add(d["code_hash"])
        thr.append({**keys, "shift_tons": m["shift_tons"], "D_target": m["D_target"],
                    "covered": m["covered"], "ss_tons": m["ss_tons"]})
        for b in d["battery_obs"]:
            batt.append({**keys, **b})
        for s in d["solve_times"]:
            solve.append({**keys, **s})
        for q in d["queue_times"]:
            queue.append({**keys, **q})
        metrics.append({**keys, "seed": d["seed"], "wall_sec": d["wall_sec"],
                        "code_hash": d["code_hash"], **m})
        logrows.append({k: d[k] for k in ("config_id", "config_name", "scheduler",
                                          "rep", "seed", "start_utc", "end_utc",
                                          "wall_sec", "status", "code_hash", "versions")})
    REV.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(thr).to_csv(REV / "throughput.csv", index=False)
    pd.DataFrame(batt).to_csv(REV / "battery_life.csv", index=False)
    pd.DataFrame(solve).to_csv(REV / "solve_times.csv", index=False)
    pd.DataFrame(queue).to_csv(REV / "queue_times.csv", index=False)
    mdf = pd.DataFrame(metrics)
    mdf.to_csv(REV / "metrics.csv", index=False)
    with (REV / "run_log.jsonl").open("w", encoding="utf-8") as f:
        for r in logrows:
            f.write(json.dumps(r, ensure_ascii=False, default=_json_default) + "\n")
    if len(hashes) != 1:
        log.error("MULTIPLE code hashes in revision campaign: %s", hashes)
    else:
        log.info("aggregated %d runs, single code_hash %s", len(files), hashes.pop())
    return mdf


# ----------------------------------------------------------------- helpers
def _write(df: pd.DataFrame, name: str) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / f"{name}.csv", index=False)
    log.info("wrote %s (%d rows)", name, len(df))


def _families_from_tests(tests: list[dict], family_meta: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for fid, meta in family_meta.items():
        members = [t for t in tests if t.get("family_id") == fid]
        rows.append({"family_id": fid, **meta, "m": len(members),
                     "members": ";".join(f"{t.get('config','')}:{t.get('comparison','')}:{t.get('metric','')}"
                                          for t in members)})
    return pd.DataFrame(rows)


def _holm_family(tests: list[dict], fid: str) -> None:
    adj = holm_correction([t["pval"] if np.isfinite(t["pval"]) else 1.0 for t in tests])
    for t, a in zip(tests, adj):
        t["pval_holm"] = a
        t["family_id"] = fid
        t["family_size"] = len(tests)
        t["significant"] = bool(a < 0.05)


def _rev_pair(mdf: pd.DataFrame, name_a: str, sch_a: str, name_b: str, sch_b: str,
              metric: str) -> tuple[np.ndarray, np.ndarray]:
    a = mdf[(mdf.config == name_a) & (mdf.scheduler == sch_a)].set_index("rep")[metric]
    b = mdf[(mdf.config == name_b) & (mdf.scheduler == sch_b)].set_index("rep")[metric]
    common = a.index.intersection(b.index)
    return a.loc[common].to_numpy(float), b.loc[common].to_numpy(float)


def _cfg_of(mdf: pd.DataFrame, name: str) -> ExpConfig:
    fp = REV_RUNS / f"{name}_B5_rep001.json"
    if not fp.exists():
        fp = next(REV_RUNS.glob(f"{name}_*_rep001.json"))
    return ExpConfig(**json.loads(fp.read_text(encoding="utf-8"))["config"])


# --------------------------------------------------------------------- E1
def analysis_dscan(mdf: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rho in (0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95):
        name = f"REV_D{int(round(rho*100)):03d}"
        g = mdf[(mdf.config == name) & (mdf.scheduler == "B5")]
        if not len(g):
            continue
        cfg = _cfg_of(mdf, name)
        n = len(g)
        succ = int((g.shift_tons >= cfg.D_shift).sum())
        lo, hi = wilson_ci(succ, n)
        m, clo, chi, sd = mean_ci(g.shift_tons.to_numpy())
        bp_l = float(stats.binomtest(succ, n, p=0.90, alternative="less").pvalue)
        rows.append({"rho_D": rho, "D_target": cfg.D_shift, "n": n, "successes": succ,
                     "p_hat": succ / n, "wilson_lo": lo, "wilson_hi": hi,
                     "mean_tons": m, "ci_lo": clo, "ci_hi": chi, "sd_tons": sd,
                     "binom_p_less_0.90": bp_l,
                     "under_covered": bool(succ / n < 0.90 and bp_l < 0.05),
                     "normal_cross_D": m - stats.norm.ppf(0.90) * sd})
    df = pd.DataFrame(rows).sort_values("D_target").reset_index(drop=True)
    # intersection of P_hat with 1-eps = 0.90 (linear interpolation)
    cross = float("nan")
    for i in range(1, len(df)):
        p0, p1 = df.p_hat[i - 1], df.p_hat[i]
        if p0 >= 0.90 > p1:
            d0, d1 = df.D_target[i - 1], df.D_target[i]
            cross = d0 + (0.90 - p0) * (d1 - d0) / (p1 - p0)
            break
    df.attrs["cross_D"] = cross
    lo_cross = float("nan")
    for i in range(1, len(df)):
        p0, p1 = df.wilson_lo[i - 1], df.wilson_lo[i]
        if p0 >= 0.90 > p1:
            d0, d1 = df.D_target[i - 1], df.D_target[i]
            lo_cross = d0 + (0.90 - p0) * (d1 - d0) / (p1 - p0)
            break
    summary = pd.DataFrame([{"quantity": "P_hat crosses 0.90 at D (t/shift)", "value": cross,
                             "rho_D_equivalent": cross / 3150.0},
                            {"quantity": "Wilson-lo crosses 0.90 at D (t/shift)", "value": lo_cross,
                             "rho_D_equivalent": lo_cross / 3150.0},
                            {"quantity": "frozen calibrated D (rho_D=0.55)", "value": 1732.5,
                             "rho_D_equivalent": 0.55}])
    _write(df, "rev_e1_dscan")
    _write(summary, "rev_e1_dscan_crossing")
    return df


# --------------------------------------------------------------------- E2
def analysis_b6(mdf: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    rows, tests = [], []
    b5 = mdf[(mdf.config == "REV_D055") & (mdf.scheduler == "B5")]
    m5, lo5, hi5, _ = mean_ci(b5.shift_tons.to_numpy())
    rows.append({"scheduler": "B5", "delta": 0.0, "n": len(b5),
                 "tons_mean": m5, "tons_ci_lo": lo5, "tons_ci_hi": hi5,
                 "sr_mean": b5.sr_combined.mean(), "p_hat": b5.covered.mean(),
                 "d_tons_vs_B5": 0.0, "p_raw_tons": float("nan"), "p_holm_tons": float("nan"),
                 "dz_tons": float("nan"), "d_sr_vs_B5": 0.0, "p_holm_sr": float("nan"),
                 "mcnemar_p_coverage": float("nan")})
    fam_tons, fam_sr, fam_cov = [], [], []
    for delta, sch in ((0.05, "B6_d05"), (0.10, "B6_d10"), (0.20, "B6_d20")):
        g = mdf[(mdf.config == "REV_B6") & (mdf.scheduler == sch)]
        if not len(g):
            continue
        m, lo, hi, _ = mean_ci(g.shift_tons.to_numpy())
        a, b = _rev_pair(mdf, "REV_D055", "B5", "REV_B6", sch, "shift_tons")
        tt = paired_test(a, b, "greater")   # H: B5 > B6 (primary endpoint)
        tt.update(config="M02", comparison=f"B5_vs_{sch}", metric="shift_tons",
                  endpoint_class="primary")
        fam_tons.append(tt)
        a, b = _rev_pair(mdf, "REV_D055", "B5", "REV_B6", sch, "sr_combined")
        ts = paired_test(a, b, "less")
        ts.update(config="M02", comparison=f"B5_vs_{sch}", metric="sr_combined",
                  endpoint_class="exploratory")
        fam_sr.append(ts)
        ca, cb = _rev_pair(mdf, "REV_D055", "B5", "REV_B6", sch, "covered")
        mc = mcnemar_test(ca, cb)
        mc.update(config="M02", comparison=f"B5_vs_{sch}", metric="coverage",
                  endpoint_class="exploratory")
        fam_cov.append(mc)
        rows.append({"scheduler": sch, "delta": delta, "n": len(g),
                     "tons_mean": m, "tons_ci_lo": lo, "tons_ci_hi": hi,
                     "sr_mean": g.sr_combined.mean(), "p_hat": g.covered.mean(),
                     "d_tons_vs_B5": tt["mean_diff"], "p_raw_tons": tt["pval"],
                     "p_holm_tons": float("nan"), "dz_tons": tt["effect_size_dz"],
                     "tons_diff_ci_lo": tt["ci_lo"], "tons_diff_ci_hi": tt["ci_hi"],
                     "d_sr_vs_B5": ts["mean_diff"], "p_holm_sr": float("nan"),
                     "mcnemar_p_coverage": mc["pval"]})
    _holm_family(fam_tons, "E2-B6-shift_tons")
    _holm_family(fam_sr, "E2-B6-sr_combined")
    _holm_family(fam_cov, "E2-B6-coverage")
    for t in fam_tons:
        for r in rows:
            if r["scheduler"] == t["comparison"].replace("B5_vs_", ""):
                r["p_holm_tons"] = t["pval_holm"]
    for t in fam_sr:
        for r in rows:
            if r["scheduler"] == t["comparison"].replace("B5_vs_", ""):
                r["p_holm_sr"] = t["pval_holm"]
    tests = fam_tons + fam_sr + fam_cov
    df = pd.DataFrame(rows)
    _write(df, "rev_e2_b6")
    return df, tests


# --------------------------------------------------------------------- E3
def analysis_plan_exec(mdf: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    rows, tests = [], []
    groups = [("B2", "REV_M02", "B2"), ("B5", "REV_D055", "B5"),
              ("B6_d05", "REV_B6", "B6_d05"), ("B6_d10", "REV_B6", "B6_d10"),
              ("B6_d20", "REV_B6", "B6_d20")]
    for label, name, sch in groups:
        g = mdf[(mdf.config == name) & (mdf.scheduler == sch)]
        if not len(g) or "plan_shift_tons" not in g:
            continue
        pm, plo, phi, _ = mean_ci(g.plan_shift_tons.to_numpy())
        em, elo, ehi, _ = mean_ci(g.shift_tons.to_numpy())
        lm, llo, lhi, _ = mean_ci(g.exec_loss_rate.to_numpy())
        sm, slo, shi, _ = mean_ci(g.plan_exec_ratio_step.to_numpy())
        rows.append({"scheduler": label, "n": len(g),
                     "plan_shift_tons": pm, "plan_ci_lo": plo, "plan_ci_hi": phi,
                     "exec_shift_tons": em, "exec_ci_lo": elo, "exec_ci_hi": ehi,
                     "exec_loss_rate": lm, "loss_ci_lo": llo, "loss_ci_hi": lhi,
                     "step_plan_exec_ratio": sm, "step_ratio_ci_lo": slo, "step_ratio_ci_hi": shi,
                     "D_target": g.D_target.mean(),
                     "plan_minus_D": pm - g.D_target.mean(),
                     "exec_minus_D": em - g.D_target.mean()})
    # paired: exec loss B5 vs B2 (is the +476 t an execution or planning effect?)
    a, b = _rev_pair(mdf, "REV_D055", "B5", "REV_M02", "B2", "exec_loss_rate")
    t = paired_test(a, b, "two-sided")
    t.update(config="M02", comparison="B5_vs_B2", metric="exec_loss_rate",
             endpoint_class="exploratory")
    _holm_family([t], "E3-exec_loss")
    tests.append(t)
    a, b = _rev_pair(mdf, "REV_D055", "B5", "REV_M02", "B2", "plan_shift_tons")
    t = paired_test(a, b, "greater")
    t.update(config="M02", comparison="B5_vs_B2", metric="plan_shift_tons",
             endpoint_class="exploratory")
    _holm_family([t], "E3-plan")
    tests.append(t)
    df = pd.DataFrame(rows)
    _write(df, "rev_e3_plan_exec")
    return df, tests


# --------------------------------------------------------------------- E4
def analysis_deg_sensitivity() -> pd.DataFrame:
    """Offline: ah_eol / cycles_eol under +/-20% on alpha, beta, p, q, Ea.

    Conditions: protocol nominal (DoD .6, C .5, 308K) & accelerated (.8, 1.0,
    318K) calibrations, plus the OBSERVED M02 B5/B4 exposure (frozen data) to
    test robustness of the -17..-23% life-reversal range.
    """
    deg0 = DegConfig()
    rated_Ah = deg0.E_r * 1000.0 / deg0.V_nom
    ahpc_nom = 51.0 * 1000.0 / deg0.V_nom     # 85 Ah per haul cycle
    bl = pd.read_csv(DATA / "battery_life.csv")
    obs = {}
    for sch, cid in (("B5", 2), ("B4", 2)):
        g = bl[(bl.config_id == cid) & (bl.scheduler == sch)]
        obs[sch] = (float(g.DoD_avg.mean()), float(g.C_rate_avg.mean()), float(g.T_avg.mean()),
                    float((g.Ah_total / g.n_cycles).mean()))
    rows = []
    conds = {"nominal_calib": (0.6, 0.5, 308.0), "accel_calib": (0.8, 1.0, 318.0),
             "observed_B5_M02": obs["B5"][:3], "observed_B4_M02": obs["B4"][:3]}
    for pname in ("alpha", "beta", "p", "q", "Ea"):
        for mult in (0.8, 1.0, 1.2):
            deg = replace(deg0, **{pname: getattr(deg0, pname) * mult})
            row = {"param": pname, "multiplier": mult, "value": getattr(deg, pname)}
            ae = {}
            for cname, (dod, cr, T) in conds.items():
                a = ah_eol(dod, cr, T, deg)
                ae[cname] = a
                row[f"ah_eol_{cname}"] = a
                row[f"cycles_haul_{cname}"] = a / ahpc_nom
                row[f"cycles_efc_{cname}"] = a / rated_Ah
            # life reversal B5 vs B4 under this coefficient set (observed exposure)
            haul_b5 = ae["observed_B5_M02"] / obs["B5"][3]
            haul_b4 = ae["observed_B4_M02"] / obs["B4"][3]
            efc_b5 = ae["observed_B5_M02"] / rated_Ah
            efc_b4 = ae["observed_B4_M02"] / rated_Ah
            row["life_pct_haul_B5vsB4"] = (haul_b5 - haul_b4) / haul_b4 * 100
            row["life_pct_efc_B5vsB4"] = (efc_b5 - efc_b4) / efc_b4 * 100
            row["in_minus17_23_range"] = bool(-23.0 <= row["life_pct_haul_B5vsB4"] <= -17.0)
            rows.append(row)
    df = pd.DataFrame(rows)
    _write(df, "rev_e4_deg_sensitivity")
    return df


# --------------------------------------------------------------------- E5
def analysis_nscan(mdf: pd.DataFrame) -> pd.DataFrame:
    rows = []
    pts = [(6, "REV_D055", "B5"), (8, "REV_N08", "B5"), (10, "M01_BASE10", "B5"),
           (12, "REV_N12", "B5"), (14, "REV_N14", "B5")]
    for n, name, sch in pts:
        g = mdf[(mdf.config == name) & (mdf.scheduler == sch)]
        if not len(g):
            continue
        cfg = _cfg_of(mdf, name)
        m, lo, hi, sd = mean_ci(g.shift_tons.to_numpy())
        succ = int((g.shift_tons >= cfg.D_shift).sum())
        wlo, whi = wilson_ci(succ, len(g))
        fix = int((g.shift_tons >= 1732.5).sum())
        rows.append({"N": n, "config": name, "n_reps": len(g),
                     "D_target_own": cfg.D_shift,
                     "tons_mean": m, "tons_ci_lo": lo, "tons_ci_hi": hi, "tons_sd": sd,
                     "tons_per_truck": m / n,
                     "neff_mean": g.neff_mean.mean(), "neff_ratio": g.neff_ratio.mean(),
                     "link_wait_min": g.link_wait_mean.mean(),
                     "sr_combined": g.sr_combined.mean(),
                     "p_hat_own_D": succ / len(g), "wilson_lo_own": wlo, "wilson_hi_own": whi,
                     "p_hat_fixed_D1732": fix / len(g),
                     "exec_loss_rate": g.exec_loss_rate.mean() if "exec_loss_rate" in g else float("nan"),
                     "solve_sec_median": g.solve_sec_median.mean(),
                     "timeout_frac": g.n_timeouts.sum() / g.n_solves.sum()})
    df = pd.DataFrame(rows).sort_values("N")
    _write(df, "rev_e5_nscan")
    return df


# --------------------------------------------------------------------- E6
def analysis_moments(mdf: pd.DataFrame) -> pd.DataFrame:
    """Model moments (at accepted plans) vs DES empirical moments, per config.

    Horizon-level (H*Delta=80 min) comparison is primary: empirical window
    throughput pooled over steady-state full-horizon steps and reps (law of
    total variance). Shift-level means compared via mu_shift = mu_horizon *
    (T_shift/(H*Delta)); the variance scaling var_shift ~ var_horizon*6 assumes
    6 independent horizons and is flagged as an approximation.
    """
    rows = []
    names = ["REV_D055", "M01_BASE10", "M07_FAULT", "M08_ACCEL", "M09a_EPS005",
             "M09b_EPS020", "M05_C2", "M06_C1", "M05b_UNST"]
    for name in names:
        g = mdf[(mdf.config == name) & (mdf.scheduler == "B5")]
        if not len(g) or g.mu_X_model_mean.isna().all():
            continue
        cfg = _cfg_of(mdf, name)
        scale = cfg.T_shift / (cfg.H * cfg.Delta)
        mu_m_h = float(g.mu_X_model_mean.mean())
        v_m_h = float(g.v_var_model_mean.mean())
        mu_e_h = float(g.emp_window_mean.mean())
        v_e_h = float(g.emp_window_var.mean() + g.emp_window_mean.var(ddof=1))
        mu_m_s, mu_e_s = mu_m_h * scale, float(g.shift_tons.mean())
        v_m_s = v_m_h * scale                      # independence approximation
        v_e_s = float(g.shift_tons.var(ddof=1))
        D = cfg.D_shift
        kappa = cfg.kappa

        def cantelli_bound(mu, var):
            if mu <= D:
                return 1.0
            return float(var / (var + (mu - D) ** 2))
        phat = float(g.covered.mean())
        rows.append({"config": name, "N": cfg.N, "epsilon": cfg.epsilon,
                     "D_shift": D, "n": len(g),
                     "mu_model_horizon": mu_m_h, "mu_emp_horizon": mu_e_h,
                     "mu_rel_err_horizon": (mu_m_h - mu_e_h) / mu_e_h,
                     "var_model_horizon": v_m_h, "var_emp_horizon": v_e_h,
                     "var_rel_err_horizon": (v_m_h - v_e_h) / v_e_h if v_e_h > 0 else float("nan"),
                     "mu_model_shift": mu_m_s, "mu_emp_shift": mu_e_s,
                     "mu_rel_err_shift": (mu_m_s - mu_e_s) / mu_e_s,
                     "var_model_shift_approx": v_m_s, "var_emp_shift": v_e_s,
                     "cantelli_viol_bound_model": cantelli_bound(mu_m_s, v_m_s),
                     "cantelli_viol_bound_emp": cantelli_bound(mu_e_s, v_e_s),
                     "observed_violation": 1 - phat,
                     "p_hat": phat,
                     "margin_model_shift": mu_m_s - kappa * math.sqrt(v_m_s) - D,
                     "margin_emp_shift": mu_e_s - kappa * math.sqrt(v_e_s) - D})
    df = pd.DataFrame(rows)
    _write(df, "rev_e6_moments")
    return df


# ------------------------------------------------------- certificate domain
def analysis_certificate(mdf: pd.DataFrame) -> pd.DataFrame:
    """Certificate validity domain (review D-1/P0-3): per-config f_queue model
    vs DES, availability model vs realized execution fraction, coverage verdict.

    f_queue_des = sum(queue wait) / (n_reps * N * T_ss)  [per-truck time fraction]
    exec_frac   = realized shift tons / planned shift-equivalent tons
    """
    frozen = load_runs(DATA)
    fq = pd.read_csv(DATA / "queue_times.csv")
    rows = []
    rerun = {"M02_BASE6": "REV_D055", "M01_BASE10": "M01_BASE10", "M07_FAULT": "M07_FAULT",
             "M08_ACCEL": "M08_ACCEL", "M09a_EPS005": "M09a_EPS005",
             "M09b_EPS020": "M09b_EPS020", "M05_C2": "M05_C2", "M06_C1": "M06_C1",
             "M05b_UNST": "M05b_UNST"}
    fcfgs = {}
    for fp in sorted((DATA / "runs").glob("*.json")):
        d = json.loads(fp.read_text(encoding="utf-8"))
        if d["config_name"] not in fcfgs:
            fcfgs[d["config_name"]] = ExpConfig(**d["config"])
    for name, cfg in fcfgs.items():
        if cfg.track == "saa":
            continue
        g = frozen[(frozen.config == name) & (frozen.scheduler == "B5")]
        if not len(g):
            continue
        b = compute_bounds(cfg)
        T_between = (cfg.deg.soc_hi - cfg.deg.soc_lo) * cfg.deg.E_r / cfg.dist.e_cycle_mu * cfg.cyc_time
        fq_raw = b.wq_analytic / T_between if math.isfinite(b.wq_analytic) else float("inf")
        fq_model = min(0.30, fq_raw if math.isfinite(fq_raw) else 0.30)
        q = fq[(fq.config_id == cfg.config_id) & (fq.scheduler == "B5")]
        qss = q[q.t_enter >= cfg.T_warm]
        nreps = q.rep.nunique()
        fq_des = float(qss.wq_min.sum() / (nreps * cfg.N * (cfg.T_shift - cfg.T_warm)))
        pf = cfg.dist.mttr_mean / (cfg.mtbf_min + cfg.dist.mttr_mean)
        avail_model = 1 - pf - fq_model
        phat = float(g.covered.mean())
        succ = int(g.covered.sum())
        lo, hi = wilson_ci(succ, len(g))
        target = 1 - cfg.epsilon
        bp_l = float(stats.binomtest(succ, len(g), p=target, alternative="less").pvalue)
        verdict = ("under-covered" if phat < target and bp_l < 0.05 else
                   "not rejected as under-covering" if lo >= target - 0.03 else
                   "inconclusive (n=30)")
        row = {"config": name, "N": cfg.N, "C": cfg.C, "P_c": cfg.P_c,
               "rho_charging": b.rho, "stable": b.stable, "epsilon": cfg.epsilon,
               "D_shift": cfg.D_shift, "p_hat_frozen": phat, "wilson_lo": lo,
               "verdict": verdict, "f_queue_model": fq_model,
               "f_queue_uncapped": fq_raw, "f_queue_cap_active": bool(fq_model >= 0.2999),
               "f_queue_des": fq_des, "f_queue_err": fq_model - fq_des,
               "p_fault_model": pf, "avail_model": avail_model,
               "tons_frozen": float(g.shift_tons.mean())}
        rname = rerun.get(name)
        if rname:
            rg = mdf[(mdf.config == rname) & (mdf.scheduler == "B5")]
            if len(rg) and not rg.plan_shift_tons.isna().all():
                exec_frac = float((rg.shift_tons / rg.plan_shift_tons).mean())
                row.update({
                    "plan_shift_tons": float(rg.plan_shift_tons.mean()),
                    "exec_frac_des": exec_frac,
                    "avail_gap": avail_model - exec_frac,
                    "frac_fault_des": float(rg.frac_fault.mean()),
                    "frac_chg_des": float(rg.frac_chg.mean()),
                    "frac_swp_des": float(rg.frac_swp.mean()),
                    "frac_idle_des": float(rg.frac_idle.mean()),
                    "link_wait_frac_des": float(rg.link_wait_frac.mean()),
                    "cycle_inflation_residual": (1 - exec_frac) - float(
                        rg.frac_fault.mean() + rg.frac_chg.mean() + rg.frac_swp.mean() +
                        rg.frac_idle.mean() + rg.link_wait_frac.mean()),
                    "mu_model_shift": float(rg.mu_X_model_mean.mean()) * cfg.T_shift / (cfg.H * cfg.Delta),
                    "mu_emp_shift": float(rg.shift_tons.mean()),
                    "p_hat_rerun": float(rg.covered.mean())})
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("rho_charging")
    _write(df, "rev_certificate_domain")
    return df


# --------------------------------------------------------------------- E7
def analysis_lane_ub() -> pd.DataFrame:
    frozen = load_runs(DATA)
    rows = []
    fcfgs = {}
    for fp in sorted((DATA / "runs").glob("*.json")):
        d = json.loads(fp.read_text(encoding="utf-8"))
        if d["config_name"] not in fcfgs:
            fcfgs[d["config_name"]] = ExpConfig(**d["config"])
    for name, cfg in fcfgs.items():
        g = frozen[(frozen.config == name) & (frozen.scheduler == "B5")]
        if not len(g):
            continue
        lane = lane_throughput_upper_bound(cfg)
        des = float(g.shift_tons.mean())
        binding = min({"trivial_fault": lane["trivial_ub"], "lane": lane["lane_ub"],
                       "loader": lane["loader_ub"], "dumper": lane["dumper_ub"]},
                      key=lambda k: {"trivial_fault": lane["trivial_ub"], "lane": lane["lane_ub"],
                                     "loader": lane["loader_ub"], "dumper": lane["dumper_ub"]}[k])
        rows.append({"config": name, "N": cfg.N,
                     "trivial_ub_fault_only": lane["trivial_ub"],
                     "lane_ub": lane["lane_ub"], "loader_ub": lane["loader_ub"],
                     "dumper_ub": lane["dumper_ub"], "combined_ub": lane["combined_ub"],
                     "bottleneck_link": lane["bottleneck_link"],
                     "occ_min_per_cycle": lane["occ_min"],
                     "des_mean": des,
                     "slack_trivial_pct": (lane["trivial_ub"] - des) / des * 100,
                     "slack_combined_pct": (lane["combined_ub"] - des) / des * 100,
                     "binding": binding,
                     "combined_holds": bool(lane["combined_ub"] >= des),
                     "lane_holds": bool(lane["lane_ub"] >= des)})
    df = pd.DataFrame(rows)
    _write(df, "rev_e7_lane_ub")
    return df


# --------------------------------------------------------------------- E8
def analysis_t30(mdf: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    rows, tests = [], []
    st = pd.read_csv(REV / "solve_times.csv")
    pairs = [("B5", "REV_D055", "REV_T30"), ("B2", "REV_M02", "REV_T30")]
    for sch, n5, n30 in pairs:
        g5 = mdf[(mdf.config == n5) & (mdf.scheduler == sch)]
        g30 = mdf[(mdf.config == n30) & (mdf.scheduler == sch)]
        if not len(g30):
            continue
        m5, l5, h5, _ = mean_ci(g5.shift_tons.to_numpy())
        m30, l30, h30, _ = mean_ci(g30.shift_tons.to_numpy())
        a, b = _rev_pair(mdf, n30, sch, n5, sch, "shift_tons")
        t = paired_test(a, b, "two-sided")
        t.update(config="M02", comparison=f"{sch}_30s_vs_5s", metric="shift_tons",
                 endpoint_class="primary")
        _holm_family([t], f"E8-{sch}-timelimit")
        tests.append(t)
        for lab, gg, cc in (("5s", g5, n5), ("30s", g30, n30)):
            ss = st[(st.config == cc) & (st.scheduler == sch)]
            to = ss[ss.status.str.contains("incumbent", na=False)]
            gaps = to.mip_gap.dropna()
            rows.append({"scheduler": sch, "time_limit": lab, "n": len(gg),
                         "tons_mean": gg.shift_tons.mean(),
                         "tons_ci_lo": mean_ci(gg.shift_tons.to_numpy())[1],
                         "tons_ci_hi": mean_ci(gg.shift_tons.to_numpy())[2],
                         "n_steps": len(ss), "timeout_frac": len(to) / max(1, len(ss)),
                         "gap_timeout_median": float(gaps.median()) if len(gaps) else float("nan"),
                         "gap_timeout_p90": float(gaps.quantile(0.9)) if len(gaps) else float("nan"),
                         "gap_timeout_max": float(gaps.max()) if len(gaps) else float("nan"),
                         "solve_sec_median": float(ss.solve_sec.median()),
                         "solve_sec_p95": float(ss.solve_sec.quantile(0.95)),
                         "diff_vs_other_limit": t["mean_diff"] if lab == "30s" else 0.0,
                         "p_two_sided": t["pval"] if lab == "30s" else float("nan"),
                         "diff_ci_lo": t["ci_lo"] if lab == "30s" else float("nan"),
                         "diff_ci_hi": t["ci_hi"] if lab == "30s" else float("nan")})
    # robustness of the A1 contrast: (B5-B2)_30s vs (B5-B2)_5s, paired by rep
    try:
        b5_30 = mdf[(mdf.config == "REV_T30") & (mdf.scheduler == "B5")].set_index("rep").shift_tons
        b2_30 = mdf[(mdf.config == "REV_T30") & (mdf.scheduler == "B2")].set_index("rep").shift_tons
        b5_5 = mdf[(mdf.config == "REV_D055") & (mdf.scheduler == "B5")].set_index("rep").shift_tons
        b2_5 = mdf[(mdf.config == "REV_M02") & (mdf.scheduler == "B2")].set_index("rep").shift_tons
        common = b5_30.index.intersection(b2_30.index).intersection(b5_5.index).intersection(b2_5.index)
        c30 = (b5_30.loc[common] - b2_30.loc[common]).to_numpy(float)
        c5 = (b5_5.loc[common] - b2_5.loc[common]).to_numpy(float)
        t = paired_test(c30, c5, "two-sided")
        t.update(config="M02", comparison="A1contrast_30s_vs_5s", metric="shift_tons",
                 endpoint_class="primary")
        _holm_family([t], "E8-A1contrast")
        tests.append(t)
        rows.append({"scheduler": "B5-B2 contrast", "time_limit": "30s vs 5s",
                     "n": len(common), "tons_mean": float(c30.mean()),
                     "diff_vs_other_limit": t["mean_diff"], "p_two_sided": t["pval"],
                     "diff_ci_lo": t["ci_lo"], "diff_ci_hi": t["ci_hi"],
                     "contrast_5s_mean": float(c5.mean())})
    except KeyError:
        pass
    df = pd.DataFrame(rows)
    _write(df, "rev_e8_t30")
    return df, tests


# ------------------------------------------- life definitions / B4-PAR / haul
def analysis_cycles_defs(mdf: pd.DataFrame) -> pd.DataFrame:
    """Both life definitions on frozen per-truck data + paired two-sided tests."""
    deg = DegConfig()
    rated_Ah = deg.E_r * 1000.0 / deg.V_nom
    bl = pd.read_csv(DATA / "battery_life.csv")
    rows = []
    pairs = [("M02_BASE6", 2), ("M01_BASE10", 1), ("M07_FAULT", 7), ("M08_ACCEL", 8)]
    for name, cid in pairs:
        per = {}
        for sch in ("B4", "B5"):
            g = bl[(bl.config_id == cid) & (bl.scheduler == sch)]
            ae = np.array([ah_eol(r.DoD_avg, r.C_rate_avg, r.T_avg, deg) for r in g.itertuples()])
            ahpc = (g.Ah_total / g.n_cycles).to_numpy(float)
            tmp = pd.DataFrame({"rep": g.rep.to_numpy(), "haul": ae / ahpc,
                                "efc": ae / rated_Ah, "ahpc": ahpc})
            per[sch] = tmp.groupby("rep").mean()
        common = per["B4"].index.intersection(per["B5"].index)
        th = paired_test(per["B5"].loc[common, "haul"].to_numpy(),
                         per["B4"].loc[common, "haul"].to_numpy(), "two-sided")
        te = paired_test(per["B5"].loc[common, "efc"].to_numpy(),
                         per["B4"].loc[common, "efc"].to_numpy(), "two-sided")
        _holm_family([th], f"REVlife-haul-{name}")
        _holm_family([te], f"REVlife-efc-{name}")
        b4h, b5h = per["B4"].loc[common, "haul"].mean(), per["B5"].loc[common, "haul"].mean()
        b4e, b5e = per["B4"].loc[common, "efc"].mean(), per["B5"].loc[common, "efc"].mean()
        rows.append({"config": name, "n": len(common),
                     "cycles_haul_B4": b4h, "cycles_haul_B5": b5h,
                     "cycles_efc_B4": b4e, "cycles_efc_B5": b5e,
                     "ah_per_cycle_B4": per["B4"].loc[common, "ahpc"].mean(),
                     "ah_per_cycle_B5": per["B5"].loc[common, "ahpc"].mean(),
                     "life_pct_haul": (b5h - b4h) / b4h * 100,
                     "life_pct_efc": (b5e - b4e) / b4e * 100,
                     "pct_def_gap": abs((b5h - b4h) / b4h * 100 - (b5e - b4e) / b4e * 100),
                     "p_two_sided_haul": th["pval"], "p_holm_haul": th["pval_holm"],
                     "haul_diff_ci_lo": th["ci_lo"], "haul_diff_ci_hi": th["ci_hi"],
                     "p_two_sided_efc": te["pval"], "efc_diff_ci_lo": te["ci_lo"],
                     "efc_diff_ci_hi": te["ci_hi"],
                     "t_haul": th["statistic"], "dz_haul": th["effect_size_dz"]})
    df = pd.DataFrame(rows)
    _write(df, "rev_cycles_definitions")
    return df


def analysis_b4_parw0(mdf: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """C-3/N-11: B4 vs PAR_w0 differ by (i) capacity feedback (deg_aware) and
    (ii) seed stream (config_id 2 vs 16). New CRN-paired isolation on M02 seeds:
    B4 (deg_aware=False, w_deg=0) vs B5@w_deg=0 (deg_aware=True, cap=E_r*SoH).
    """
    frozen = load_runs(DATA)
    rows = []
    # (a) frozen, UNPAIRED (different seeds): B4@M02 vs B5@PAR_w0
    a = frozen[(frozen.config == "M02_BASE6") & (frozen.scheduler == "B4")]
    b = frozen[(frozen.config == "PAR_w0") & (frozen.scheduler == "B5")]
    for met in ("cycles_eol", "soh_end", "dod_avg", "shift_tons"):
        x, y = a[met].to_numpy(float), b[met].to_numpy(float)
        tt = stats.ttest_ind(x, y, equal_var=False)
        rows.append({"comparison": "B4@M02 vs PAR_w0 (frozen, UNPAIRED seeds 2xxx vs 16xxx)",
                     "metric": met, "mean_A": x.mean(), "mean_B": y.mean(),
                     "diff": x.mean() - y.mean(), "test": "welch_t",
                     "statistic": float(tt.statistic), "pval": float(tt.pvalue),
                     "pval_holm": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"),
                     "n": len(x)})
    # (b) NEW paired isolation on identical M02 seeds
    for met in ("cycles_eol", "cycles_eol_efc", "soh_end", "dod_avg", "shift_tons",
                "cap_mean_end", "prod_frac"):
        if met not in mdf.columns:
            continue
        x, y = _rev_pair(mdf, "REV_M02", "B4", "REV_W0", "B5", met)
        if not len(x):
            continue
        tt = paired_test(x, y, "two-sided")
        tt.update(comparison="B4 vs B5_w0 (NEW, CRN-paired, both w_deg=0)", metric=met)
        rows.append({"comparison": tt["comparison"], "metric": met,
                     "mean_A": x.mean(), "mean_B": y.mean(), "diff": tt["mean_diff"],
                     "test": tt["test"], "statistic": tt["statistic"],
                     "pval": tt["pval"], "pval_holm": float("nan"),
                     "ci_lo": tt["ci_lo"], "ci_hi": tt["ci_hi"], "n": len(x)})
    df = pd.DataFrame(rows)
    _write(df, "rev_b4_parw0")
    # SoH trajectory evidence (frozen soh_history + new cap_mean_end)
    traj = []
    for name, sch, cid, src in (("B4@M02", "B4", 2, "frozen"),
                                ("PAR_w0", "B5", 16, "frozen"),
                                ("B4@REV_M02", "B4", 2, "revision"),
                                ("B5_w0@REV_W0", "B5", 2, "revision")):
        runs_dir = DATA / "runs" if src == "frozen" else REV_RUNS
        cname = {"B4@M02": "M02_BASE6", "PAR_w0": "PAR_w0",
                 "B4@REV_M02": "REV_M02", "B5_w0@REV_W0": "REV_W0"}[name]
        curves = []
        for fp in sorted(runs_dir.glob(f"{cname}_{sch}_rep*.json")):
            d = json.loads(fp.read_text(encoding="utf-8"))
            for tid, hist in d["soh_history"].items():
                if len(hist) >= 2:
                    curves.append(np.array(hist))
        if not curves:
            continue
        # align by fractional Ah progress, average SoH in 10 bins
        bins = np.linspace(0, 1, 11)
        acc = [[] for _ in range(10)]
        for c in curves:
            ah, soh = c[:, 0], c[:, 1]
            frac = ah / ah[-1]
            for k in range(10):
                msk = (frac >= bins[k]) & (frac < bins[k + 1])
                if msk.any():
                    acc[k].append(float(soh[msk].mean()))
        for k in range(10):
            traj.append({"group": name, "ah_progress_bin": f"{int(bins[k]*100)}-{int(bins[k+1]*100)}%",
                         "soh_mean": float(np.mean(acc[k])) if acc[k] else float("nan"),
                         "n_trucks": len(acc[k])})
    tdf = pd.DataFrame(traj)
    _write(tdf, "rev_b4_parw0_soh_traj")
    return df, tdf


def analysis_haul_check(mdf: pd.DataFrame) -> pd.DataFrame:
    """B-2 consistency: measured cycles/shift vs 15 x productive-time fraction."""
    rows = []
    for (name, sch), g in mdf.groupby(["config", "scheduler"]):
        if "haul_cycles_shift" not in g or g.haul_cycles_shift.isna().all():
            continue
        rows.append({"config": name, "scheduler": sch, "n": len(g),
                     "nominal_cycles_shift": 480.0 / 32.0,
                     "haul_cycles_shift_mean": float(g.haul_cycles_shift.mean()),
                     "haul_cycles_shift_sd": float(g.haul_cycles_shift.std(ddof=1)),
                     "prod_frac_mean": float(g.prod_frac.mean()),
                     "expected_15xavail": float(15.0 * g.prod_frac.mean()),
                     "cycle_count_ratio_mean": float(g.cycle_count_ratio.mean()),
                     "link_wait_frac": float(g.link_wait_frac.mean())})
    df = pd.DataFrame(rows)
    _write(df, "rev_haul_cycle_check")
    return df


def analysis_reproducibility(mdf: pd.DataFrame) -> pd.DataFrame:
    """Cross-version audit: frozen (2d3a891bbd10f753) vs revision re-runs.

    Result metrics must match bit-for-bit EXCEPT where wall-clock solver
    cutoffs flip a timeout step (machine-load dependent; disclosed).
    """
    frozen = load_runs(DATA)
    pairs = [("M02_BASE6", "B5", "REV_D055", "B5"), ("M02_BASE6", "B4", "REV_M02", "B4"),
             ("M02_BASE6", "B2", "REV_M02", "B2"), ("M01_BASE10", "B5", "M01_BASE10", "B5"),
             ("M07_FAULT", "B5", "M07_FAULT", "B5"), ("M08_ACCEL", "B5", "M08_ACCEL", "B5"),
             ("M09a_EPS005", "B5", "M09a_EPS005", "B5"), ("M09b_EPS020", "B5", "M09b_EPS020", "B5"),
             ("M05_C2", "B5", "M05_C2", "B5"), ("M06_C1", "B5", "M06_C1", "B5"),
             ("M05b_UNST", "B5", "M05b_UNST", "B5")]
    rows = []
    for fc, fs, rc, rs in pairs:
        a = frozen[(frozen.config == fc) & (frozen.scheduler == fs)].set_index("rep")
        b = mdf[(mdf.config == rc) & (mdf.scheduler == rs)].set_index("rep")
        common = a.index.intersection(b.index)
        if not len(common):
            continue
        keys = [k for k in a.columns if k not in TIMING_KEYS and k in b.columns
                and pd.api.types.is_numeric_dtype(a[k])]
        maxdiff = {k: float(np.max(np.abs(a.loc[common, k].to_numpy(float) -
                                          b.loc[common, k].to_numpy(float)))) for k in keys}
        n_exact = int(sum(1 for rep in common
                          if all(abs(float(a.loc[rep, k]) - float(b.loc[rep, k])) < 1e-9
                                 for k in keys)))
        worst = max(maxdiff, key=maxdiff.get)
        to_a = int(a.loc[common, "n_timeouts"].sum()) if "n_timeouts" in a else -1
        to_b = int(b.loc[common, "n_timeouts"].sum()) if "n_timeouts" in b else -1
        rows.append({"frozen_config": fc, "scheduler": fs, "revision_config": rc,
                     "n_reps": len(common), "n_result_identical": n_exact,
                     "max_abs_diff": maxdiff[worst], "worst_metric": worst,
                     "shift_tons_max_abs_diff": maxdiff.get("shift_tons", float("nan")),
                     "timeouts_frozen": to_a, "timeouts_revision": to_b,
                     "attribution": "identical" if n_exact == len(common) else
                     "wall-clock solver cutoff (timeout step flip)"})
    df = pd.DataFrame(rows)
    _write(df, "rev_reproducibility")
    return df


# ------------------------------------------------------------------ verify
def _metrics_hash(m: dict) -> str:
    mm = {k: v for k, v in m.items() if k not in TIMING_KEYS}
    return hashlib.sha256(json.dumps(mm, sort_keys=True, default=_json_default).encode()).hexdigest()


def verify(seed: int, scheduler: str | None = None) -> bool:
    targets = []
    for fp in sorted(REV_RUNS.glob("*.json")):
        d = json.loads(fp.read_text(encoding="utf-8"))
        if d["seed"] == seed and (scheduler is None or d["scheduler"] == scheduler):
            targets.append((fp, d))
    if not targets:
        log.error("seed %d not found in data/revision/runs", seed)
        return False
    ok_all = True
    for fp, d in targets:
        cfg = ExpConfig(**d["config"])
        r = run_one(cfg, d["scheduler"], d["rep"], save=False, extended=True)
        h_old, h_new = _metrics_hash(d["metrics"]), _metrics_hash(r["metrics"])
        match = h_old == h_new
        ok_all &= match
        if match:
            log.info("VERIFY %s seed=%d: MATCH (result-metric hash %s; timing keys excluded)",
                     fp.name, seed, h_old[:12])
        else:
            diffs = {k: (d["metrics"][k], r["metrics"][k]) for k in d["metrics"]
                     if k not in TIMING_KEYS and
                     abs(float(d["metrics"][k]) - float(r["metrics"][k])) > 1e-9}
            log.warning("VERIFY %s seed=%d: MISMATCH %s (old timeouts=%s new=%s)",
                        fp.name, seed, diffs, d["metrics"].get("n_timeouts"),
                        r["metrics"].get("n_timeouts"))
    return ok_all


def verify_auto() -> bool:
    """Pick timeout-free runs with large solve-time margin -> deterministic."""
    mdf = pd.read_csv(REV / "metrics.csv")
    st = pd.read_csv(REV / "solve_times.csv")
    picked, ok = [], True
    for sch in ("B5", "B2", "B6_d10", "B4"):
        g = mdf[(mdf.scheduler == sch) & (mdf.n_timeouts == 0)]
        if not len(g):
            continue
        best = None
        for r in g.itertuples():
            ss = st[(st.config == r.config) & (st.scheduler == sch) & (st.rep == r.rep)]
            if len(ss) and ss.solve_sec.max() < 2.5:
                best = r
                break
        if best is not None:
            picked.append(best)
    for r in picked:
        ok &= verify(int(r.seed), r.scheduler)
    return ok


# -------------------------------------------------------------------- main
def analyze_all() -> None:
    mdf = aggregate()
    if not len(mdf):
        return
    all_tests: list[dict] = []
    fam_meta: dict[str, dict] = {}
    analysis_dscan(mdf)
    _, t = analysis_b6(mdf)
    all_tests += t
    fam_meta.update({"E2-B6-shift_tons": {"hypothesis": "E2", "config": "M02", "metric": "shift_tons",
                                          "correction": "Holm", "endpoint_class": "primary"},
                     "E2-B6-sr_combined": {"hypothesis": "E2", "config": "M02", "metric": "sr_combined",
                                           "correction": "Holm", "endpoint_class": "exploratory"},
                     "E2-B6-coverage": {"hypothesis": "E2", "config": "M02", "metric": "coverage",
                                        "correction": "Holm", "endpoint_class": "exploratory"}})
    _, t = analysis_plan_exec(mdf)
    all_tests += t
    fam_meta.update({"E3-exec_loss": {"hypothesis": "E3", "config": "M02", "metric": "exec_loss_rate",
                                      "correction": "Holm(m=1)", "endpoint_class": "exploratory"},
                     "E3-plan": {"hypothesis": "E3", "config": "M02", "metric": "plan_shift_tons",
                                 "correction": "Holm(m=1)", "endpoint_class": "exploratory"}})
    analysis_deg_sensitivity()
    analysis_nscan(mdf)
    analysis_moments(mdf)
    analysis_certificate(mdf)
    analysis_lane_ub()
    _, t = analysis_t30(mdf)
    all_tests += t
    for fid in ("E8-B5-timelimit", "E8-B2-timelimit", "E8-A1contrast"):
        fam_meta[fid] = {"hypothesis": "E8", "config": "M02", "metric": "shift_tons",
                         "correction": "Holm(m=1)", "endpoint_class": "primary"}
    analysis_cycles_defs(mdf)
    analysis_b4_parw0(mdf)
    analysis_haul_check(mdf)
    analysis_reproducibility(mdf)
    famdf = _families_from_tests(all_tests, fam_meta)
    _write(famdf, "rev_hypothesis_families")
    (REV / "stat_tests.json").write_text(
        json.dumps(all_tests, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    log.info("revision analysis complete: %d tests", len(all_tests))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--only", default=None)
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--verify-auto", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--scheduler", default=None)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.FileHandler(RESULTS / "revision_campaign.log", encoding="utf-8"),
                                  logging.StreamHandler(sys.stdout)])
    if args.smoke:
        REV_RUNS.mkdir(parents=True, exist_ok=True)
        spec = {e["name"]: e for e in campaign_spec()}
        for name, sch in (("REV_D055", "B5"), ("REV_B6", "B6_d10"), ("REV_M02", "B2")):
            cfg = make_cfg(spec[name])
            r = run_one(cfg, sch, 1, runs_dir=REV_RUNS, extended=True)
            m = r["metrics"]
            log.info("SMOKE %s %s: %s wall=%.1fs tons=%.1f plan=%.1f exec_loss=%.3f efc=%.1f haul_cycles=%.2f",
                     name, sch, r["status"], r["wall_sec"], m["shift_tons"],
                     m.get("plan_shift_tons", float("nan")), m.get("exec_loss_rate", float("nan")),
                     m.get("cycles_eol_efc", float("nan")), m.get("haul_cycles_shift", float("nan")))
        return
    if args.verify:
        if args.seed is None:
            log.error("--verify requires --seed")
            return
        ok = verify(args.seed, args.scheduler)
        log.info("VERIFY overall: %s", "MATCH" if ok else "MISMATCH")
        return
    if args.verify_auto:
        ok = verify_auto()
        log.info("VERIFY-AUTO overall: %s", "MATCH" if ok else "MISMATCH")
        return
    if args.aggregate_only:
        aggregate()
        return
    if args.analyze_only:
        analyze_all()
        return
    only = args.only.split(",") if args.only else None
    run_campaign(args.jobs, only, args.reps)
    analyze_all()


if __name__ == "__main__":
    main()