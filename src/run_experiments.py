"""run_experiments.py -- Campaign orchestration (protocol Sec.7.4-7.5).

Seeds: seed = config_id*1000 + rep. CRN pairing: same seed for all schedulers
within a (config, rep). DES randomness uses default_rng(seed); the scheduler's
SAA scenario stream uses an independent default_rng(seed+1_000_000) as allowed
by protocol Sec.2.6b ("independent rng" for scenarios).

Each run writes a self-contained JSON to data/runs/; aggregation produces the
protocol Sec.7.2 CSV schemas. Parallelism: ProcessPoolExecutor, no shared state.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import ExpConfig, load_campaign, PROJECT_ROOT  # noqa: E402
from baselines import make_scheduler  # noqa: E402
from des_sim import UndergroundDES  # noqa: E402

DATA = PROJECT_ROOT / "data"
RUNS = DATA / "runs"
RESULTS = PROJECT_ROOT / "results"
log = logging.getLogger("run_experiments")


def _versions() -> dict[str, str]:
    import scipy, simpy
    out = {"python": platform.python_version(), "numpy": np.__version__,
           "scipy": scipy.__version__, "simpy": simpy.__version__,
           "pandas": pd.__version__}
    try:
        import matplotlib
        out["matplotlib"] = matplotlib.__version__
    except ImportError:
        pass
    return out


def _code_hash() -> str:
    h = hashlib.sha256()
    for p in sorted((PROJECT_ROOT / "src").glob("*.py")):
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def _json_default(o: Any):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def _extended_metrics(cfg: ExpConfig, res) -> dict[str, Any]:
    """Revision metrics (additive; computed from real DES/MILP outputs).

    * EFC life + haul-cycle consistency check (review D-4 / B-2)
    * plan-vs-execution decomposition (review A-3): planned_X per rolling step
      vs realized dumps in the same horizon window; steady-state full-horizon
      steps only (t >= T_warm and t + H*Delta <= T_shift).
    * model moments at the accepted plan (review B-6) and empirical window
      moments for the certificate validity-domain analysis (review D-1).
    """
    b = res.battery_obs
    cc = res.extra.get("cycle_check", {})
    recs = res.extra["solve_records"]
    Hmin = cfg.H * cfg.Delta
    full = [s for s in recs
            if s.get("planned_X") is not None and np.isfinite(s.get("planned_X", np.nan))
            and s["t_min"] >= cfg.T_warm and s["t_min"] + Hmin <= cfg.T_shift]
    out: dict[str, Any] = {
        "cycles_eol_efc": float(b["cycles_eol_efc"].mean()),
        "ah_per_cycle": float(b["ah_per_cycle"].mean()),
        "haul_cycles_shift": float(b["haul_cycles_shift"].mean()),
        "prod_frac": float(b["prod_frac"].mean()),
        "cycle_count_ratio": float(b["cycle_count_ratio"].mean()),
        "frac_prod": float(b["frac_prod"].mean()),
        "frac_chg": float(b["frac_chg"].mean()),
        "frac_swp": float(b["frac_swp"].mean()),
        "frac_fault": float(b["frac_fault"].mean()),
        "frac_idle": float(b["frac_idle"].mean()),
        "link_wait_frac": float(b["link_wait_min"].mean() / cfg.T_shift),
        "n_plan_steps": len(full),
        "plan_shift_tons": float("nan"), "plan_exec_ratio_step": float("nan"),
        "exec_loss_rate": float("nan"),
        "emp_window_mean": float("nan"), "emp_window_var": float("nan"),
        "mu_X_model_mean": float("nan"), "v_var_model_mean": float("nan"),
        "sigma_ub_model_mean": float("nan"), "f_queue_model": float("nan"),
        "avail_model_mean": float("nan"), "cap_mean_end": float("nan"),
        "slack_c_mean": float("nan"),
    }
    if full:
        plan_rate = float(np.mean([s["planned_X"] for s in full])) / Hmin
        plan_shift = plan_rate * cfg.T_shift
        dumps = res.events[res.events["type"] == "dump"]
        wins, ratios = [], []
        for s in full:
            w = float(dumps[(dumps["t_min"] >= s["t_min"]) &
                            (dumps["t_min"] < s["t_min"] + Hmin)]["value"].sum())
            wins.append(w)
            if s["planned_X"] > 0:
                ratios.append(w / s["planned_X"])
        out["plan_shift_tons"] = plan_shift
        out["plan_exec_ratio_step"] = float(np.mean(ratios)) if ratios else float("nan")
        out["exec_loss_rate"] = 1.0 - res.throughput / plan_shift if plan_shift > 0 else float("nan")
        out["emp_window_mean"] = float(np.mean(wins))
        out["emp_window_var"] = float(np.var(wins, ddof=1)) if len(wins) > 1 else 0.0
        for key, src in (("mu_X_model_mean", "mu_X_model"),
                         ("v_var_model_mean", "v_var_model"),
                         ("sigma_ub_model_mean", "sigma_ub_model"),
                         ("avail_model_mean", "avail_model"),
                         ("slack_c_mean", "slack_c")):
            vals = [s[src] for s in full if np.isfinite(s.get(src, np.nan))]
            out[key] = float(np.mean(vals)) if vals else float("nan")
        fq = [s["f_queue_model"] for s in full if np.isfinite(s.get("f_queue_model", np.nan))]
        out["f_queue_model"] = float(fq[0]) if fq else float("nan")
    if recs:
        out["cap_mean_end"] = float(recs[-1].get("cap_mean", float("nan")))
    return out


def run_one(cfg: ExpConfig, scheduler_name: str, rep: int,
            save: bool = True, runs_dir: Path | None = None,
            extended: bool = False) -> dict[str, Any]:
    """One (config, scheduler, rep) DES shift. Returns summary; writes full JSON.

    Revision: runs_dir redirects output (data/revision/runs/); extended=True
    adds the revision metrics (EFC life, haul-cycle check, plan-vs-execution
    decomposition, model moments). Defaults reproduce the frozen campaign
    byte-for-byte (no RNG or metric changes).
    """
    seed = cfg.config_id * 1000 + rep
    t0 = time.perf_counter()
    start_utc = datetime.now(timezone.utc).isoformat()
    rng_des = np.random.default_rng(seed)
    rng_sched = np.random.default_rng(seed + 1_000_000)
    scheduler = make_scheduler(scheduler_name, cfg, rng=rng_sched)
    des = UndergroundDES(cfg, cfg.topology(), scheduler, rng_des)
    status = "ok"
    err = None
    try:
        res = des.run()
    except Exception as exc:                      # keep campaign alive, log honestly
        status = f"error:{type(exc).__name__}:{exc}"
        log.exception("run failed cfg=%s sched=%s rep=%d", cfg.name, scheduler_name, rep)
        raise
    wall = time.perf_counter() - t0
    ss = res.neff_timeline
    ss_win = ss[ss["t_min"] >= cfg.T_warm]
    q = res.queue_times
    qw = q[q["t_enter"] >= cfg.T_warm]["wq_min"] if len(q) else pd.Series(dtype=float)
    b = res.battery_obs
    metrics = {
        "shift_tons": res.throughput, "ss_tons": res.ss_tons,
        "D_target": cfg.D_shift, "covered": int(res.throughput >= cfg.D_shift),
        "sr_load": res.starvation["sr_load"], "sr_dump": res.starvation["sr_dump"],
        "sr_combined": res.starvation["sr_combined"],
        "neff_mean": float(ss_win["neff"].mean()) if len(ss_win) else 0.0,
        "neff_ratio": float(ss_win["neff_ratio"].mean()) if len(ss_win) else 0.0,
        "wq_mean": float(qw.mean()) if len(qw) else 0.0,
        "wq_p90": float(np.percentile(qw, 90)) if len(qw) else 0.0,
        "cycles_eol": float(b["cycles_eol"].mean()),
        "deg_rate": float(b["deg_rate"].mean()),
        "soh_end": float(b["soh_end"].mean()),
        "dod_avg": float(b["DoD_avg"].mean()),
        "cr_avg": float(b["C_rate_avg"].mean()),
        "swap_frac": res.extra["swap_frac"],
        "link_wait_mean": res.extra["link_wait_mean"],
        "fault_count": int(b["fault_count"].sum()),
        "n_solves": res.extra["n_solves"],
        "n_timeouts": res.extra["n_timeouts"],
        "solve_sec_median": float(np.median([s["solve_sec"] for s in res.extra["solve_records"]]))
        if res.extra["solve_records"] else 0.0,
    }
    if extended:
        metrics.update(_extended_metrics(cfg, res))
    solve_times = res.extra["solve_records"]
    solve_sec_all = [s["solve_sec"] for s in solve_times]
    run_doc = {
        "config_id": cfg.config_id, "config_name": cfg.name,
        "scheduler": scheduler_name, "rep": rep, "seed": seed,
        "start_utc": start_utc, "end_utc": datetime.now(timezone.utc).isoformat(),
        "wall_sec": wall, "status": status, "config": cfg.to_dict(),
        "versions": _versions(), "code_hash": _code_hash(),
        "extended": extended,
        "metrics": metrics,
        "neff_timeline": res.neff_timeline.to_dict(orient="records"),
        "queue_times": q.to_dict(orient="records"),
        "battery_obs": b.to_dict(orient="records"),
        "solve_times": solve_times,
        "events": res.events.to_dict(orient="records"),
        "soh_history": res.extra["soh_history"],
        "resolve_causes": res.extra["resolve_causes"],
        "scenarios_first_step": getattr(scheduler, "last_scenarios", None),
    }
    fp = (runs_dir if runs_dir is not None else RUNS) / f"{cfg.name}_{scheduler_name}_rep{rep:03d}.json"
    if save:
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(json.dumps(run_doc, default=_json_default), encoding="utf-8")
    return {"config_id": cfg.config_id, "config_name": cfg.name,
            "scheduler": scheduler_name, "rep": rep, "seed": seed,
            "wall_sec": wall, "status": status, "metrics": metrics,
            "solve_sec_median": metrics["solve_sec_median"],
            "solve_sec_p95": float(np.percentile(solve_sec_all, 95)) if solve_sec_all else 0.0,
            "n_timeouts": metrics["n_timeouts"], "n_solves": metrics["n_solves"],
            "path": str(fp) if save else None}


def _worker(args: tuple) -> dict:
    cfg_d, sched, rep = args
    cfg = ExpConfig(**cfg_d)
    return run_one(cfg, sched, rep)


def setup_logging() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.FileHandler(RESULTS / "run.log", encoding="utf-8"),
                  logging.StreamHandler(sys.stdout)])


def aggregate() -> None:
    """Build protocol Sec.7.2 CSVs from data/runs/*.json."""
    files = sorted(RUNS.glob("*.json"))
    if not files:
        log.warning("no run files to aggregate")
        return
    thr_rows, neff_rows, q_rows, batt_rows, solve_rows, starve_rows = [], [], [], [], [], []
    scen_rows, log_rows = [], []
    for fp in files:
        d = json.loads(fp.read_text(encoding="utf-8"))
        keys = {"config_id": d["config_id"], "scheduler": d["scheduler"], "rep": d["rep"]}
        m = d["metrics"]
        thr_rows.append({**keys, "shift_tons": m["shift_tons"], "D_target": m["D_target"],
                         "covered": m["covered"], "ss_tons": m["ss_tons"]})
        starve_rows.append({**keys, "sr_load": m["sr_load"], "sr_dump": m["sr_dump"],
                            "sr_combined": m["sr_combined"]})
        for s in d["neff_timeline"]:
            neff_rows.append({**keys, **{k: s[k] for k in
                            ("t_min", "neff", "neff_ratio", "soc_mean", "queue_chg", "queue_swap")}})
        for qq in d["queue_times"]:
            q_rows.append({**keys, **qq})
        for b in d["battery_obs"]:
            batt_rows.append({**keys, **b})
        for s in d["solve_times"]:
            solve_rows.append({**keys, **s})
        if d.get("scenarios_first_step"):
            scen_rows.append({**keys, "K": len(d["scenarios_first_step"]),
                              "scenarios": d["scenarios_first_step"]})
        log_rows.append({k: d[k] for k in ("config_id", "scheduler", "rep", "seed",
                                           "start_utc", "end_utc", "wall_sec", "status",
                                           "code_hash", "versions")})
    DATA.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(thr_rows).to_csv(DATA / "throughput.csv", index=False)
    pd.DataFrame(neff_rows).to_csv(DATA / "neff_timeline.csv", index=False)
    pd.DataFrame(q_rows).to_csv(DATA / "queue_times.csv", index=False)
    pd.DataFrame(batt_rows).to_csv(DATA / "battery_life.csv", index=False)
    pd.DataFrame(solve_rows).to_csv(DATA / "solve_times.csv", index=False)
    pd.DataFrame(starve_rows).to_csv(DATA / "starvation.csv", index=False)
    (DATA / "scenarios.json").write_text(
        json.dumps(scen_rows, ensure_ascii=False, default=_json_default), encoding="utf-8")
    # run_log: keep historical entries, append new (dedup by key)
    old: dict[tuple, dict] = {}
    rl = DATA / "run_log.jsonl"
    if rl.exists():
        for line in rl.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                old[(r["config_id"], r["scheduler"], r["rep"])] = r
            except json.JSONDecodeError:
                pass
    for r in log_rows:
        old[(r["config_id"], r["scheduler"], r["rep"])] = r
    with rl.open("w", encoding="utf-8") as f:
        for r in old.values():
            f.write(json.dumps(r, ensure_ascii=False, default=_json_default) + "\n")
    log.info("aggregated %d runs -> data/*.csv", len(files))


def expand_campaign(cfgs: list[ExpConfig], scheds_override: list[str] | None,
                    reps_override: int | None, only: list[str] | None,
                    fast: bool) -> list[tuple[dict, str, int]]:
    jobs = []
    for cfg in cfgs:
        if only and cfg.name not in only and str(cfg.config_id) not in only:
            continue
        if fast:
            cfg.fast_mode = True
            cfg.H = min(cfg.H, 16)
            cfg.K = min(cfg.K, 20)
        scheds = scheds_override or getattr(cfg, "schedulers", [cfg.scheduler])
        reps = reps_override or cfg.reps
        for s in scheds:
            for rep in range(1, reps + 1):
                jobs.append((cfg.to_dict(), s, rep))
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "main.yaml"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--schedulers", default=None)
    ap.add_argument("--only", default=None)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    setup_logging()

    if args.aggregate_only:
        aggregate()
        return

    if args.smoke:
        cfg = ExpConfig(config_id=999, name="SMOKE", N=6, C=3, S=1, B_stock=3,
                        fast_mode=True, reps=1, rho_D=0.7)
        log.info("SMOKE: 1 config x 1 rep x 1 shift (N=6, H=16, K=20), B5 + B1")
        t0 = time.perf_counter()
        for s in ("B5", "B1"):
            r = run_one(cfg, s, 1)
            log.info("SMOKE %s: status=%s wall=%.2fs tons=%.1f D=%.1f neff=%.2f solves=%d",
                     s, r["status"], r["wall_sec"], r["metrics"]["shift_tons"],
                     r["metrics"]["D_target"], r["metrics"]["neff_mean"], r["n_solves"])
        aggregate()
        log.info("SMOKE total wall = %.1f s", time.perf_counter() - t0)
        return

    if args.verify:
        # rerun a seed and compare metric hash with stored run
        seed = args.seed
        if seed is None:
            log.error("--verify requires --seed")
            return
        cfg_id, rep = seed // 1000, seed % 1000
        target = None
        for fp in RUNS.glob("*.json"):
            d = json.loads(fp.read_text(encoding="utf-8"))
            if d["seed"] == seed:
                target = d
                break
        if target is None:
            log.error("seed %d not found in data/runs", seed)
            return
        cfg = ExpConfig(**target["config"])
        r = run_one(cfg, target["scheduler"], rep, save=False)
        h_old = hashlib.sha256(json.dumps(target["metrics"], sort_keys=True,
                                          default=_json_default).encode()).hexdigest()
        h_new = hashlib.sha256(json.dumps(r["metrics"], sort_keys=True,
                                          default=_json_default).encode()).hexdigest()
        log.info("VERIFY seed=%d: %s (old=%s new=%s)", seed,
                 "MATCH" if h_old == h_new else "MISMATCH", h_old[:12], h_new[:12])
        return

    cfgs = load_campaign(args.config)
    scheds = args.schedulers.split(",") if args.schedulers else None
    only = args.only.split(",") if args.only else None
    jobs = expand_campaign(cfgs, scheds, args.reps, only, args.fast)
    # skip already-completed runs (resume support)
    todo = []
    for cfg_d, s, rep in jobs:
        fp = RUNS / f"{cfg_d['name']}_{s}_rep{rep:03d}.json"
        if fp.exists():
            try:
                d = json.loads(fp.read_text(encoding="utf-8"))
                if d.get("status") == "ok":
                    continue
            except json.JSONDecodeError:
                pass
        todo.append((cfg_d, s, rep))
    log.info("campaign: %d jobs total, %d pending, jobs=%d", len(jobs), len(todo), args.jobs)
    t0 = time.perf_counter()
    done = 0
    if args.jobs <= 1:
        for j in todo:
            r = _worker(j)
            done += 1
            log.info("[%d/%d] %s %s rep%d: %.1fs tons=%.0f status=%s",
                     done, len(todo), r["config_name"], r["scheduler"], r["rep"],
                     r["wall_sec"], r["metrics"]["shift_tons"], r["status"])
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            futs = {ex.submit(_worker, j): j for j in todo}
            for fut in as_completed(futs):
                j = futs[fut]
                try:
                    r = fut.result()
                    done += 1
                    if done % 10 == 0 or done == len(todo):
                        log.info("[%d/%d] elapsed %.0fs | last: %s %s rep%d %.1fs tons=%.0f",
                                 done, len(todo), time.perf_counter() - t0,
                                 r["config_name"], r["scheduler"], r["rep"],
                                 r["wall_sec"], r["metrics"]["shift_tons"])
                except Exception:
                    log.exception("job failed: %s", j)
    aggregate()
    log.info("campaign wall = %.0f s (%.1f min)", time.perf_counter() - t0,
             (time.perf_counter() - t0) / 60)


if __name__ == "__main__":
    main()