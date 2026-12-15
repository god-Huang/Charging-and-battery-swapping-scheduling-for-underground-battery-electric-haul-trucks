"""erx_revision.py -- ERX revision campaign (referee 1 + referee 2 experiments).

Adds the experiments requested by the referees on top of the frozen base and
revision campaigns, without touching any existing run:

  ERX_CERT      certificate variants on M02 (CRN, config_id=2, paired with the
                existing REV_D055 B5 runs):
                  B5_T1  single tangent at the previous step's variance
                  B5_AD  cutting-plane outer approximation of the 2nd-order cone
                  B5_TS  B5 + terminal SoC condition (no net depletion)
                  B5_FIN B5 with the finite-source M/M/K//N charging queue
                  B7     deterministic MILP maximising throughput
  ERX_N100      n=100 replications of the key M02 contrasts (B1/B2/B4/B5/B7)
  ERX_SENS_*    sensitivity to battery capacity E_r, bay power P_c and cycle
                energy e_cycle (B5 and B1, n=30)
  ERX_M01       N=10 counterparts of B7 and B5_T1
  ERX_EPS005    n=100 at eps=0.05 (previously under-powered) + B5_T1 at n=30

Seeds: seed = config_id*1000 + rep. Every M02-family entry uses config_id=2 so
that the new schedulers are common-random-number paired with the frozen B5/B2/
B4 runs of the revision campaign.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import ExpConfig, PROJECT_ROOT  # noqa: E402
from run_experiments import run_one, _versions, _code_hash, _json_default  # noqa: E402

DATA = PROJECT_ROOT / "data"
ERX = DATA / "erx_revision"
ERX_RUNS = ERX / "runs"
RESULTS = PROJECT_ROOT / "results"
log = logging.getLogger("erx_revision")


def campaign_spec() -> list[dict]:
    base = yaml.safe_load((PROJECT_ROOT / "configs" / "main.yaml").read_text(encoding="utf-8"))["base"]
    entries: list[dict] = []

    def add(name, cid, overrides, scheds, reps=30):
        entries.append({"name": name, "config_id": cid, "base": base,
                        "overrides": overrides, "schedulers": scheds, "reps": reps})

    # --- certificate variants + new baselines (M02, CRN with frozen runs) ---
    add("ERX_CERT", 2, {}, ["B5_T1", "B5_AD", "B5_TS", "B5_FIN", "B7"], reps=30)
    # --- n = 100 statistical validation on M02 -------------------------------
    add("ERX_N100", 2, {}, ["B1", "B2", "B4", "B5", "B7"], reps=100)
    # --- sensitivity (referee 2, comment 6) ---------------------------------
    add("ERX_SENS_ER080", 2, {"deg": {"E_r": 422.4}}, ["B5", "B1"], reps=30)
    add("ERX_SENS_ER120", 2, {"deg": {"E_r": 633.6}}, ["B5", "B1"], reps=30)
    add("ERX_SENS_PC350", 2, {"P_c": 350.0}, ["B5", "B1"], reps=30)
    add("ERX_SENS_PC650", 2, {"P_c": 650.0}, ["B5", "B1"], reps=30)
    add("ERX_SENS_EC41", 2, {"dist": {"e_cycle_mu": 41.0}}, ["B5", "B1"], reps=30)
    add("ERX_SENS_EC61", 2, {"dist": {"e_cycle_mu": 61.0}}, ["B5", "B1"], reps=30)
    # --- N = 10 counterparts -------------------------------------------------
    add("ERX_M01", 1, {"N": 10, "B_stock": 4, "rho_D": 0.5}, ["B7", "B5_T1"], reps=30)
    # --- eps = 0.05 with n = 100 (previously under-powered) -----------------
    add("ERX_EPS005", 9, {"epsilon": 0.05}, ["B5"], reps=100)
    add("ERX_EPS005_T1", 9, {"epsilon": 0.05}, ["B5_T1"], reps=30)
    # --- moment-calibrated certificate (referee 1, comments 1+2) ------------
    # Calibration constants come from the frozen M02 campaign (seeds 2001-2030).
    # The D-sweep uses a fresh config_id (102), so every seed is held out from
    # the calibration set; B5 is re-run at rho_D = 0.55 on the same seeds to
    # give a common-random-number reference for the calibrated variant.
    for rho in (0.40, 0.45, 0.50, 0.55, 0.60):
        scheds = ["B5_CAL", "B1"] + (["B5"] if abs(rho - 0.55) < 1e-9 else [])
        add(f"ERX_CALD{int(round(rho*100)):03d}", 102, {"rho_D": rho}, scheds, reps=30)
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
    return run_one(cfg, sched, rep, runs_dir=ERX_RUNS, extended=True)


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
    ERX_RUNS.mkdir(parents=True, exist_ok=True)
    all_jobs = expand_jobs(only, reps)
    todo = []
    for cfg_d, s, rep in all_jobs:
        fp = ERX_RUNS / f"{cfg_d['name']}_{s}_rep{rep:03d}.json"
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
            "seed_scheme": "config_id*1000+rep; M02-family config_id=2 (CRN with frozen runs)",
            "solver": "HiGHS via scipy.optimize.milp; time_limit=5s; mip_rel_gap=0.01; threads=1"}
    (ERX / "campaign_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("ERX campaign: %d jobs total, %d pending, workers=%d", len(all_jobs), len(todo), jobs)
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
                    if done % 10 == 0 or done == len(todo):
                        log.info("[%d/%d] elapsed %.0fs | last %s %s rep%d %.1fs tons=%.0f",
                                 done, len(todo), time.perf_counter() - t0,
                                 r["config_name"], r["scheduler"], r["rep"],
                                 r["wall_sec"], r["metrics"]["shift_tons"])
                except Exception:
                    log.exception("job failed: %s", j)
    meta["end_utc"] = datetime.now(timezone.utc).isoformat()
    meta["wall_sec"] = time.perf_counter() - t0
    (ERX / "campaign_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("campaign wall = %.0f s (%.1f min)", meta["wall_sec"], meta["wall_sec"] / 60)


def aggregate() -> pd.DataFrame:
    """Build metrics/solve_times/throughput CSVs from data/erx_revision/runs."""
    files = sorted(ERX_RUNS.glob("*.json"))
    if not files:
        log.warning("no ERX run files to aggregate")
        return pd.DataFrame()
    mrows, srows, trows = [], [], []
    for fp in files:
        d = json.loads(fp.read_text(encoding="utf-8"))
        keys = {"config": d["config_name"], "config_id": d["config_id"],
                "scheduler": d["scheduler"], "rep": d["rep"], "seed": d["seed"]}
        mrows.append({**keys, **d["metrics"]})
        for s in d["solve_times"]:
            srows.append({**keys, **s})
        trows.append({**keys, "shift_tons": d["metrics"]["shift_tons"],
                      "D_target": d["metrics"]["D_target"],
                      "covered": d["metrics"]["covered"]})
    ERX.mkdir(parents=True, exist_ok=True)
    mdf = pd.DataFrame(mrows)
    mdf.to_csv(ERX / "metrics.csv", index=False)
    pd.DataFrame(srows).to_csv(ERX / "solve_times.csv", index=False)
    pd.DataFrame(trows).to_csv(ERX / "throughput.csv", index=False)
    log.info("aggregated %d ERX runs -> data/erx_revision/*.csv", len(files))
    return mdf


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", type=int, default=7)
    ap.add_argument("--only", default=None, help="comma-separated entry names")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.FileHandler(RESULTS / "erx_revision.log", encoding="utf-8"),
                  logging.StreamHandler(sys.stdout)])
    if args.aggregate_only:
        aggregate()
        return
    only = args.only.split(",") if args.only else None
    run_campaign(args.jobs, only, args.reps)
    aggregate()


if __name__ == "__main__":
    main()
