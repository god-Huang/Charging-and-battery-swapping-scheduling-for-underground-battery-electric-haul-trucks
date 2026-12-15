"""baselines.py -- SchedulerConfig + RuleScheduler (B1) + factory (protocol Sec.3).

All baselines share the same DES environment/topology/distributions/seed;
only the scheduler differs. B1-B5 and ablations A1-A5 are expressed as flag
combinations of a single MilpScheduler plus the reactive RuleScheduler.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

try:
    from .config import ExpConfig
    from .milp_scheduler import FleetState, MilpScheduler, PlanEntry, ScheduleTable, MODES
except ImportError:
    from config import ExpConfig
    from milp_scheduler import FleetState, MilpScheduler, PlanEntry, ScheduleTable, MODES


@dataclass
class SchedulerConfig:
    """Code-level difference flags (protocol Sec.3 table)."""

    use_milp: bool = True
    track: str | None = "cantelli"       # None = deterministic
    deg_aware: bool = True
    allowed_modes: set[str] = field(default_factory=lambda: set(MODES))
    reservation: bool = True
    use_swap: bool = True
    queue_guidance: str = "erlang"       # 'erlang' | 'const'


class RuleScheduler:
    """B1: nearest-first reactive dispatch + threshold charging (no MILP).

    Dispatch is greedy (trucks cycle continuously); replenishment is triggered
    at SOC < soc_trigger to the charging bays (swap only if the charge queue
    spills, decided inside DES). No reservations, no degradation awareness,
    no chance constraint.
    """

    def __init__(self, cfg: ExpConfig, use_swap_on_spill: bool = True, **_: Any):
        self.cfg = cfg
        self.use_swap_on_spill = use_swap_on_spill
        self.solve_records: list[dict[str, Any]] = []
        self.last_scenarios = None
        self.n_timeouts = 0

    def decide(self, state: FleetState, t: float) -> ScheduleTable:
        cfg = self.cfg
        base_slot = int(round(t / cfg.Delta))
        table = ScheduleTable(base_slot, cfg.H, cfg.N)
        for i in range(cfg.N):
            if not state.available[i]:
                mode = "idle"
            elif state.soc[i] < cfg.dist.soc_trigger + 0.10:
                mode = "charge"
            else:
                mode = "haul"
            for tt in range(cfg.H):
                table.put(i, tt, PlanEntry(mode, cfg.deg.soc_hi, cfg.P_c))
        table.meta.update({"solve_sec": 0.0, "status": "rule", "mip_gap": float("nan"),
                           "mip_nodes": 0, "n_binary": 0, "n_cont": 0, "t_min": t,
                           "planned_X": 0.0})
        return table

    # alias to unify interface
    def solve(self, state: FleetState, t: float) -> ScheduleTable:
        return self.decide(state, t)


# name -> SchedulerConfig flags (protocol Sec.3 + Sec.4.2 ablations)
PRESETS: dict[str, dict[str, Any]] = {
    "B1":    {"use_milp": False},
    "B2":    {"track": None},                                   # deterministic MILP
    "B3a":   {"allowed_modes": {"haul", "travel", "charge", "idle"}, "use_swap": False},
    "B3b":   {"allowed_modes": {"haul", "travel", "swap", "idle"}},
    "B4":    {"deg_aware": False},                              # degradation-agnostic
    "B5":    {},                                                # full method (cantelli)
    "B5_saa": {"track": "saa"},
    "A1":    {"track": None},                                   # = B2 (isolate C3)
    "A2":    {"deg_aware": False},                              # = B4 (isolate C2)
    "A3":    {"allowed_modes": {"haul", "travel", "charge", "idle"}, "use_swap": False},
    "A4":    {"reservation": False},                            # isolate C1 right-of-way
    "A5":    {"queue_guidance": "const"},                       # isolate C1 queue lemma
    # Revision (review C-2 / P0-5): B6 = deterministic MILP + fixed safety
    # margin: throughput target inflated by delta in {5%, 10%, 20%}. Same DES,
    # same CRN seeds as B5; only the planner's target differs. Coverage is
    # still evaluated against the ORIGINAL D_target (cfg.D_shift).
    "B6_d05": {"track": None, "target_uplift": 0.05},
    "B6_d10": {"track": None, "target_uplift": 0.10},
    "B6_d20": {"track": None, "target_uplift": 0.20},
    # Review-2 (E9): the delta <= 0.20 grid never reached B5's effective plan
    # margin (delta_plan = 0.665), so it could not isolate the Cantelli
    # mechanism from the size of the margin. These three points extend the grid
    # across and beyond it; B6_d665 is the margin-matched control.
    "B6_d30": {"track": None, "target_uplift": 0.30},
    "B6_d50": {"track": None, "target_uplift": 0.50},
    "B6_d665": {"track": None, "target_uplift": 0.665},
    # ---- ERX revision (referee 1) -----------------------------------------
    # main comment: tighter certificate. B5_T1 = single tangent at the previous
    # step's model variance; B5_AD = cutting-plane outer approximation of the
    # second-order cone (cuts added at the incumbent variance).
    "B5_T1": {"cert_mode": "single_prev"},
    "B5_AD": {"cert_mode": "adaptive", "cert_rounds": 3},
    # comment 3: terminal SoC condition (no net battery depletion over horizon)
    "B5_TS": {"terminal_soc": "initial"},
    # comment 4: deterministic MILP that maximises throughput (no target, no
    # chance constraint, no degradation penalty)
    "B7":    {"track": None, "objective": "max_throughput", "deg_aware": False},
    # comment 6: finite-source M/M/K//N charging queue inside the moment model
    "B5_FIN": {"queue_guidance": "finite"},
    # ERX revision (referee 1, comment 2): moment-calibrated certificate.
    # The two factors are the DES-empirical over model ratios measured on the
    # frozen M02 calibration set (config REV_D055, seeds 2001-2030):
    # mean ratio 345.44/458.94 = 0.7527 and standard-deviation ratio
    # sqrt(1960.1/1434.6) = 1.1105, recomputed by src/erx_analysis.py (S13).
    # The variant is validated on held-out seeds 102001-102030 (config_id 102).
    "B5_CAL": {"cert_mode": "single_prev", "moment_mu_scale": 0.753,
               "moment_sd_scale": 1.110},
}


def make_scheduler(name: str, cfg: ExpConfig,
                   rng: np.random.Generator | None = None):
    """Factory for B1-B5 / A1-A5 (single implementation, flag-controlled)."""
    if name not in PRESETS:
        raise KeyError(f"unknown scheduler {name}; choose from {list(PRESETS)}")
    flags = dict(PRESETS[name])
    use_milp = flags.pop("use_milp", True)
    flags.pop("use_swap", None)  # redundant: expressed via allowed_modes
    if not use_milp:
        return RuleScheduler(cfg)
    track = flags.pop("track", "cantelli")
    if track == "saa":
        pass
    sch = MilpScheduler(cfg, track=track, rng=rng, **flags)
    sch.name = name
    return sch


if __name__ == "__main__":
    cfg = ExpConfig(config_id=0, N=6, fast_mode=True)
    for name in PRESETS:
        s = make_scheduler(name, cfg, rng=np.random.default_rng(1))
        print(name, type(s).__name__)