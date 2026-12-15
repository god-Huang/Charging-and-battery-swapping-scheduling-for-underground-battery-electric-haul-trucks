"""config.py -- Configuration dataclasses, topology and YAML campaign loading.

Implements protocol 02_experiment_protocol.md Sec.7.1 (config.py interface),
Sec.1.2 (UG-1 topology), Sec.1.4 (distribution table), Sec.4 (experiment matrix).

All parameters are literature-transplanted representative values for a
SIMULATION STUDY (protocol Sec.8); no field measurements are used.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class DistConfig:
    """Random-quantity distribution parameters (protocol Sec.1.4)."""

    t_load_mean: float = 4.0          # min, Lognormal mean [2]
    t_load_cv: float = 0.25
    t_dump_mean: float = 3.0          # min, Lognormal mean [2][9]
    t_dump_cv: float = 0.20
    travel_tri_low: float = 0.85      # multiplicative Triangular on link time
    travel_tri_mode: float = 1.0
    travel_tri_high: float = 1.30
    e_cycle_mu: float = 51.0          # kWh/cycle, Normal (truncated > 0) [7][13]
    e_cycle_sigma: float = 8.0
    chg_tri_low: float = 0.95         # charging-time multiplicative perturbation
    chg_tri_mode: float = 1.0
    chg_tri_high: float = 1.10
    mtbf_h: float = 60.0              # h/truck, Exponential; low=120 mid=60 high=30 [12]
    mttr_mean: float = 120.0          # min, Lognormal [12]
    mttr_cv: float = 0.5
    T_nominal: float = 308.0          # K, battery temperature nominal regime [30][31]
    T_accel: float = 318.0            # K, accelerated regime
    T_sd: float = 2.0
    soc_init_lo: float = 0.55         # initial SOC Uniform range
    soc_init_hi: float = 0.85
    soc_trigger: float = 0.25         # reactive replenishment trigger (B1 / fallback)
    soc_emergency: float = 0.15       # hard safety floor in DES


@dataclass
class DegConfig:
    """Semi-empirical degradation parameters (protocol Sec.1.7.2, [30][31])."""

    alpha: float = 4.0
    beta: float = 1.2
    p: float = 1.5
    q: float = 1.3
    Ea: float = 24500.0               # J/mol
    R: float = 8.314                  # J/(mol K)
    Tref: float = 298.0               # K
    z: float = 0.6
    Ah_ref: float = 10000.0           # Ah
    V_nom: float = 600.0              # V
    E_r: float = 528.0                # kWh rated capacity [7]
    soc_lo: float = 0.20              # [20]
    soc_hi: float = 0.80              # [20]
    regime: str = "nominal"           # nominal | accelerated

    @property
    def T_op(self) -> float:
        return self.T_nominal if self.regime == "nominal" else self.T_accel

    # regime is looked up from DistConfig at runtime; keep explicit helper
    T_nominal: float = 308.0
    T_accel: float = 318.0


@dataclass
class Topology:
    """Underground roadway graph (protocol Sec.1.2). nodes/links/sections."""

    name: str
    nodes: list[dict[str, Any]]
    links: list[dict[str, Any]]
    sections: dict[str, list[str]] = field(default_factory=dict)

    def graph(self) -> dict[int, list[tuple[int, str]]]:
        g: dict[int, list[tuple[int, str]]] = {n["id"]: [] for n in self.nodes}
        for lk in self.links:
            g[lk["u"]].append((lk["v"], lk["id"]))
            g[lk["v"]].append((lk["u"], lk["id"]))
        return g

    def link(self, lid: str) -> dict[str, Any]:
        return next(lk for lk in self.links if lk["id"] == lid)

    def path(self, src: int, dst: int) -> list[int]:
        """Shortest node path (BFS) on the undirected graph."""
        if src == dst:
            return [src]
        g = self.graph()
        prev: dict[int, int | None] = {src: None}
        queue = [src]
        while queue:
            u = queue.pop(0)
            for v, _ in g[u]:
                if v not in prev:
                    prev[v] = u
                    if v == dst:
                        out = [v]
                        while prev[out[-1]] is not None:
                            out.append(prev[out[-1]])  # type: ignore[arg-type]
                        return out[::-1]
                    queue.append(v)
        raise ValueError(f"no path {src}->{dst} in topology {self.name}")


def ug1_topology() -> Topology:
    """Baseline UG-1: single-lane bidirectional main line + passing bays."""
    nodes = [
        {"id": 0, "name": "LOAD", "type": "load", "cap": 1},
        {"id": 1, "name": "JW", "type": "junction", "cap": -1},
        {"id": 2, "name": "PA", "type": "passing", "cap": 2},
        {"id": 3, "name": "JM", "type": "junction", "cap": -1},
        {"id": 4, "name": "PB", "type": "passing", "cap": 2},
        {"id": 5, "name": "JE", "type": "junction", "cap": -1},
        {"id": 6, "name": "DUMP", "type": "dump", "cap": 1},
        {"id": 7, "name": "CHG", "type": "charge", "cap": 3},
        {"id": 8, "name": "SWP", "type": "swap", "cap": 1},
        {"id": 9, "name": "PRK", "type": "park", "cap": 20},
    ]
    # travel times: loaded 12 km/h (0.2 km/min), empty 18 km/h (0.3 km/min)
    spec = [
        ("e0", 0, 1, 400), ("e1", 1, 2, 500), ("e2", 2, 3, 600),
        ("e3", 3, 4, 600), ("e4", 4, 5, 500), ("e5", 5, 6, 400),
        ("e6", 1, 7, 120), ("e7", 5, 8, 120), ("e8", 3, 9, 100),
    ]
    links = []
    for lid, u, v, L in spec:
        links.append({
            "id": lid, "u": u, "v": v, "L": L, "cap": 1, "bidir": True,
            "t_loaded": round(L / 1000 / 0.20, 4),
            "t_empty": round(L / 1000 / 0.30, 4),
        })
    sections = {"S1": ["e1", "e2"], "S2": ["e3", "e4"],
                "e6": ["e6"], "e7": ["e7"], "e8": ["e8"]}
    return Topology("UG-1", nodes, links, sections)


def load_topology(path: str | Path) -> Topology:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return Topology(d["name"], d["nodes"], d["links"], d.get("sections", {}))


@dataclass
class ExpConfig:
    """One experiment configuration (protocol Sec.4 / Sec.7.1)."""

    config_id: int
    name: str = "BASE"
    N: int = 10
    P_c: float = 500.0                # kW per bay [7][13]
    tau_s: float = 5.0                # min swap time [1]
    C: int = 3                        # charging bays
    S: int = 1                        # swap stalls
    B_stock: int = 4                  # full batteries at station
    epsilon: float = 0.10
    K: int = 50                       # SAA scenarios
    topo: str = "UG-1"
    rho_D: float = 0.8                # target load factor
    w_deg: float = 0.5                # degradation penalty weight
    track: str = "cantelli"           # cantelli | saa | deterministic
    scheduler: str = "B5"
    Delta: float = 5.0                # min per slot
    H: int = 24                       # horizon slots
    R: int = 3                        # re-solve period (slots)
    T_shift: float = 480.0            # min
    T_warm: float = 120.0             # min
    reps: int = 30
    payload: float = 35.0             # t [2][9]
    cyc_time: float = 32.0            # min nominal cycle (15 haul + 10 return + 4 load + 3 dump)
    e_travel: float = 4.0             # kWh per travel-mode slot (representative repositioning)
    P_c_stock: float | None = None    # station recharge power; default = P_c
    f_idle_lb: float = 0.05           # analytic min link-wait fraction (representative, Sec.6.3)
    q_spill: float = 3.0              # queue-spill re-solve trigger
    dev_tol: float = 0.05             # throughput-deviation re-solve trigger
    resolve_cooldown: float = 5.0     # min between event-triggered re-solves
    max_solves: int = 48              # hard cap of MILP solves per shift
    time_limit: float = 5.0           # HiGHS per-step wall-clock limit (s)
    mip_rel_gap: float = 0.01
    fast_mode: bool = False           # H=16, K=20
    n_tangent: int = 5                # tangent breakpoints in the Cantelli sigma_ub
                                      # outer approximation (review-2 sensitivity);
                                      # 5 == historical (0.5,1,2,4,8) x payload^2*N
    tangent_lo: float = 0.5           # widest/narrowest breakpoint multipliers of the
    tangent_hi: float = 8.0           # tangent family (review-2 E10b)
    f_queue_cap: float = 0.30         # cap on the Erlang-C charging-queue fraction
    dist: DistConfig = field(default_factory=DistConfig)
    deg: DegConfig = field(default_factory=DegConfig)

    def __post_init__(self) -> None:
        if self.fast_mode:
            self.H = min(self.H, 16)
            self.K = min(self.K, 20)
        if self.P_c_stock is None:
            self.P_c_stock = self.P_c
        if isinstance(self.dist, dict):
            self.dist = DistConfig(**self.dist)
        if isinstance(self.deg, dict):
            self.deg = DegConfig(**self.deg)

    # ---- derived quantities -------------------------------------------------
    @property
    def kappa(self) -> float:
        """Cantelli coefficient sqrt((1-eps)/eps)."""
        return math.sqrt((1.0 - self.epsilon) / self.epsilon)

    @property
    def D_shift(self) -> float:
        """Target throughput over the 8-h shift (tons)."""
        return self.rho_D * self.N * self.payload * self.T_shift / self.cyc_time

    @property
    def D_horizon(self) -> float:
        """Target throughput over the MILP horizon (tons)."""
        return self.rho_D * self.N * self.payload * (self.H * self.Delta) / self.cyc_time

    @property
    def mtbf_min(self) -> float:
        return self.dist.mtbf_h * 60.0

    @property
    def T_op(self) -> float:
        return self.dist.T_nominal if self.deg.regime == "nominal" else self.dist.T_accel

    @property
    def section_ids(self) -> list[str]:
        return ["S1", "S2", "e6", "e7", "e8"]

    def topology(self) -> Topology:
        if self.topo == "UG-1":
            return ug1_topology()
        p = PROJECT_ROOT / "configs" / f"topology_{self.topo}.json"
        if p.exists():
            return load_topology(p)
        raise NotImplementedError(f"topology {self.topo} not available (pending)")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path) -> ExpConfig:
    """Load a single ExpConfig from a YAML/JSON file."""
    p = Path(path)
    d = yaml.safe_load(p.read_text(encoding="utf-8")) if p.suffix in (".yaml", ".yml") \
        else json.loads(p.read_text(encoding="utf-8"))
    if "base" in d:  # campaign-style file: return the BASE config
        base = dict(d["base"])
        base.setdefault("config_id", 0)
        return ExpConfig(**base)
    return ExpConfig(**d)


def load_campaign(path: str | Path) -> list[ExpConfig]:
    """Load configs/main.yaml: base defaults + per-config overrides.

    Each entry: {config_id, name, schedulers:[...], reps, overrides:{...}}.
    Returns one ExpConfig per (config) with `scheduler` left as the entry's
    first scheduler; run_experiments expands the scheduler list separately.
    """
    d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    base = d.get("base", {})
    out: list[ExpConfig] = []
    for entry in d["configs"]:
        kw = dict(base)
        kw.update(entry.get("overrides", {}))
        kw["config_id"] = entry["config_id"]
        kw["name"] = entry.get("name", f"C{entry['config_id']}")
        kw["reps"] = entry.get("reps", base.get("reps", 30))
        scheds = entry.get("schedulers", ["B5"])
        kw["scheduler"] = scheds[0]
        cfg = ExpConfig(**kw)
        cfg.schedulers = scheds  # type: ignore[attr-defined]
        out.append(cfg)
    return out


if __name__ == "__main__":
    # quick self-check
    t = ug1_topology()
    assert t.path(0, 6) == [0, 1, 2, 3, 4, 5, 6]
    assert t.path(6, 7) == [6, 5, 4, 3, 2, 1, 7]
    c = ExpConfig(config_id=1)
    print("kappa(0.10) =", round(c.kappa, 4), " D_shift =", c.D_shift)
    print("topology OK:", len(t.nodes), "nodes,", len(t.links), "links")