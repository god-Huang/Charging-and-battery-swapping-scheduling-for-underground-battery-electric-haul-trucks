"""queueing_bounds.py -- Erlang-C / M/M/c analytic bounds (protocol Sec.6).

Lemma: charging bays form an M/M/C queue; swapping stalls an M/M/S queue.
Little's law converts sojourn time into unavailable-time fractions, giving a
conservative N_eff lower bound and a strict throughput upper bound.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

try:
    from .config import ExpConfig
except ImportError:
    from config import ExpConfig


def erlang_c(c: int, a: float) -> float:
    """Erlang-C delay probability C(c, a) for offered load a (Erlang), c servers.

    rho = a/c >= 1  ->  unstable, returns 1.0 (protocol Sec.6.2).
    """
    if a <= 0:
        return 0.0
    rho = a / c
    if rho >= 1.0:
        return 1.0
    # sum_{k=0}^{c-1} a^k/k!
    term = 1.0
    s = 1.0
    for k in range(1, c):
        term *= a / k
        s += term
    last = term * a / c            # a^c / c!
    numer = last * c / (c - a)
    return numer / (s + numer)


def mmc_wq(c: int, lam: float, mu: float) -> float:
    """Mean queue wait W_q (min) of M/M/c; inf if unstable."""
    if lam <= 0:
        return 0.0
    a = lam / mu
    if a / c >= 1.0:
        return float("inf")
    return erlang_c(c, a) / (c * mu - lam)


# ---------------------------------------------------------------------------
# ERX revision (referee 1, comment 6): finite-source M/M/K//N charging queue.
# With N = 6 trucks the arrival process is NOT Poisson: a truck that is
# queueing or charging cannot generate another replenishment request, so the
# arrival rate falls as the queue builds. The Erlang-C (infinite-source) model
# therefore overstates the offered load. The finite-source (machine-repairman)
# model has state n = number of trucks in the charging system, n = 0..N,
# birth rate (N - n) * lam_i and death rate min(n, K) * mu.
# ---------------------------------------------------------------------------
@dataclass
class FiniteSourceBounds:
    """Steady-state quantities of the M/M/K//N charging queue."""

    N: int
    K: int
    lambda_i: float          # per-truck request rate (1/min)
    mu: float                # per-bay service rate (1/min)
    lambda_eff: float        # realised fleet arrival rate (1/min)
    rho_eff: float           # lambda_eff / (K * mu)
    p_n: list[float]         # state probabilities
    wq: float                # mean queue wait (min)
    w: float                 # mean sojourn time in the charging system (min)
    f_chg: float             # fraction of truck time unavailable for charging
    p_wait: float            # probability an arriving truck has to queue
    stable: bool


def finite_source_wq(N: int, K: int, lam_i: float, mu: float) -> tuple[float, float, list[float]]:
    """Mean queue wait W_q, effective arrival rate and state probabilities of
    the finite-source M/M/K//N queue (machine-repairman model)."""
    if K <= 0:
        return float("inf"), 0.0, []
    if lam_i <= 0:
        p = [1.0] + [0.0] * N
        return 0.0, 0.0, p
    # relative state probabilities by the birth-death recursion
    rel = [1.0]
    for n in range(1, N + 1):
        birth = (N - n + 1) * lam_i
        death = min(n, K) * mu
        rel.append(rel[-1] * birth / death)
    tot = sum(rel)
    p = [r / tot for r in rel]
    lq = sum(max(0, n - K) * p[n] for n in range(N + 1))
    lam_eff = sum((N - n) * lam_i * p[n] for n in range(N + 1))
    wq = lq / lam_eff if lam_eff > 0 else 0.0
    return wq, lam_eff, p


def finite_source_bounds(cfg: ExpConfig, swap_frac: float = 0.0) -> FiniteSourceBounds:
    """Finite-source analogue of the charging-queue part of compute_bounds()."""
    E_r = cfg.deg.E_r
    dE = (cfg.deg.soc_hi - cfg.deg.soc_lo) * E_r
    T_between = dE / cfg.dist.e_cycle_mu * cfg.cyc_time
    lam_i = 1.0 / T_between                      # per-truck request rate
    t_chg = dE / cfg.P_c * 60.0
    mu = 1.0 / t_chg
    K = cfg.C
    wq, lam_eff, p = finite_source_wq(cfg.N, K, lam_i, mu)
    w = wq + t_chg
    f_chg = lam_eff * w / cfg.N
    p_wait = sum(p[n] for n in range(K, cfg.N + 1)) if p else 0.0
    return FiniteSourceBounds(
        N=cfg.N, K=K, lambda_i=lam_i, mu=mu, lambda_eff=lam_eff,
        rho_eff=lam_eff / (K * mu) if K * mu > 0 else float("inf"),
        p_n=p, wq=wq, w=w, f_chg=f_chg, p_wait=p_wait,
        stable=math.isfinite(wq) and math.isfinite(f_chg),
    )


@dataclass
class QueueBounds:
    lambda_c: float
    mu_c: float
    a_erlang: float
    rho: float
    erlang_c_val: float
    wq_analytic: float
    w_analytic: float
    f_chg: float
    f_swap: float
    f_fault: float
    f_idle: float
    neff_lb: float
    avail_lb: float
    thr_ub: float
    thr_lb_est: float
    stable: bool


def compute_bounds(cfg: ExpConfig, swap_frac: float = 0.0,
                   f_idle: float | None = None) -> QueueBounds:
    """Analytic bounds for a configuration (protocol Sec.6.1-6.4).

    swap_frac: fraction of replenishments done by swapping (0 = all charging,
    the conservative prior used for the a-priori bound).
    """
    E_r = cfg.deg.E_r
    dE = (cfg.deg.soc_hi - cfg.deg.soc_lo) * E_r          # kWh per replenishment
    T_between = dE / cfg.dist.e_cycle_mu * cfg.cyc_time    # min between replenishments
    lam_total = cfg.N / T_between                          # replenishments/min (fleet)
    lam_c = lam_total * (1.0 - swap_frac)
    lam_s = lam_total * swap_frac
    t_chg = dE / cfg.P_c * 60.0                            # min
    mu_c = 1.0 / t_chg
    a = lam_c / mu_c
    rho = a / cfg.C if cfg.C > 0 else float("inf")
    wq = mmc_wq(cfg.C, lam_c, mu_c) if cfg.C > 0 else float("inf")
    w = wq + t_chg
    f_chg = lam_c * w / cfg.N if math.isfinite(w) else 1.0
    # swap station: M/M/S with triangular service ~ mean tau_s (+ travel excluded)
    if swap_frac > 0 and cfg.S > 0:
        mu_s = 1.0 / cfg.tau_s
        wq_s = mmc_wq(cfg.S, lam_s, mu_s)
        w_s = wq_s + cfg.tau_s
        f_swap = lam_s * w_s / cfg.N if math.isfinite(w_s) else 1.0
    else:
        f_swap = 0.0
    f_fault = cfg.dist.mttr_mean / (cfg.mtbf_min + cfg.dist.mttr_mean)
    f_idle = cfg.f_idle_lb if f_idle is None else f_idle
    avail_lb = max(0.0, 1.0 - f_chg - f_swap - f_fault - f_idle)
    neff_lb = cfg.N * avail_lb
    thr_ub = cfg.N * (1.0 - f_fault) * cfg.payload / cfg.cyc_time * cfg.T_shift
    thr_lb_est = neff_lb * cfg.payload / cfg.cyc_time * cfg.T_shift
    return QueueBounds(
        lambda_c=lam_c, mu_c=mu_c, a_erlang=a, rho=rho,
        erlang_c_val=erlang_c(cfg.C, a) if cfg.C > 0 else 1.0,
        wq_analytic=wq, w_analytic=w, f_chg=f_chg, f_swap=f_swap,
        f_fault=f_fault, f_idle=f_idle, neff_lb=neff_lb, avail_lb=avail_lb,
        thr_ub=thr_ub, thr_lb_est=thr_lb_est,
        stable=math.isfinite(wq) and math.isfinite(f_swap),
    )


def neff_lower_bound(cfg: ExpConfig, f_queue: float = 0.0) -> float:
    """Protocol-signature wrapper: N_eff lower bound with extra queue fraction."""
    b = compute_bounds(cfg)
    return max(0.0, cfg.N * (b.avail_lb - f_queue))


def throughput_upper_bound(cfg: ExpConfig) -> float:
    """Trivial throughput upper bound (only faults deducted), tons/shift.

    Revision (review B-4/N-16): this bound is INSENSITIVE to single-lane
    capacity and is demoted to a "trivial upper bound"; see
    lane_throughput_upper_bound() for the lane-capacity-aware bound.
    """
    return compute_bounds(cfg).thr_ub


def lane_throughput_upper_bound(cfg: ExpConfig) -> dict:
    """Lane-capacity-aware throughput upper bound (review B-4 / P1-5, E7).

    Every production cycle traverses each main-line link exactly once loaded
    and once empty. Each link is a cap-1 resource, so per cycle it is occupied
    for occ_l = t_loaded_l + t_empty_l minutes (nominal times; the triangular
    perturbation has mean 1.05 >= 1, so nominal occupancy lower-bounds actual
    occupancy and the resulting rate is a valid UPPER bound). Same-direction
    truck platooning can pipeline through consecutive links, hence the binding
    constraint is the single bottleneck LINK (not the whole section):

        cycles_ub = T_shift / max_l occ_l ;  lane_ub = payload * cycles_ub

    For UG-1 the bottleneck is e2/e3 (3.0 loaded + 2.0 empty = 5.0 min/cycle
    = 1 slot of exclusive occupancy per cycle) -> 96 cycles/shift = 3360 t,
    INDEPENDENT of N. Loader/dumper service capacities give additional bounds.
    The combined bound min(trivial, lane, loader, dumper) binds at N >= 7 and
    restores discriminative power at N=10 (review N-16).
    """
    topo = cfg.topology()
    main_ids = ("e0", "e1", "e2", "e3", "e4", "e5")
    occ = {lk["id"]: lk["t_loaded"] + lk["t_empty"]
           for lk in topo.links if lk["id"] in main_ids}
    bottleneck = max(occ, key=occ.get)
    occ_min = occ[bottleneck]
    cycles_ub = cfg.T_shift / occ_min
    lane_ub = cycles_ub * cfg.payload
    loader_ub = cfg.T_shift / cfg.dist.t_load_mean * cfg.payload
    dumper_ub = cfg.T_shift / cfg.dist.t_dump_mean * cfg.payload
    trivial = compute_bounds(cfg).thr_ub
    combined = min(trivial, lane_ub, loader_ub, dumper_ub)
    sec_bottleneck = {}
    for sec, lids in topo.sections.items():
        lids_main = [l for l in lids if l in occ]
        if lids_main:
            b = max(lids_main, key=lambda l: occ[l])
            sec_bottleneck[sec] = {"link": b, "occ_min": occ[b],
                                   "slots_per_cycle": occ[b] / cfg.Delta}
    return {"occ_per_link": occ, "bottleneck_link": bottleneck,
            "occ_min": occ_min, "cycles_ub": cycles_ub, "lane_ub": lane_ub,
            "loader_ub": loader_ub, "dumper_ub": dumper_ub,
            "trivial_ub": trivial, "combined_ub": combined,
            "sections": sec_bottleneck}


if __name__ == "__main__":
    # Protocol Sec.6.5 unit checks: c=3, lam=0.04, mu=1/45 -> W_q=13.3 min
    wq3 = mmc_wq(3, 0.04, 1 / 45)
    wq2 = mmc_wq(2, 0.04, 1 / 45)
    wq1 = mmc_wq(1, 0.04, 1 / 45)
    print(f"W_q(c=3) = {wq3:.2f} min (expect 13.3)")
    print(f"W_q(c=2) = {wq2:.2f} min (expect 191.8)")
    print(f"W_q(c=1) = {wq1} (expect inf)")
    assert abs(wq3 - 13.3) < 0.1 and abs(wq2 - 191.8) < 0.5 and math.isinf(wq1)
    cfg = ExpConfig(config_id=0, N=6, C=3, P_c=500)
    b = compute_bounds(cfg)
    print(f"BASE6 bounds: rho={b.rho:.3f} W_q={b.wq_analytic:.2f} "
          f"N_eff_lb={b.neff_lb:.2f} thr_ub={b.thr_ub:.0f} t/shift")
    print("queueing self-check OK")