"""degradation.py -- Semi-empirical Li-ion capacity degradation (protocol Sec.1.7).

Model structure transplanted from [30] (Li & Qu 2026) and [31] (Xu et al. 2023):
    Q_loss% = (alpha*DoD^p + beta*C_rate^q) * exp[-Ea/R*(1/T - 1/Tref)] * (Ah/Ah_ref)^z
    SoH = 1 - Q_loss/100 ;  cap = E_r * SoH

Coefficients are representative values matched to literature EOL magnitudes
(nominal ~2450 cycles, accelerated ~595 cycles); NOT a fit to a specific cell.
Step-wise update keeps cap a parameter inside each MILP step (no bilinearity).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

try:
    from .config import DegConfig
except ImportError:  # script execution from src/
    from config import DegConfig


@dataclass
class CycleObs:
    """One observed discharge episode (between replenishments) from DES.

    DoD is the episode depth (soc after replenishment -> soc at next
    replenishment), matching the protocol's nominal calibration DoD=0.6.
    `ah` aggregates all haul cycles inside the episode; `n_cycles` lets the
    step-wise update weight cycle counts correctly.
    """

    dod: float                # episode depth of discharge
    c_rate_dis: float         # episode energy / (episode duration * cap)
    c_rate_chg: float         # C-rate of the replenishment that started episode
    T: float                  # battery temperature (K)
    ah: float                 # episode Ah throughput = sum(E_kWh)*1000/V_nom
    cycle_time: float         # min (episode duration)
    n_cycles: int = 1         # haul cycles inside the episode


@dataclass
class BattState:
    """Per-truck battery state, updated between MILP steps (protocol Sec.1.7.3)."""

    Ah: float = 0.0
    soh: float = 1.0
    dod_sum: float = 0.0
    cr_sum: float = 0.0       # weighted (by Ah) mean C-rate exposure
    T_sum: float = 0.0
    n_cycles: int = 0
    history: list[tuple[float, float]] = field(default_factory=list)  # (Ah, soh)

    def cap(self, E_r: float) -> float:
        return E_r * self.soh

    @property
    def dod_avg(self) -> float:
        return self.dod_sum / self.n_cycles if self.n_cycles else 0.6

    @property
    def cr_avg(self) -> float:
        return self.cr_sum / self.Ah if self.Ah > 0 else 0.5

    @property
    def T_avg(self) -> float:
        return self.T_sum / self.n_cycles if self.n_cycles else 308.0


def q_loss(Ah: float, DoD: float, C_rate: float, T: float, cfg: DegConfig) -> float:
    """Cumulative capacity loss in percent (protocol Eq. Sec.1.7.1).

    Accepts scalar or numpy-array Ah (vectorized for analytic SoH curves).
    """
    k = cfg.alpha * DoD ** cfg.p + cfg.beta * C_rate ** cfg.q
    arr = math.exp(-(cfg.Ea / cfg.R) * (1.0 / T - 1.0 / cfg.Tref))
    return k * arr * (np.maximum(Ah, 0.0) / cfg.Ah_ref) ** cfg.z


def soh_update(state: BattState, cycles: list[CycleObs], cfg: DegConfig) -> BattState:
    """Step-wise update with newly observed cycles (protocol Sec.1.7.3).

    C_rate exposure uses the Ah-weighted mean of max(discharge, charge) C-rate.
    """
    for cyc in cycles:
        state.Ah += cyc.ah
        state.dod_sum += cyc.dod * cyc.n_cycles
        cr = max(cyc.c_rate_dis, cyc.c_rate_chg)
        state.cr_sum += cr * cyc.ah
        state.T_sum += cyc.T * cyc.n_cycles
        state.n_cycles += cyc.n_cycles
    if state.Ah > 0:
        state.soh = 1.0 - q_loss(state.Ah, state.dod_avg, state.cr_avg,
                                 state.T_avg, cfg) / 100.0
        state.history.append((state.Ah, state.soh))
    return state


def ah_eol(DoD: float, C_rate: float, T: float, cfg: DegConfig,
           target: float = 20.0) -> float:
    """Ah throughput at which Q_loss reaches `target`% (bisection, Sec.5.1.7)."""
    lo, hi = 0.0, 1e8
    if q_loss(hi, DoD, C_rate, T, cfg) < target:
        return float("inf")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if q_loss(mid, DoD, C_rate, T, cfg) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-6:
            break
    return 0.5 * (lo + hi)


def cycles_eol(DoD: float, C_rate: float, T: float, ah_per_cycle: float,
               cfg: DegConfig, target: float = 20.0) -> float:
    """Equivalent cycles to EOL (analytic; protocol Sec.5.1.7)."""
    if ah_per_cycle <= 0:
        return float("inf")
    return ah_eol(DoD, C_rate, T, cfg, target) / ah_per_cycle


def pwl_power(x: float, breakpoints: np.ndarray, power: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Incremental-method PWL coefficients for f(x)=x**power (protocol Sec.1.7.4).

    Returns (breakpoints b, values f(b), segment slopes s). For convex powers
    (p, q > 1) the secant PWL is an UPPER approximation; when the PWL value is
    minimized, the incremental LP fills segments in order without binaries
    (equivalently, deg >= max_l secant_l(x) is a binary-free epigraph).
    """
    b = np.asarray(breakpoints, dtype=float)
    f = b ** power
    s = np.diff(f) / np.diff(b)
    return b, f, s


def secant_epigraph(b: np.ndarray, f: np.ndarray, s: np.ndarray) -> list[tuple[float, float]]:
    """Secant lines (slope, intercept): g_l(x) = s_l*x + (f_l - s_l*b_l).

    For convex f, max_l g_l(x) >= f(x) on [b_0, b_L] -> conservative penalty.
    """
    return [(float(sl), float(fl - sl * bl)) for sl, bl, fl in zip(s, b[:-1], f[:-1])]


# Default breakpoint grids (protocol Sec.1.7.4; extended to 0 so per-slot
# small DoD / C-rate values stay inside the domain).
DOD_BP = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
CR_BP = np.array([0.0, 0.3, 0.6, 0.9, 1.2, 1.5])


if __name__ == "__main__":
    cfg = DegConfig()
    # Protocol Appendix A unit checks
    ah_nom = ah_eol(0.6, 0.5, 308.0, cfg)
    ah_acc = ah_eol(0.8, 1.0, 318.0, cfg)
    print(f"nominal Ah_EOL = {ah_nom:,.0f} (protocol ~208,286), cycles = {ah_nom/85:,.0f} (~2450)")
    print(f"accel   Ah_EOL = {ah_acc:,.0f} (protocol ~50,538), cycles = {ah_acc/85:,.0f} (~595)")
    assert abs(ah_nom - 208286) / 208286 < 0.01
    assert abs(ah_acc - 50538) / 50538 < 0.01
    # PWL upper-approximation error check on DoD^1.5 over [0.2, 1.0]
    b, f, s = pwl_power(0.0, DOD_BP, 1.5)
    lines = secant_epigraph(b, f, s)
    xs = np.linspace(0.0, 1.0, 1001)
    pwl = np.max([sl * xs + ic for sl, ic in lines], axis=0)
    err = np.max(pwl - xs ** 1.5)
    print(f"PWL DoD^1.5 max over-approx error = {err:.4f} (>=0 required: {np.all(pwl >= xs**1.5 - 1e-12)})")
    assert np.all(pwl >= xs ** 1.5 - 1e-12)
    print("degradation self-check OK")