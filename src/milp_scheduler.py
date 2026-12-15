"""milp_scheduler.py -- Rolling-horizon MILP scheduler (protocol Sec.2).

Full model: mode exclusivity, linear SOC dynamics (cap is a step parameter,
no bilinearity), count-based bay/stall capacity, single-lane right-of-way
reservations with aggregate direction binaries (McCormick), swap battery
inventory dynamics, PWL degradation penalty (convex secant epigraph,
binary-free incremental equivalent), and the chance-constrained throughput
guarantee in two tracks:

* Cantelli DRO track (Sec.2.6a): mu_X - kappa*sigma_ub >= D with sigma_ub a
  tangent outer-approximation of sqrt(v_var). The Bernoulli variance factor
  (1 - a_i) is frozen at the previous step's availability (sequential
  linearization, same philosophy as the step-wise capacity update C2).
* SAA track (Sec.2.6b): K scenarios, X_k >= D - M*z_k, sum z <= floor(eps*K).

Solver: scipy.optimize.milp (HiGHS), sparse csr_matrix, time_limit=5 s,
mip_rel_gap=0.01, threads=1; on timeout the incumbent is used (status=1).
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

try:
    from .config import ExpConfig
    from .degradation import DOD_BP, CR_BP, pwl_power, secant_epigraph
    from .queueing_bounds import compute_bounds, finite_source_bounds
except ImportError:
    from config import ExpConfig
    from degradation import DOD_BP, CR_BP, pwl_power, secant_epigraph
    from queueing_bounds import compute_bounds, finite_source_bounds

log = logging.getLogger(__name__)

MODES = ["haul", "travel", "charge", "swap", "idle"]
M_IDX = {m: k for k, m in enumerate(MODES)}

# Tangent breakpoints for the sigma_ub = sqrt(v_var) outer approximation.
# J = 5 reproduces the historical campaign grid exactly; larger J gives a
# tighter (lower) sigma_ub and therefore a smaller plan inflation.
_TANGENT_HIST = (0.5, 1.0, 2.0, 4.0, 8.0)


def tangent_mults(j: int, lo: float = 0.5, hi: float = 8.0) -> tuple[float, ...]:
    """Log-spaced multipliers of v0 = mult * payload^2 * N for the tangent cuts.

    The binding tangent at the operating variance is the one whose breakpoint is
    FURTHEST above it (sqrt is concave, so every tangent is an upper bound and
    the LP takes sigma_ub >= max_j tangent_j); the count j therefore matters far
    less than the widest breakpoint hi, which is why both knobs are exposed.
    """
    j = int(j)
    if j <= 0:
        raise ValueError("n_tangent must be >= 1")
    if j == 5 and lo == 0.5 and hi == 8.0:
        return _TANGENT_HIST
    if j == 1:
        return (1.0,)
    return tuple(math.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * i / (j - 1))
                 for i in range(j))


@dataclass
class FleetState:
    """Snapshot passed from DES to the scheduler at a rolling step."""

    t_min: float
    soc: np.ndarray                 # (N,)
    soh: np.ndarray                 # (N,)
    available: np.ndarray           # (N,) bool
    repair_remaining: np.ndarray    # (N,) min, 0 if available
    stock: int                      # full batteries at swap station
    prev_repl_frac: np.ndarray      # (N,) previous charge+swap slot fraction
    f_queue: float = 0.0            # Erlang-C queue fraction estimate


@dataclass
class PlanEntry:
    mode: str
    target_soc: float = 0.8
    charge_kW: float = 0.0


class ScheduleTable:
    """(truck, absolute slot) -> PlanEntry, plus solve metadata."""

    def __init__(self, base_slot: int, H: int, N: int):
        self.base_slot = base_slot
        self.H = H
        self.N = N
        self.entries: dict[tuple[int, int], PlanEntry] = {}
        self.meta: dict[str, Any] = {}

    def put(self, i: int, t_rel: int, entry: PlanEntry) -> None:
        self.entries[(i, self.base_slot + t_rel)] = entry

    def get(self, i: int, abs_slot: int) -> PlanEntry | None:
        return self.entries.get((i, abs_slot))

    def mode_at(self, i: int, abs_slot: int) -> str:
        e = self.get(i, abs_slot)
        return e.mode if e else "haul"


@dataclass
class MILPModel:
    c: np.ndarray
    A: csr_matrix
    lb: np.ndarray
    ub: np.ndarray
    vlb: np.ndarray
    vub: np.ndarray
    integrality: np.ndarray
    index: dict[str, Any]
    n_binary: int
    n_cont: int


class MilpScheduler:
    """Rolling MILP scheduler covering B2-B5 and ablations via flags."""

    def __init__(self, cfg: ExpConfig, track: str | None = "cantelli",
                 deg_aware: bool = True, mixed: bool = True,
                 reservation: bool = True, allowed_modes: set[str] | None = None,
                 queue_guidance: str = "erlang", rng: np.random.Generator | None = None,
                 target_uplift: float = 0.0,
                 cert_mode: str = "family",
                 cert_rounds: int = 3,
                 objective: str = "target",
                 terminal_soc: float | str | None = None,
                 moment_mu_scale: float = 1.0,
                 moment_sd_scale: float = 1.0):
        self.cfg = cfg
        self.track = track                    # None/'deterministic' | 'cantelli' | 'saa'
        self.deg_aware = deg_aware
        self.mixed = mixed
        self.reservation = reservation
        self.allowed_modes = allowed_modes or set(MODES)
        self.queue_guidance = queue_guidance  # 'erlang' | 'const' (A5) | 'finite'
        # Revision (review C-2 / P0-5): B6 safety-margin baseline = deterministic
        # MILP with the throughput target inflated by delta (D*(1+delta)).
        # target_uplift=0 reproduces every pre-revision scheduler exactly.
        self.target_uplift = float(target_uplift)
        # ERX revision (referee 1, main comment): certificate tightness.
        #   'family'      historical fixed tangent family (0.5..8 x payload^2 N)
        #   'single_prev' one tangent at the previous step's model variance
        #   'adaptive'    cutting-plane outer approximation of the second-order
        #                 cone, cuts added at the incumbent variance until the
        #                 sigma_ub / sqrt(v_var) gap closes (cert_rounds cap)
        self.cert_mode = cert_mode
        self.cert_rounds = int(cert_rounds)
        # ERX revision (referee 1, comment 4): B7 deterministic throughput
        # maximisation (no target, no chance constraint).
        self.objective = objective
        # ERX revision (referee 1, comment 3): terminal SoC condition.
        #   None          no terminal condition (historical behaviour)
        #   'initial'     end-of-horizon SoC >= the truck's SoC at the step
        #   float         end-of-horizon SoC >= that fixed level
        self.terminal_soc = terminal_soc
        # ERX revision (referee 1, comment 2): moment calibration. The modelled
        # mean is evaluated on the plan and is empirically optimistic; the
        # modelled variance assumes independent trucks. These two factors scale
        # the first and second moment to the DES-empirical ratios measured on
        # the frozen campaign (calibration set), so that the certificate can be
        # validated on held-out seeds.
        self.moment_mu_scale = float(moment_mu_scale)
        self.moment_sd_scale = float(moment_sd_scale)
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.solve_records: list[dict[str, Any]] = []
        self.last_scenarios: list[dict[str, Any]] | None = None
        self.n_timeouts = 0
        self._prev_repl: np.ndarray | None = None
        self._prev_theta: np.ndarray | None = None
        self._prev_table: ScheduleTable | None = None
        self._cantelli_meta: dict[str, Any] | None = None
        self._last_cap: np.ndarray | None = None
        self._last_D: float = 0.0
        self._prev_vvar: float | None = None
        self._cut_v0: list[float] = [float(cfg.payload ** 2 * cfg.N)]
        cfg_b = compute_bounds(cfg)
        self._T_between = (cfg.deg.soc_hi - cfg.deg.soc_lo) * cfg.deg.E_r / cfg.dist.e_cycle_mu * cfg.cyc_time
        # f_queue = queue-wait fraction of truck time (the MILP already prices
        # charging occupancy through the mode assignment, so only the ADDITIONAL
        # queueing wait belongs in the availability discount)
        self._f_queue_erlang = min(cfg.f_queue_cap, (cfg_b.wq_analytic / max(1e-9, self._T_between)) if math.isfinite(cfg_b.wq_analytic) else cfg.f_queue_cap)
        # ERX revision (referee 1, comment 6): finite-source M/M/K//N queue,
        # same queue-wait-fraction definition as the Erlang-C version.
        fs = finite_source_bounds(cfg)
        self._f_queue_finite = min(cfg.f_queue_cap, fs.wq / max(1e-9, self._T_between))

    # ------------------------------------------------------------------ build
    def build_model(self, state: FleetState) -> MILPModel:
        cfg = self.cfg
        N, H = cfg.N, cfg.H
        Delta, cyc_time = cfg.Delta, cfg.cyc_time
        cyc_per_slot = Delta / cyc_time
        E_r = cfg.deg.E_r
        cap = E_r * state.soh if self.deg_aware else np.full(N, E_r)
        cap = np.maximum(cap, 0.5 * E_r)
        soc_init = np.clip(state.soc, cfg.deg.soc_lo, cfg.deg.soc_hi)
        Pmax = cfg.P_c * Delta / 60.0                       # kWh/slot
        D = cfg.D_horizon * (1.0 + self.target_uplift)
        self._last_cap = cap
        self._last_D = D
        allow_charge = ("charge" in self.allowed_modes) and cfg.C > 0
        allow_swap = ("swap" in self.allowed_modes) and cfg.S > 0

        idx: dict[str, Any] = {}
        vlb: list[float] = []
        vub: list[float] = []
        integ: list[int] = []
        cost: list[float] = []

        def newvar(name: str, shape: tuple[int, ...], lb: float, ub: float,
                   binary: bool, c: float = 0.0) -> np.ndarray:
            size = int(np.prod(shape)) if shape else 1
            base = len(vlb)
            arr = np.arange(base, base + size).reshape(shape) if shape else np.array(base)
            idx[name] = arr
            vlb.extend([lb] * size)
            vub.extend([ub] * size)
            integ.extend([1 if binary else 0] * size)
            cost.extend([c] * size)
            return arr

        x = newvar("x", (N, H, 5), 0, 1, True)
        soc = newvar("soc", (N, H), cfg.deg.soc_lo, cfg.deg.soc_hi, False)
        e = newvar("e", (N, H), 0, Pmax if allow_charge else 0.0, False)
        theta = newvar("theta", (N, H), 0, cyc_per_slot, False)
        nswap = newvar("nswap", (N, H), 0, 1 if allow_swap else 0, True)
        w_deg = cfg.w_deg if self.deg_aware else 0.0
        degd = newvar("degd", (N, H), 0, 1e3, False, c=w_deg * cfg.deg.alpha)
        degc = newvar("degc", (N, H), 0, 1e3, False, c=w_deg * cfg.deg.beta)
        # NOTE: degd/degc already hold alpha*PWL / beta*PWL via epigraph rows.
        if self.reservation:
            # With cap_l = 1, at most one truck enters a section per slot, so
            # opposing-direction exclusivity is implied by the entry capacity
            # (the protocol's u_bwd + McCormick rf/rb layer is redundant and
            # was removed for solve-time tractability -- documented).
            r = newvar("r", (N, H, 5), 0, 1, True)
        vvar = newvar("v_var", (), 0, 1e9, False)
        sigub = newvar("sigma_ub", (), 0, 1e6, False)
        slack = newvar("slack", (), 0, 1e6, False, c=1000.0)
        slack_c = newvar("slack_c", (), 0, 1e6, False, c=1000.0)
        z = None
        if self.track == "saa":
            z = newvar("z", (cfg.K,), 0, 1, True)
        Bst = newvar("Bstock", (H,), 0, max(cfg.B_stock, cfg.N), False)
        rech = newvar("recharge", (H,), 0,
                      cfg.S * cfg.P_c_stock * Delta / 60.0 / E_r if allow_swap else 0.0,
                      False)
        # idle cost 0.01 (protocol W2=1 created an arbitrage where trickle
        # charging substitutes for idle; reduced -- documented correction);
        # travel cost 0.5; bay-occupancy price 0.5 per charging slot
        for i in range(N):
            for t in range(H):
                cost[x[i, t, M_IDX["idle"]]] = 0.01
                cost[x[i, t, M_IDX["travel"]]] = 0.5
                # bay-occupancy price: charging slots consume scarce bay time;
                # without it the C-rate penalty spreads charge into trickle
                # sessions that saturate the bays (observed in pilot)
                cost[x[i, t, M_IDX["charge"]]] = 0.5
                cost[e[i, t]] = 0.01                       # W4 regularizer
        if self.objective == "max_throughput":
            # ERX revision (referee 1, comment 4): B7 maximises throughput
            # directly. The shortfall penalties are switched off (no target is
            # imposed); the small occupancy prices are kept so that the plan
            # stays non-degenerate (no trickle charging, no aimless travel).
            for i in range(N):
                for t in range(H):
                    cost[int(theta[i, t])] = -cfg.payload
            cost[int(slack)] = 0.0
            cost[int(slack_c)] = 0.0

        rows_c: list[list[int]] = []
        rows_v: list[list[float]] = []
        lbs: list[float] = []
        ubs: list[float] = []

        def row(cols: list[int] | np.ndarray, vals: list[float] | np.ndarray,
                lb: float, ub: float) -> None:
            rows_c.append([int(c) for c in cols])
            rows_v.append([float(v) for v in vals])
            lbs.append(lb)
            ubs.append(ub)

        INF = float("inf")
        # --- mode exclusivity + unavailability -------------------------------
        down_slots = np.ceil(np.maximum(state.repair_remaining, 0.0) / Delta).astype(int)
        for i in range(N):
            for t in range(H):
                row(list(x[i, t, :]), [1] * 5, 1, 1)
                if not state.available[i] and t < min(H, down_slots[i]):
                    # truck under repair: forced idle
                    row([x[i, t, M_IDX["idle"]]], [1], 1, 1)
                if not allow_charge:
                    row([x[i, t, M_IDX["charge"]]], [1], 0, 0)
                if not allow_swap:
                    row([x[i, t, M_IDX["swap"]]], [1], 0, 0)
        # --- bay / stall count capacity (Sec.2.5.3-4) -------------------------
        for t in range(H):
            if allow_charge:
                row([x[i, t, M_IDX["charge"]] for i in range(N)], [1] * N, -INF, cfg.C)
            if allow_swap:
                row([x[i, t, M_IDX["swap"]] for i in range(N)], [1] * N, -INF, cfg.S)
        # --- SOC dynamics, charging limits, theta ----------------------------
        for i in range(N):
            ci = float(cap[i])
            for t in range(H):
                # NOTE: E_out = e_cycle*theta (theta = cycles/slot). The
                # protocol's theta/cyc_per_slot form is dimensionally
                # inconsistent (would burn a full cycle's energy per 5-min
                # slot); corrected here and documented in the analysis report.
                cols = [soc[i, t], e[i, t], theta[i, t], x[i, t, M_IDX["travel"]]]
                vals = [1.0, -1.0 / ci, cfg.dist.e_cycle_mu / ci,
                        cfg.e_travel / ci]
                if t == 0:
                    row(cols, vals, float(soc_init[i]), float(soc_init[i]))
                    row([e[i, t]], [1], -INF, ci * (cfg.deg.soc_hi - float(soc_init[i])))
                else:
                    cols2 = cols + [soc[i, t - 1]]
                    vals2 = vals + [-1.0]
                    row(cols2, vals2, 0, 0)
                    row([e[i, t], soc[i, t - 1]], [1, ci], -INF, ci * cfg.deg.soc_hi)
                row([e[i, t], x[i, t, M_IDX["charge"]]], [1, -Pmax], -INF, 0)
                # theta fixed at nominal cycle rate while hauling (tightened
                # from the protocol's fractional <= so the planned production
                # matches DES execution semantics; documented correction)
                row([theta[i, t], x[i, t, M_IDX["haul"]]], [1, -cyc_per_slot], 0, 0)
                # swap sets SOC to soc_hi (big-M linear)
                if allow_swap:
                    row([nswap[i, t], x[i, t, M_IDX["swap"]]], [1, -1], -INF, 0)
                    row([soc[i, t], nswap[i, t]], [1, -1], cfg.deg.soc_hi - 1, INF)
        # --- terminal SoC condition (ERX revision, referee 1 comment 3) -------
        if self.terminal_soc is not None:
            for i in range(N):
                lb = (float(soc_init[i]) if self.terminal_soc == "initial"
                      else float(self.terminal_soc))
                row([soc[i, H - 1]], [1], lb, INF)
        # --- degradation PWL epigraph (convex secants, binary-free) ----------
        bd, fd, sd = pwl_power(0.0, DOD_BP, cfg.deg.p)
        bc, fc, sc = pwl_power(0.0, CR_BP, cfg.deg.q)
        dod_lines = secant_epigraph(bd, fd, sd)
        cr_lines = secant_epigraph(bc, fc, sc)
        if w_deg > 0:
            for i in range(N):
                ci = float(cap[i])
                kth = cfg.dist.e_cycle_mu / ci                     # dod per theta
                ktr = cfg.e_travel / ci                            # dod per travel slot
                kcr = 1.0 / (ci * Delta / 60.0)                    # C-rate per kWh
                for t in range(H):
                    for sl, ic in dod_lines:
                        # degd >= alpha*(sl*dod + ic); degd var carries alpha factor
                        row([degd[i, t], theta[i, t], x[i, t, M_IDX["travel"]]],
                            [1, -sl * kth, -sl * ktr], ic, INF)
                    for sl, ic in cr_lines:
                        row([degc[i, t], e[i, t]], [1, -sl * kcr], ic, INF)
                    # Episode-depth penalty (interpretation of Sec.2.4 "DoD from
                    # soc differences"): expected next discharge-episode depth =
                    # charge-end SOC - soc_lo; gated by charge mode (big-M=2).
                    # A swap sets SOC to soc_hi, so its episode depth is the
                    # full window and bears the same penalty (no loophole).
                    for sl, ic in dod_lines:
                        # degd >= sl*(soc-soc_lo)+ic - M*(1-x_charge), M=2
                        row([degd[i, t], soc[i, t], x[i, t, M_IDX["charge"]]],
                            [1, -sl, -2.0], ic - sl * cfg.deg.soc_lo - 2.0, INF)
                        coef = sl * (cfg.deg.soc_hi - cfg.deg.soc_lo) + ic
                        if coef > 0:
                            row([degd[i, t], nswap[i, t]], [1, -coef], 0, INF)
        else:
            for i in range(N):
                for t in range(H):
                    row([degd[i, t]], [1], 0, 0)
                    row([degc[i, t]], [1], 0, 0)
        # --- single-lane reservations (Sec.2.5.5) -----------------------------
        if self.reservation:
            for t in range(H):
                for l in range(5):
                    row([r[i, t, l] for i in range(N)], [1] * N, -INF, 1)
                    for i in range(N):
                        row([r[i, t, l], x[i, t, M_IDX["haul"]], x[i, t, M_IDX["travel"]]],
                            [1, -1, -1], -INF, 0)
                # aggregate right-of-way flow conservation: cycles completed in
                # slot t require a loaded-entry reservation on key section S1
                row([theta[i, t] for i in range(N)] + [r[i, t, 0] for i in range(N)],
                    [1] * N + [-1] * N, -INF, 0)
        # --- swap battery inventory (Sec.2.5.6) -------------------------------
        if allow_swap:
            for t in range(H):
                cols = [Bst[t], rech[t]] + [nswap[i, t] for i in range(N)]
                vals = [1, -1] + [1] * N
                if t == 0:
                    row(cols, vals, float(state.stock), float(state.stock))
                    row([nswap[i, t] for i in range(N)], [1] * N, -INF, float(state.stock))
                else:
                    row(cols + [Bst[t - 1]], vals + [-1], 0, 0)
                    row([nswap[i, t] for i in range(N)] + [Bst[t - 1]],
                        [1] * N + [-1], -INF, 0)
        # --- throughput & chance constraints ----------------------------------
        Xcols: list[int] = []
        Xvals: list[float] = []
        for i in range(N):
            for t in range(H):
                Xcols.append(int(theta[i, t]))
                Xvals.append(cfg.payload)
        row(Xcols + [int(slack)], Xvals + [1], D, INF)          # X >= D - slack
        if self.track == "cantelli":
            self._add_cantelli(state, cap, idx, row, N, H, D)
        elif self.track == "saa":
            self._add_saa(state, idx, row, N, H, D, Xcols, Xvals)

        A = csr_matrix(
            (np.concatenate([np.array(v) for v in rows_v]),
             (np.concatenate([np.full(len(v), k, dtype=np.int64)
                              for k, v in enumerate(rows_v)]),
              np.concatenate([np.array(c, dtype=np.int64) for c in rows_c]))),
            shape=(len(lbs), len(vlb)),
        )
        nbin = int(sum(integ))
        return MILPModel(np.array(cost), A, np.array(lbs), np.array(ubs),
                         np.array(vlb), np.array(vub), np.array(integ),
                         idx, nbin, len(vlb) - nbin)

    def _add_cantelli(self, state: FleetState, cap: np.ndarray, idx: dict,
                      row, N: int, H: int, D: float) -> None:
        """Cantelli DRO track (Sec.2.6a), linear in x.

        Moment model (implementation note): per-truck cycle-count variance is
        the fault-downtime Bernoulli variance plus energy uncertainty
        propagated through the *planned* cycles theta:
            sigma2_i = p_f_i*(1-p_f_i)*hc^2 + (sigma_E/cap_i)^2 * sum_t theta[i,t]^2
        The theta^2 term is linearized at the previous step's plan theta_hat
        (sequential approximation, frozen between steps like the C2 capacity
        update): sum theta^2 ~ sum theta_hat * theta. This keeps sigma2_X
        linear in (x, theta) and makes the Cantelli constraint actually shape
        the replenishment mix (the protocol's a_i(1-a_i) form is quadratic in
        x; freezing (1-a_hat_i) made the constraint a constant floor that
        degenerated the plan -- corrected here, documented in the report).
        """
        cfg = self.cfg
        x, vvar, sigub, slack = idx["x"], idx["v_var"], idx["sigma_ub"], idx["slack_c"]
        theta = idx["theta"]
        horizon_cycles = H * cfg.Delta / cfg.cyc_time
        p_f = cfg.dist.mttr_mean / (cfg.mtbf_min + cfg.dist.mttr_mean)
        if self.queue_guidance == "erlang":
            f_queue = self._f_queue_erlang
        elif self.queue_guidance == "finite":
            f_queue = self._f_queue_finite
        else:
            f_queue = 0.10
        kappa = cfg.kappa
        # Expected realized throughput = planned cycles discounted by fault and
        # queue unavailability (consistent with X = payload*sum(theta); the
        # earlier charge-slot-count form double-penalized replenishment and
        # paralyzed the plan -- corrected, documented in the report).
        avail = (1.0 - p_f - f_queue) * self.moment_mu_scale
        mu_cols: list[int] = []
        mu_vals: list[float] = []
        v_cols: list[int] = []
        v_vals: list[float] = []
        v_const = 0.0
        th_prev = self._prev_theta
        coef_mat = np.zeros((N, H))
        for i in range(N):
            v_const += cfg.payload ** 2 * p_f * (1 - p_f) * horizon_cycles ** 2
            for t in range(H):
                mu_cols.append(int(theta[i, t]))
                mu_vals.append(cfg.payload * avail)
                coef = cfg.payload ** 2 * (cfg.dist.e_cycle_sigma / cap[i]) ** 2
                coef_mat[i, t] = coef * float(th_prev[i, t] if th_prev is not None
                                              else cfg.Delta / cfg.cyc_time)
                v_cols.append(int(theta[i, t]))
                v_vals.append(coef_mat[i, t])
        var_scale = self.moment_sd_scale ** 2
        v_const *= var_scale
        coef_mat *= var_scale
        # revision (review B-6): stash the moment-model coefficients so solve()
        # can evaluate mu_X / sigma2_X at the accepted plan (model-vs-empirical
        # moment comparison and certificate validity-domain analysis).
        self._cantelli_meta = {"avail": avail, "f_queue": f_queue, "p_f": p_f,
                               "v_const": v_const, "coef": coef_mat,
                               "kappa": kappa, "th_prev": th_prev}
        row(v_cols + [int(vvar)], v_vals + [-1], -float("inf"), -v_const)  # v_var >= expr
        # sigma_ub >= tangent_j(v_var) outer approximation (UB >= true sqrt).
        # ERX revision (referee 1, main comment): the fixed family lets the
        # WIDEST tangent dominate (sigma_ub/sigma_X = 3.28 on M02). The
        # 'single_prev' and 'adaptive' modes replace the fixed family by cuts
        # placed at the operating variance, which is the outer-approximation
        # (cutting-plane) scheme for the second-order cone sigma >= sqrt(v).
        for v0 in self._tangent_v0_list():
            s0 = math.sqrt(v0)
            row([int(sigub), int(vvar)], [1, -1 / (2 * s0)], s0 / 2, float("inf"))
        # mu_X - kappa*sigma_ub >= D - slack_c
        row(mu_cols + [int(sigub), int(slack)],
            mu_vals + [-kappa, 1], D, float("inf"))

    def _tangent_v0_list(self) -> list[float]:
        """Breakpoints v0 of the tangent cuts sigma_ub >= sqrt(v0)/2 + v/(2 sqrt(v0))."""
        cfg = self.cfg
        if self.cert_mode == "single_prev":
            v0 = (self._prev_vvar if (self._prev_vvar or 0) > 0
                  else cfg.payload ** 2 * cfg.N)
            return [max(float(v0), 1e-6)]
        if self.cert_mode == "adaptive":
            return [max(float(v), 1e-6) for v in self._cut_v0]
        return [mult * cfg.payload ** 2 * cfg.N for mult in
                tangent_mults(getattr(cfg, "n_tangent", 5),
                              getattr(cfg, "tangent_lo", 0.5),
                              getattr(cfg, "tangent_hi", 8.0))]

    def _sigma_ub_tight(self, v: float) -> float:
        """Smallest sigma_ub admissible by the active cut set at variance v.

        The sigma_ub variable carries no objective coefficient, so the solver
        may leave it above the cut envelope when the chance constraint is
        slack. The operative (binding) value is the pointwise maximum of the
        active tangents, which is what the certificate actually uses.
        """
        if v <= 0:
            return 0.0
        return max(math.sqrt(v0) / 2.0 + v / (2.0 * math.sqrt(v0))
                   for v0 in self._tangent_v0_list())

    def _add_saa(self, state: FleetState, idx: dict, row, N: int, H: int,
                 D: float, Xcols: list[int], Xvals: list[float]) -> None:
        """SAA track (Sec.2.6b): K scenarios + binary violation indicators."""
        cfg = self.cfg
        K = cfg.K
        horizon_min = H * cfg.Delta
        f_queue = self._f_queue_erlang if self.queue_guidance == "erlang" else 0.10
        scenarios = []
        a_scen = np.zeros((K, N))
        for k in range(K):
            counts = self.rng.poisson(horizon_min / cfg.mtbf_min, size=N)
            e_cycle = np.maximum(5.0, self.rng.normal(cfg.dist.e_cycle_mu,
                                                      cfg.dist.e_cycle_sigma, size=N))
            fault_frac = counts * cfg.dist.mttr_mean / horizon_min
            a = np.clip(1.0 - fault_frac - state.prev_repl_frac - f_queue, 0.05, 1.0)
            a[~state.available] = np.minimum(a[~state.available], 0.1)
            a_scen[k] = a
            scenarios.append({"fault_counts": counts.tolist(),
                              "e_cycle": np.round(e_cycle, 3).tolist(),
                              "a_i": np.round(a, 4).tolist()})
        self.last_scenarios = scenarios
        z = idx["z"]
        # Xcols is ordered (i outer, t inner): entry j belongs to truck j // H.
        # X_k >= D - M*z_k with M = D  ->  X_k + D*z_k >= D
        for k in range(K):
            vals = [cfg.payload * float(a_scen[k, j // H]) for j in range(N * H)]
            row(Xcols + [int(z[k])], vals + [D], D, float("inf"))
        row(list(z), [1] * K, -float("inf"), math.floor(cfg.epsilon * K))

    # ------------------------------------------------------------------ solve
    def _run_milp(self, model: MILPModel) -> tuple[np.ndarray | None, str, float, int, float]:
        """One HiGHS call. Returns (solution, status, gap, nodes, seconds)."""
        cfg = self.cfg
        t0 = time.perf_counter()
        opts = {"time_limit": cfg.time_limit, "mip_rel_gap": cfg.mip_rel_gap,
                "presolve": True, "threads": 1, "disp": False,
                "random_seed": int(self.rng.integers(0, 2**31 - 1))}
        status = "ok"
        gap = float("nan")
        nodes = -1
        sol: np.ndarray | None = None
        import warnings
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                res = milp(c=model.c,
                           constraints=LinearConstraint(model.A, model.lb, model.ub),
                           integrality=model.integrality,
                           bounds=Bounds(model.vlb, model.vub), options=opts)
            if res.x is None:
                status = f"infeasible_fallback({res.status})"
            else:
                sol = res.x
                status = "optimal" if res.status == 0 else f"incumbent({res.status})"
                if res.status == 1:
                    self.n_timeouts += 1
                gap = float(getattr(res, "mip_gap", float("nan")))
                nodes = int(getattr(res, "mip_node_count", -1))
        except Exception as exc:                     # solver robustness net
            log.warning("MILP exception: %s", exc)
            status = f"exception_fallback({type(exc).__name__})"
            sol = None
        return sol, status, gap, nodes, time.perf_counter() - t0

    def solve(self, state: FleetState, t: float) -> ScheduleTable:
        cfg = self.cfg
        base_slot = int(round(t / cfg.Delta))
        model = self.build_model(state)
        sol, status, gap, nodes, solve_sec = self._run_milp(model)
        cert_rounds_used = 1
        if self.track == "cantelli" and self.cert_mode == "adaptive":
            # cutting-plane outer approximation of sigma >= sqrt(v_var): add a
            # tangent at the incumbent variance and re-solve until the gap
            # between sigma_ub and sqrt(v_var) closes (or the round cap hits)
            for _ in range(max(0, self.cert_rounds - 1)):
                if sol is None:
                    break
                v = float(sol[model.index["v_var"]])
                if v <= 0:
                    break
                s_ub = self._sigma_ub_tight(v)
                if abs(s_ub - math.sqrt(v)) <= 1e-3 * math.sqrt(v):
                    break
                if any(abs(v - c) <= 1e-6 * max(v, 1e-9) for c in self._cut_v0):
                    break
                # Every tangent of the concave sqrt is a valid upper bound on
                # sqrt(v) for ALL v >= 0, so the pointwise maximum over ANY
                # subset of tangents remains a valid (conservative) bound.
                # Pruning far-away breakpoints is therefore safe and is what
                # lets the scheme converge to the second-order cone: with a
                # breakpoint far above the operating variance the loose tangent
                # would keep dominating (the defect the referee identified).
                self._cut_v0 = [c for c in self._cut_v0 if 0.2 <= c / v <= 5.0]
                self._cut_v0.append(v)
                self._cut_v0 = self._cut_v0[-8:]
                model = self.build_model(state)
                sol2, status2, gap2, nodes2, sec2 = self._run_milp(model)
                solve_sec += sec2
                cert_rounds_used += 1
                if sol2 is None:
                    break
                sol, status, gap, nodes = sol2, status2, gap2, nodes2
        table = self._extract(sol, model, state, base_slot)
        planned_X = self._planned_X(sol, model)
        # ---- revision additive solve metadata (no effect on the plan/RNG) ----
        ext: dict[str, Any] = {
            "planned_X": planned_X, "D_horizon": self._last_D,
            "target_uplift": self.target_uplift,
            "cap_mean": float(np.mean(self._last_cap)) if self._last_cap is not None else float("nan"),
            "slack_prod": float(sol[model.index["slack"]]) if sol is not None else float("nan"),
            "mu_X_model": float("nan"), "v_var_model": float("nan"),
            "sigma_ub_model": float("nan"), "f_queue_model": float("nan"),
            "avail_model": float("nan"), "slack_c": float("nan"),
            # ERX revision additive fields
            "sigma_x_model": float("nan"), "v_var_sol": float("nan"),
            "sigma_ub_sol": float("nan"), "sigma_ub_ratio": float("nan"),
            "cert_margin": float("nan"), "cert_issued": False,
            "slack_c_tight": float("nan"),
            "cert_mode": self.cert_mode, "cert_rounds_used": cert_rounds_used,
            "moment_mu_scale": self.moment_mu_scale,
            "moment_sd_scale": self.moment_sd_scale,
            "terminal_soc": (self.terminal_soc if self.terminal_soc is None
                             else ("initial" if self.terminal_soc == "initial"
                                   else float(self.terminal_soc))),
            "objective": self.objective,
        }
        if sol is not None:
            th = sol[model.index["theta"]].reshape(cfg.N, cfg.H)
            ext["v_var_sol"] = float(sol[model.index["v_var"]])
            if self.track == "cantelli" and self._cantelli_meta is not None:
                cm = self._cantelli_meta
                ext["mu_X_model"] = float(cfg.payload * cm["avail"] * th.sum())
                ext["v_var_model"] = float(cm["v_const"] + np.sum(cm["coef"] * th))
                sig_tight = self._sigma_ub_tight(ext["v_var_sol"])
                ext["sigma_ub_sol"] = float(sol[model.index["sigma_ub"]])
                ext["sigma_ub_model"] = sig_tight      # operative (binding) value
                ext["sigma_x_model"] = math.sqrt(max(ext["v_var_model"], 0.0))
                ext["sigma_ub_ratio"] = (sig_tight / ext["sigma_x_model"]
                                         if ext["sigma_x_model"] > 0 else float("nan"))
                ext["cert_margin"] = (ext["mu_X_model"] - cm["kappa"] * sig_tight
                                      - self._last_D)
                ext["cert_issued"] = bool(ext["cert_margin"] >= -1e-6)
                ext["f_queue_model"] = float(cm["f_queue"])
                ext["avail_model"] = float(cm["avail"])
                ext["slack_c"] = float(sol[model.index["slack_c"]])
                ext["slack_c_tight"] = max(0.0, -ext["cert_margin"])
                self._prev_vvar = ext["v_var_sol"]
            elif self.track is None or self.track == "deterministic":
                # deterministic track: no availability discount in the model
                ext["mu_X_model"] = planned_X
                ext["avail_model"] = 1.0
                ext["f_queue_model"] = 0.0
        table.meta.update({"solve_sec": solve_sec, "status": status, "mip_gap": gap,
                           "mip_nodes": nodes, "n_binary": model.n_binary,
                           "n_cont": model.n_cont, "t_min": t,
                           "planned_X": planned_X, **ext})
        self.solve_records.append({"step": len(self.solve_records), "t_min": t,
                                   "solve_sec": solve_sec, "status": status,
                                   "mip_gap": gap, "mip_nodes": nodes,
                                   "n_binary": model.n_binary, "n_cont": model.n_cont,
                                   **ext})
        self._prev_table = table
        repl = np.zeros(cfg.N)
        if sol is not None:
            xv = sol[model.index["x"]].reshape(cfg.N, cfg.H, 5)
            repl = (xv[:, :, M_IDX["charge"]] + xv[:, :, M_IDX["swap"]]).mean(axis=1)
        self._prev_repl = repl
        if sol is not None:
            self._prev_theta = sol[model.index["theta"]].reshape(cfg.N, cfg.H).copy()
        log.debug("MILP step @%.0f: %s %.3fs gap=%s", t, status, solve_sec, gap)
        return table

    def _planned_X(self, sol: np.ndarray | None, model: MILPModel) -> float:
        if sol is None:
            return 0.0
        th = sol[model.index["theta"]].reshape(self.cfg.N, self.cfg.H)
        return float(self.cfg.payload * th.sum())

    def _extract(self, sol: np.ndarray | None, model: MILPModel,
                 state: FleetState, base_slot: int) -> ScheduleTable:
        cfg = self.cfg
        table = ScheduleTable(base_slot, cfg.H, cfg.N)
        if sol is None:
            # heuristic fallback: haul, replenish when low (DES enforces safety)
            for i in range(cfg.N):
                mode = "charge" if state.soc[i] < 0.45 and "charge" in self.allowed_modes else "haul"
                for t in range(cfg.H):
                    table.put(i, t, PlanEntry(mode, cfg.deg.soc_hi, cfg.P_c))
            return table
        xv = sol[model.index["x"]].reshape(cfg.N, cfg.H, 5)
        sv = sol[model.index["soc"]].reshape(cfg.N, cfg.H)
        ev = sol[model.index["e"]].reshape(cfg.N, cfg.H)
        modes = xv.argmax(axis=2)
        for i in range(cfg.N):
            t = 0
            while t < cfg.H:
                m = MODES[modes[i, t]]
                if m in ("charge", "swap"):
                    j = t
                    while j < cfg.H and modes[i, j] == modes[i, t]:
                        j += 1
                    tgt = float(sv[i, j - 1]) if m == "charge" else cfg.deg.soc_hi
                    kw = float(ev[i, t:j].max()) * 60.0 / cfg.Delta if m == "charge" else 0.0
                    kw = min(max(kw, 30.0), cfg.P_c) if m == "charge" else 0.0
                    tgt = max(tgt, float(np.clip(state.soc[i], cfg.deg.soc_lo, cfg.deg.soc_hi)) + 0.02)
                    tgt = min(tgt, cfg.deg.soc_hi)
                    for tt in range(t, j):
                        table.put(i, tt, PlanEntry(m, tgt, kw))
                    t = j
                else:
                    table.put(i, t, PlanEntry(m))
                    t += 1
        return table