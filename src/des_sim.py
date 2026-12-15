"""des_sim.py -- simpy discrete-event simulation of underground BEV haulage.

Implements protocol Sec.1: UG-1 single-lane bidirectional topology with passing
bays (link PriorityResource cap=1, loaded right-of-way), load-haul-dump-return
state machine, M/M/C charging bays, swap station with battery inventory and
station chargers, exponential faults + lognormal repair (simpy interrupts),
and degradation-driven capacity (step-wise SoH update feeds the scheduler).

All randomness flows through one numpy Generator per replication (CRN by seed).
The scheduler runs as a simpy process re-solving every R slots; event triggers
(fault/repair/SOC/queue-spill/throughput-deviation) interrupt it with cooldown.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import simpy

try:
    from .config import ExpConfig, Topology
    from .degradation import BattState, CycleObs, soh_update, cycles_eol, q_loss, ah_eol
    from .milp_scheduler import FleetState, ScheduleTable
except ImportError:
    from config import ExpConfig, Topology
    from degradation import BattState, CycleObs, soh_update, cycles_eol, q_loss, ah_eol
    from milp_scheduler import FleetState, ScheduleTable

log = logging.getLogger(__name__)

PROD_STATES = {"TO_LOAD", "QUEUE_LOAD", "LOADING", "HAUL", "QUEUE_DUMP",
               "DUMPING", "RETURN"}


def lognormal_params(mean: float, cv: float) -> tuple[float, float]:
    sigma = math.sqrt(math.log(1.0 + cv * cv))
    mu = math.log(mean) - sigma * sigma / 2.0
    return mu, sigma


@dataclass
class Truck:
    tid: int
    node: int
    soc: float
    batt: BattState
    state: str = "TO_LOAD"
    loaded: bool = False
    fault_count: int = 0
    downtime: float = 0.0
    repair_remaining: float = 0.0
    link_wait: float = 0.0
    charge_kwh: float = 0.0
    charge_events: int = 0
    swap_events: int = 0
    pending_cr_chg: float = 0.0
    idle_slots: int = 0
    e_cycle_cur: float = 0.0
    soc_cycle_start: float = 0.0
    t_cycle_start: float = 0.0
    # discharge-episode accumulators (DoD measured between replenishments,
    # matching the protocol's nominal DoD=0.6 calibration)
    soc_ep_start: float = 0.0
    ep_ah: float = 0.0
    ep_energy: float = 0.0
    ep_t_start: float = 0.0
    ep_cycles: int = 0
    ep_T_sum: float = 0.0
    last_cr_chg: float = 0.5
    repl_target: float = 0.0
    repl_kW: float = 0.0
    proc: Any = None
    # revision (additive bookkeeping, no RNG draws): per-truck state-time
    # accounting for the haul-cycle consistency check and the certificate
    # availability decomposition (review B-2 / D-1).
    prod_ticks: int = 0
    state_ticks: dict = field(default_factory=dict)


@dataclass
class DESResult:
    neff_timeline: pd.DataFrame
    throughput: float                 # tons/shift (steady-state scaled)
    ss_tons: float                    # raw steady-window tons
    queue_times: pd.DataFrame
    battery_obs: pd.DataFrame         # per-truck life summary
    starvation: dict[str, float]
    events: pd.DataFrame
    extra: dict[str, Any] = field(default_factory=dict)


class UndergroundDES:
    """UG-1 discrete-event simulation with pluggable scheduler."""

    def __init__(self, cfg: ExpConfig, topo: Topology, scheduler: Any,
                 rng: np.random.Generator):
        self.cfg = cfg
        self.topo = topo
        self.scheduler = scheduler
        self.rng = rng
        self.env = simpy.Environment()
        self.link_res: dict[str, simpy.PriorityResource] = {
            lk["id"]: simpy.PriorityResource(self.env, capacity=1)
            for lk in topo.links}
        self.node_res: dict[int, simpy.Resource] = {
            n["id"]: simpy.Resource(self.env, capacity=n["cap"])
            for n in topo.nodes if n["type"] == "passing"}
        self.loader = simpy.Resource(self.env, capacity=1)
        self.dumper = simpy.Resource(self.env, capacity=1)
        self.bays = simpy.Resource(self.env, capacity=max(1, cfg.C))
        self.stalls = simpy.Resource(self.env, capacity=max(1, cfg.S))
        self.full_batt = simpy.Container(self.env, capacity=max(1, cfg.B_stock),
                                         init=cfg.B_stock)
        self.depleted = simpy.Container(self.env, capacity=max(1, cfg.B_stock + cfg.N),
                                        init=0)
        self.table: ScheduleTable | None = None
        self.last_solve_t = -1e9
        self.n_solves = 0
        self.sched_proc: Any = None
        self.dumps: list[dict] = []
        self.fault_events: list[dict] = []
        self.queue_records: list[dict] = []
        self.samples: list[dict] = []
        self.trucks: list[Truck] = []
        self._resolve_causes: dict[str, int] = {}
        self._starve_load = 0
        self._starve_dump = 0
        self._n_samples = 0
        self._ss_starve_load = 0
        self._ss_starve_dump = 0
        self._ss_samples = 0
        self._link_between: dict[tuple[int, int], dict] = {}
        for lk in topo.links:
            self._link_between[(lk["u"], lk["v"])] = lk
            self._link_between[(lk["v"], lk["u"])] = lk
        self._init_trucks()

    # ------------------------------------------------------------- utilities
    def _init_trucks(self) -> None:
        cfg = self.cfg
        start_nodes = [0, 6, 3, 1, 4, 2, 5, 0, 3, 6, 1, 4, 2, 5, 0, 3, 6, 1, 2, 4]
        for i in range(cfg.N):
            soc = float(self.rng.uniform(cfg.dist.soc_init_lo, cfg.dist.soc_init_hi))
            tr = Truck(tid=i, node=start_nodes[i % len(start_nodes)], soc=soc,
                       batt=BattState())
            tr.state = "TO_LOAD"
            tr.soc_ep_start = soc
            tr.last_cr_chg = cfg.P_c / cfg.deg.E_r   # prior-shift charge history
            self.trucks.append(tr)

    def _link(self, u: int, v: int) -> dict:
        return self._link_between[(u, v)]

    def _travel_time(self, lk: dict, loaded: bool) -> float:
        base = lk["t_loaded"] if loaded else lk["t_empty"]
        return base * float(self.rng.triangular(
            self.cfg.dist.travel_tri_low, self.cfg.dist.travel_tri_mode,
            self.cfg.dist.travel_tri_high))

    def trigger_resolve(self, cause: str) -> None:
        cfg = self.cfg
        self._resolve_causes[cause] = self._resolve_causes.get(cause, 0) + 1
        if self.sched_proc is None or not self.sched_proc.is_alive:
            return
        if self.env.now - self.last_solve_t < cfg.resolve_cooldown:
            return
        if self.n_solves >= cfg.max_solves:
            return
        try:
            self.sched_proc.interrupt("resolve")
        except RuntimeError:
            pass

    def fleet_state(self) -> FleetState:
        repl = np.zeros(self.cfg.N)
        if self.table is not None:
            slot = int(self.env.now // self.cfg.Delta)
            for i in range(self.cfg.N):
                cnt = sum(1 for t in range(slot, slot + self.cfg.H)
                          if self.table.mode_at(i, t) in ("charge", "swap"))
                repl[i] = cnt / self.cfg.H
        return FleetState(
            t_min=self.env.now,
            soc=np.array([t.soc for t in self.trucks]),
            soh=np.array([t.batt.soh for t in self.trucks]),
            available=np.array([t.state != "FAULT" for t in self.trucks]),
            repair_remaining=np.array([t.repair_remaining for t in self.trucks]),
            stock=int(self.full_batt.level),
            prev_repl_frac=repl,
        )

    # ------------------------------------------------------------- processes
    def goto(self, truck: Truck, dst: int, loaded: bool, state: str):
        """Travel along the shortest node path; links are cap-1 priority
        resources (loaded right-of-way). Trucks never hold a link while waiting
        for the next one (deadlock-free); passing bays cap=2 host waiting trucks.
        """
        route = self.topo.path(truck.node, dst)
        truck.state = state
        for u, v in zip(route[:-1], route[1:]):
            lk = self._link(u, v)
            res = self.link_res[lk["id"]]
            prio = 0 if loaded else 1
            t_req = self.env.now
            node_ctx = self.node_res[u].request() if u in self.node_res else None
            if node_ctx is not None:
                with node_ctx:
                    yield node_ctx
                    with res.request(priority=prio) as req:
                        yield req
                        truck.link_wait += self.env.now - t_req
                        truck.state = state
                        yield self.env.timeout(self._travel_time(lk, loaded))
            else:
                with res.request(priority=prio) as req:
                    yield req
                    truck.link_wait += self.env.now - t_req
                    truck.state = state
                    yield self.env.timeout(self._travel_time(lk, loaded))
            truck.node = v

    def decide(self, truck: Truck) -> str:
        """Decision point: consult ScheduleTable, with SOC safety fallback.

        Looks ahead over the remaining planned horizon for the first
        replenishment episode and executes it when SOC approaches its target
        (plan-DES alignment); otherwise falls back to threshold charging.
        """
        cfg = self.cfg
        slot = int(self.env.now // cfg.Delta)
        plan_mode = "haul"
        plan_entry = None
        if self.table is not None:
            # near-term lookahead (<=6 slots = 30 min): executing far-future
            # plan entries immediately would synchronize the whole fleet onto
            # the bays (observed in pilot); keep plan timing meaningful
            for dt in range(6):
                e = self.table.get(truck.tid, slot + dt)
                if e is not None and e.mode in ("charge", "swap", "idle"):
                    plan_mode = e.mode
                    plan_entry = e
                    break
        allow_charge = getattr(self.scheduler, "allowed_modes", {"charge"})
        fallback = "charge" if "charge" in allow_charge else "swap"
        if type(self.scheduler).__name__ == "RuleScheduler":
            if self.cfg.S > 0 and len(self.bays.queue) > cfg.q_spill:
                fallback = "swap"
        if truck.soc < cfg.dist.soc_emergency:
            self.trigger_resolve("soc")
            return fallback
        if truck.soc < cfg.dist.soc_trigger:
            if plan_mode not in ("charge", "swap"):
                self.trigger_resolve("soc")
            return plan_mode if plan_mode in ("charge", "swap") else fallback
        if plan_mode in ("charge", "swap") and plan_entry is not None:
            tgt = min(plan_entry.target_soc, cfg.deg.soc_hi)
            is_rule = type(self.scheduler).__name__ == "RuleScheduler"
            if is_rule:
                if truck.soc >= tgt - 0.03:
                    return "haul"
            else:
                # plan-guided opportunity replenishment: execute the planned
                # episode once ~0.15 SOC has been discharged (aligns DES
                # execution with the planner's shallow-cycling intent instead
                # of running every battery down to the reactive trigger)
                discharged = truck.soc_ep_start - truck.soc
                if truck.soc >= tgt + 0.05 and discharged < 0.15:
                    return "haul"
            # execution-level congestion guards (plan is guidance; protocol
            # Sec.1.8 queue-spill rule extended to the swap station)
            if plan_mode == "charge" and len(self.bays.queue) >= cfg.q_spill:
                if cfg.S > 0 and "swap" in getattr(self.scheduler, "allowed_modes", {"swap"}):
                    return "swap"
                return "haul"
            if plan_mode == "swap" and (len(self.stalls.queue) >= 2 or
                    (self.full_batt.level == 0 and self.depleted.level >= 2)):
                if cfg.C > 0 and "charge" in getattr(self.scheduler, "allowed_modes", {"charge"}):
                    truck.repl_target = min(cfg.deg.soc_hi, truck.soc + 0.3)
                    truck.repl_kW = cfg.P_c
                    return "charge"
                return "haul"
            truck.repl_target = tgt if is_rule else max(tgt, min(cfg.deg.soc_hi, truck.soc + 0.15))
            truck.repl_kW = plan_entry.charge_kW
            return plan_mode
        return plan_mode

    def replenish(self, truck: Truck, mode: str):
        cfg = self.cfg
        cap = truck.batt.cap(cfg.deg.E_r)
        self.close_episode(truck)
        if mode == "charge" and cfg.C > 0:
            yield from self.goto(truck, 7, False, "CHG_TRAVEL")
            truck.state = "CHG_QUEUE"
            t_enter = self.env.now
            entry = self.table.get(truck.tid, int(self.env.now // cfg.Delta)) if self.table else None
            target = truck.repl_target if truck.repl_target > 0 else \
                (entry.target_soc if entry else cfg.deg.soc_hi)
            target = min(target, cfg.deg.soc_hi)
            power = truck.repl_kW if truck.repl_kW > 0 else \
                (entry.charge_kW if entry and entry.charge_kW > 0 else cfg.P_c)
            power = min(power, cfg.P_c)
            truck.repl_target = 0.0
            truck.repl_kW = 0.0
            with self.bays.request() as req:
                yield req
                t_start = self.env.now
                self.queue_records.append({"truck_i": truck.tid, "mode": "chg",
                                           "t_enter": t_enter, "t_start": t_start,
                                           "wq_min": t_start - t_enter})
                if t_start - t_enter > 0 and len(self.bays.queue) > cfg.q_spill:
                    self.trigger_resolve("queue")
                truck.state = "CHARGING"
                target = max(target, truck.soc + 0.02)
                target = min(target, cfg.deg.soc_hi)
                # minimum sensible charge amount (avoid sub-cycle micro-charges
                # when plan/execution timing misaligns; 0.15 SOC ~ 1.6 cycles)
                if target - truck.soc < 0.15:
                    target = min(cfg.deg.soc_hi, truck.soc + 0.15)
                needed = (target - truck.soc) * cap
                t_chg = needed / power * 60.0 * float(self.rng.triangular(
                    cfg.dist.chg_tri_low, cfg.dist.chg_tri_mode, cfg.dist.chg_tri_high))
                truck.pending_cr_chg = max(truck.pending_cr_chg, power / cap)
                yield self.env.timeout(max(0.1, t_chg))
                truck.soc = target
                truck.charge_kwh += needed
                truck.charge_events += 1
                truck.soc_ep_start = target
                truck.last_cr_chg = power / cap
                truck.ep_t_start = self.env.now
        elif mode == "swap" and cfg.S > 0:
            yield from self.goto(truck, 8, False, "SWP_TRAVEL")
            truck.state = "SWP_QUEUE"
            t_enter = self.env.now
            can_charge = cfg.C > 0 and "charge" in getattr(
                self.scheduler, "allowed_modes", {"charge"})
            # wait for a full battery BEFORE occupying the stall; after 30 min
            # of inventory starvation, fall back to charging if allowed
            waited = 0.0
            while self.full_batt.level < 1:
                yield self.env.timeout(1.0)
                waited += 1.0
                if waited >= 30.0 and can_charge:
                    truck.repl_target = min(cfg.deg.soc_hi, truck.soc + 0.3)
                    truck.repl_kW = cfg.P_c
                    yield from self.replenish(truck, "charge")
                    return
            swapped = False
            with self.stalls.request() as req:
                yield req
                if self.full_batt.level >= 1:
                    yield self.full_batt.get(1)
                    swapped = True
                    t_start = self.env.now
                    self.queue_records.append({"truck_i": truck.tid, "mode": "swap",
                                               "t_enter": t_enter, "t_start": t_start,
                                               "wq_min": t_start - t_enter})
                    truck.state = "SWAPPING"
                    t_swap = float(self.rng.triangular(max(1.0, cfg.tau_s - 1.0),
                                                       cfg.tau_s, cfg.tau_s + 2.0))
                    yield self.env.timeout(t_swap)
                    truck.soc = cfg.deg.soc_hi
                    truck.pending_cr_chg = max(truck.pending_cr_chg, cfg.P_c_stock / cap)
                    truck.swap_events += 1
                    truck.soc_ep_start = cfg.deg.soc_hi
                    truck.last_cr_chg = cfg.P_c_stock / cap
                    truck.ep_t_start = self.env.now
                    yield self.depleted.put(1)
            if not swapped:
                # battery taken while queueing for the stall
                if can_charge:
                    truck.repl_target = min(cfg.deg.soc_hi, truck.soc + 0.3)
                    truck.repl_kW = cfg.P_c
                    yield from self.replenish(truck, "charge")
                else:
                    yield from self.replenish(truck, "swap")
        else:
            # requested mode unavailable -> fall back to the other one if possible
            other = "swap" if mode == "charge" else "charge"
            if (other == "charge" and cfg.C > 0) or (other == "swap" and cfg.S > 0):
                yield from self.replenish(truck, other)

    def station_charger(self):
        """One station charger: recharge depleted batteries to soc_hi."""
        cfg = self.cfg
        while True:
            while self.depleted.level < 1:
                yield self.env.timeout(1.0)
            yield self.depleted.get(1)
            t = (cfg.deg.soc_hi - cfg.deg.soc_lo) * cfg.deg.E_r / cfg.P_c_stock * 60.0
            t *= float(self.rng.triangular(cfg.dist.chg_tri_low, cfg.dist.chg_tri_mode,
                                           cfg.dist.chg_tri_high))
            yield self.env.timeout(t)
            yield self.full_batt.put(1)

    def load_truck(self, truck: Truck):
        cfg = self.cfg
        truck.state = "QUEUE_LOAD"
        with self.loader.request() as req:
            yield req
            truck.state = "LOADING"
            mu, sig = lognormal_params(cfg.dist.t_load_mean, cfg.dist.t_load_cv)
            yield self.env.timeout(float(self.rng.lognormal(mu, sig)))
        truck.e_cycle_cur = max(5.0, float(self.rng.normal(cfg.dist.e_cycle_mu,
                                                         cfg.dist.e_cycle_sigma)))
        truck.soc_cycle_start = truck.soc
        truck.t_cycle_start = self.env.now
        truck.loaded = True

    def dump_truck(self, truck: Truck):
        cfg = self.cfg
        truck.state = "QUEUE_DUMP"
        with self.dumper.request() as req:
            yield req
            truck.state = "DUMPING"
            mu, sig = lognormal_params(cfg.dist.t_dump_mean, cfg.dist.t_dump_cv)
            yield self.env.timeout(float(self.rng.lognormal(mu, sig)))
        truck.loaded = False
        cap = truck.batt.cap(cfg.deg.E_r)
        truck.soc -= truck.e_cycle_cur / cap        # full cycle energy at dump
        self.dumps.append({"t_min": self.env.now, "truck_i": truck.tid,
                           "payload": cfg.payload})
        # accumulate discharge-episode exposure (closed at next replenishment)
        truck.ep_ah += truck.e_cycle_cur * 1000.0 / cfg.deg.V_nom
        truck.ep_energy += truck.e_cycle_cur
        truck.ep_cycles += 1
        truck.ep_T_sum += float(self.rng.normal(self.cfg.T_op, cfg.dist.T_sd))

    def close_episode(self, truck: Truck) -> None:
        """Close the current discharge episode and update SoH (C2 step-wise)."""
        cfg = self.cfg
        if truck.ep_ah <= 0 or truck.ep_cycles == 0:
            truck.ep_ah = truck.ep_energy = truck.ep_T_sum = 0.0
            truck.ep_cycles = 0
            truck.ep_t_start = self.env.now
            truck.soc_ep_start = truck.soc
            return
        cap = truck.batt.cap(cfg.deg.E_r)
        dur = max(1.0, self.env.now - truck.ep_t_start)
        obs = CycleObs(
            dod=max(0.0, truck.soc_ep_start - truck.soc),
            c_rate_dis=truck.ep_energy / (dur * cap),
            c_rate_chg=truck.last_cr_chg,
            T=truck.ep_T_sum / truck.ep_cycles,
            ah=truck.ep_ah, cycle_time=dur, n_cycles=truck.ep_cycles)
        soh_update(truck.batt, [obs], cfg.deg)
        truck.ep_ah = truck.ep_energy = truck.ep_T_sum = 0.0
        truck.ep_cycles = 0
        truck.ep_t_start = self.env.now
        truck.soc_ep_start = truck.soc

    def one_cycle(self, truck: Truck):
        cfg = self.cfg
        # defensive resume after fault recovery
        if truck.loaded:
            yield from self.goto(truck, 6, True, "HAUL")
            yield from self.dump_truck(truck)
        if truck.node != 0:
            yield from self.goto(truck, 0, False, "TO_LOAD")
        # decision at LOAD
        while True:
            mode = self.decide(truck)
            if mode == "idle":
                truck.state = "IDLE"
                truck.idle_slots += 1
                yield self.env.timeout(cfg.Delta)
                if truck.idle_slots < 3:
                    continue
                mode = "haul"
            truck.idle_slots = 0
            if mode in ("charge", "swap"):
                yield from self.replenish(truck, mode)
                yield from self.goto(truck, 0, False, "TO_LOAD")
                continue
            break
        yield from self.load_truck(truck)
        yield from self.goto(truck, 6, True, "HAUL")
        yield from self.dump_truck(truck)
        # decision at DUMP
        mode = self.decide(truck)
        if mode in ("charge", "swap"):
            yield from self.replenish(truck, mode)
            yield from self.goto(truck, 0, False, "TO_LOAD")
        else:
            if mode == "idle":
                truck.state = "IDLE"
                yield self.env.timeout(cfg.Delta)
            yield from self.goto(truck, 0, False, "RETURN")

    def truck_loop(self, truck: Truck):
        truck.proc = self.env.active_process
        while True:
            try:
                yield from self.one_cycle(truck)
            except simpy.Interrupt as ir:
                if str(ir.cause) != "fault":
                    raise
                truck.state = "FAULT"
                mu, sig = lognormal_params(self.cfg.dist.mttr_mean, self.cfg.dist.mttr_cv)
                repair = float(self.rng.lognormal(mu, sig))
                truck.repair_remaining = repair
                t0 = self.env.now
                self.fault_events.append({"t_min": t0, "truck_i": truck.tid,
                                          "repair_min": repair})
                yield self.env.timeout(repair)
                truck.repair_remaining = 0.0
                truck.downtime += self.env.now - t0
                truck.fault_count += 1
                self.trigger_resolve("repair")

    def fault_gen(self, truck: Truck):
        while True:
            yield self.env.timeout(float(self.rng.exponential(self.cfg.mtbf_min)))
            while truck.state == "FAULT":
                yield self.env.timeout(5.0)
            if truck.proc is not None and truck.proc.is_alive:
                try:
                    truck.proc.interrupt("fault")
                except RuntimeError:
                    pass

    def scheduler_loop(self):
        self.sched_proc = self.env.active_process
        cfg = self.cfg
        while True:
            try:
                self.last_solve_t = self.env.now
                self.n_solves += 1
                state = self.fleet_state()
                self.table = self.scheduler.solve(state, self.env.now)
                yield self.env.timeout(cfg.R * cfg.Delta)
            except simpy.Interrupt:
                continue

    def sampler(self):
        cfg = self.cfg
        while True:
            neff = sum(1 for t in self.trucks if t.state in PROD_STATES)
            load_starved = len(self.loader.users) == 0 and len(self.loader.queue) == 0
            dump_starved = len(self.dumper.users) == 0 and len(self.dumper.queue) == 0
            self.samples.append({
                "t_min": self.env.now, "neff": neff, "neff_ratio": neff / cfg.N,
                "soc_mean": float(np.mean([t.soc for t in self.trucks])),
                "queue_chg": len(self.bays.queue), "queue_swap": len(self.stalls.queue),
                "load_busy": int(not load_starved), "dump_busy": int(not dump_starved),
                "stock_full": int(self.full_batt.level),
            })
            if self.env.now >= cfg.T_warm:
                self._ss_samples += 1
                self._ss_starve_load += int(load_starved)
                self._ss_starve_dump += int(dump_starved)
                # throughput-deviation trigger (protocol Sec.1.8 rule 5)
                elapsed = self.env.now - cfg.T_warm
                ss_tons = sum(d["payload"] for d in self.dumps if d["t_min"] >= cfg.T_warm)
                expected = cfg.D_shift * elapsed / cfg.T_shift
                if elapsed > 30 and ss_tons < expected * (1 - cfg.dev_tol):
                    self.trigger_resolve("throughput")
            # revision: per-truck state-time accounting (no RNG draws; does not
            # alter any existing metric). Categories partition the shift.
            for tr in self.trucks:
                s = tr.state
                cat = ("fault" if s == "FAULT" else
                       "chg" if s in ("CHG_TRAVEL", "CHG_QUEUE", "CHARGING") else
                       "swp" if s in ("SWP_TRAVEL", "SWP_QUEUE", "SWAPPING") else
                       "idle" if s == "IDLE" else "prod")
                tr.state_ticks[cat] = tr.state_ticks.get(cat, 0) + 1
                tr.prod_ticks += int(cat == "prod")
            yield self.env.timeout(cfg.Delta)

    # ------------------------------------------------------------- run
    def run(self, T: float | None = None) -> DESResult:
        cfg = self.cfg
        T = cfg.T_shift if T is None else T
        for tr in self.trucks:
            self.env.process(self.truck_loop(tr))
            self.env.process(self.fault_gen(tr))
        for _ in range(max(1, cfg.S)):
            self.env.process(self.station_charger())
        self.env.process(self.scheduler_loop())
        self.env.process(self.sampler())
        self.env.run(until=T)
        return self._assemble()

    def _assemble(self) -> DESResult:
        cfg = self.cfg
        for tr in self.trucks:
            self.close_episode(tr)   # censored final episode
        neff_df = pd.DataFrame(self.samples)
        ss_tons = float(sum(d["payload"] for d in self.dumps
                            if cfg.T_warm <= d["t_min"] < cfg.T_shift))
        shift_tons = ss_tons * cfg.T_shift / (cfg.T_shift - cfg.T_warm)
        qdf = pd.DataFrame(self.queue_records,
                           columns=["truck_i", "mode", "t_enter", "t_start", "wq_min"])
        # per-truck battery life summary (protocol Sec.5.1.7, analytic EOL)
        # Revision (review D-4/N-10): expose BOTH life definitions explicitly.
        #   ah_per_cycle  = Ah_total / n_haul_cycles ~ 85 Ah (= 51 kWh / 600 V)
        #   cycles_eol    = ah_eol / ah_per_cycle   [HAUL cycles: load-haul-dump-
        #                   return production cycles, ~6.2 haul cycles per
        #                   DoD=0.6 episode]
        #   cycles_eol_efc= ah_eol / rated_Ah       [equivalent full cycles,
        #                   rated_Ah = E_r*1000/V_nom = 880 Ah = 528 kWh/600 V]
        # The B5/B4 life percentage is invariant to the definition up to the
        # per-truck variation of ah_per_cycle (the divisor cancels when it is
        # constant); verified numerically in the revision analysis.
        rated_Ah = cfg.deg.E_r * 1000.0 / cfg.deg.V_nom
        rows = []
        for tr in self.trucks:
            b = tr.batt
            ah_per_cycle = b.Ah / b.n_cycles if b.n_cycles else 85.0
            ah_eol_val = ah_eol(b.dod_avg, b.cr_avg, b.T_avg, cfg.deg)
            ceol = ah_eol_val / ah_per_cycle if ah_per_cycle > 0 else float("inf")
            dumps_full = sum(1 for d in self.dumps if d["truck_i"] == tr.tid)
            dumps_ss = sum(1 for d in self.dumps if d["truck_i"] == tr.tid
                           and cfg.T_warm <= d["t_min"] < cfg.T_shift)
            haul_shift = dumps_ss * cfg.T_shift / (cfg.T_shift - cfg.T_warm)
            ticks = sum(tr.state_ticks.values())
            prod_frac = tr.prod_ticks / ticks if ticks else 0.0
            # consistency check (review B-2): a haul-mode slot in the MILP
            # covers the FULL 32-min production cycle, so cycles/shift should
            # track (T_shift/cyc_time)=15 x productive-time fraction.
            expected_cycles = (cfg.T_shift / cfg.cyc_time) * prod_frac
            rows.append({
                "truck_i": tr.tid, "Ah_total": b.Ah, "DoD_avg": b.dod_avg,
                "C_rate_avg": b.cr_avg, "T_avg": b.T_avg, "soh_end": b.soh,
                "cycles_eol": ceol,
                "deg_rate": (1.0 - b.soh) / b.Ah * 1000.0 if b.Ah > 0 else 0.0,
                "n_cycles": b.n_cycles, "fault_count": tr.fault_count,
                "downtime_min": tr.downtime, "link_wait_min": tr.link_wait,
                "charge_kwh": tr.charge_kwh, "charge_events": tr.charge_events,
                "swap_events": tr.swap_events,
                # ---- revision additive columns ----
                "ah_per_cycle": ah_per_cycle,
                "cycles_eol_efc": ah_eol_val / rated_Ah,
                "rated_Ah": rated_Ah,
                "haul_cycles_full": dumps_full,
                "haul_cycles_ss": dumps_ss,
                "haul_cycles_shift": haul_shift,
                "prod_frac": prod_frac,
                "cycles_expected_avail": expected_cycles,
                "cycle_count_ratio": haul_shift / expected_cycles if expected_cycles > 0 else float("nan"),
                "frac_prod": tr.state_ticks.get("prod", 0) / ticks if ticks else 0.0,
                "frac_chg": tr.state_ticks.get("chg", 0) / ticks if ticks else 0.0,
                "frac_swp": tr.state_ticks.get("swp", 0) / ticks if ticks else 0.0,
                "frac_fault": tr.state_ticks.get("fault", 0) / ticks if ticks else 0.0,
                "frac_idle": tr.state_ticks.get("idle", 0) / ticks if ticks else 0.0,
                # ERX revision (referee 1, comment 3): end-of-shift SoC, needed
                # to quantify battery depletion over the horizon / shift
                "soc_end": float(tr.soc),
            })
        batt_df = pd.DataFrame(rows)
        sr_load = self._ss_starve_load / max(1, self._ss_samples)
        sr_dump = self._ss_starve_dump / max(1, self._ss_samples)
        ev_rows = ([{"t_min": d["t_min"], "truck_i": d["truck_i"], "type": "dump",
                     "value": d["payload"]} for d in self.dumps]
                   + [{"t_min": f["t_min"], "truck_i": f["truck_i"], "type": "fault",
                       "value": f["repair_min"]} for f in self.fault_events])
        ev_df = pd.DataFrame(ev_rows, columns=["t_min", "truck_i", "type", "value"])
        extra = {
            "n_solves": self.n_solves,
            "resolve_causes": self._resolve_causes,
            "solve_records": getattr(self.scheduler, "solve_records", []),
            "n_timeouts": getattr(self.scheduler, "n_timeouts", 0),
            "soh_history": {tr.tid: tr.batt.history for tr in self.trucks},
            "swap_frac": (sum(tr.swap_events for tr in self.trucks) /
                          max(1, sum(tr.swap_events + tr.charge_events for tr in self.trucks))),
            "link_wait_mean": float(np.mean([tr.link_wait for tr in self.trucks])),
            # revision: fleet-level haul-cycle consistency check (review B-2)
            "cycle_check": {
                "nominal_cycles_per_shift": cfg.T_shift / cfg.cyc_time,
                "haul_cycles_shift_mean": float(batt_df["haul_cycles_shift"].mean()),
                "prod_frac_mean": float(batt_df["prod_frac"].mean()),
                "cycles_expected_avail_mean": float(batt_df["cycles_expected_avail"].mean()),
                "cycle_count_ratio_mean": float(batt_df["cycle_count_ratio"].mean()),
                "link_wait_frac_mean": float(batt_df["link_wait_min"].mean() / cfg.T_shift),
            },
        }
        return DESResult(neff_timeline=neff_df, throughput=shift_tons, ss_tons=ss_tons,
                         queue_times=qdf, battery_obs=batt_df,
                         starvation={"sr_load": sr_load, "sr_dump": sr_dump,
                                     "sr_combined": (sr_load + sr_dump) / 2},
                         events=ev_df, extra=extra)