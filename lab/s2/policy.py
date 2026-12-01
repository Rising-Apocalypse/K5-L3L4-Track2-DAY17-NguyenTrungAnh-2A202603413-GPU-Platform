"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Scale on the work that is waiting, not on CPU.

    need = (arrival rate x headroom + backlog / DRAIN_S) / capacity per worker.
    Workers still starting count as capacity (cur = ready + starting), so a burst is not
    ordered twice. Scale-down waits DOWN_HOLD_S of consistently lower demand, so a short
    dip does not throw away a worker we would pay cold start for again.
    """
    DRAIN_S, HEADROOM, DOWN_HOLD_S = 2, 1.2, 10
    cur = obs.ready + obs.starting
    # served/s equals arrivals/s while nothing is queued; when saturated keep the last estimate
    rate = obs.running if obs.waiting == 0 else max(obs.running, mem.get("rate", 0.0))
    mem["rate"] = 0.6 * mem["rate"] + 0.4 * rate if "rate" in mem else rate
    lam = max(rate, mem["rate"])
    want = max(MIN_WORKERS, math.ceil((lam * HEADROOM + obs.waiting / DRAIN_S) / obs.capacity))
    if want < cur:
        low = [(t, w) for t, w in mem.get("low", []) if obs.t - t <= DOWN_HOLD_S] + [(obs.t, want)]
        mem["low"] = low
        if obs.t - low[0][0] < DOWN_HOLD_S:
            return cur
        return max(w for _, w in low)
    mem["low"] = []
    return want


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
