"""Bonus · W1 (pure Python, holds the GIL) under threads/processes on a GIL build vs free-threaded 3.14t.

Run from repo root with each interpreter:
    python -m submission.bonus.ft_w1            # GIL build
    python3.14t -m submission.bonus.ft_w1       # free-threaded build
Writes results/bonus/ft_w1_<tag>.json. Uses the frozen W1 workload unchanged.
"""
from __future__ import annotations

import json
import platform
import statistics
import sys
import sysconfig
import time
from pathlib import Path

from lab.s2 import executors
from lab.s2.workloads import w1_route_cost

TASKS = [(i + 1,) for i in range(16)]
NS = [1, 2, 4, 8]
REPEAT = 3


def timed(mode: str, n: int) -> float:
    runs = []
    for _ in range(REPEAT):
        t0 = time.perf_counter()
        executors.RUNNERS[mode](w1_route_cost, TASKS, n)
        runs.append(time.perf_counter() - t0)
    return statistics.median(runs)


def main() -> None:
    gil_enabled = getattr(sys, "_is_gil_enabled", lambda: True)()
    tag = "ft" if not gil_enabled else "gil"
    seq = timed("sequential", 1)
    out = {"python": platform.python_version(), "free_threaded_build": bool(sysconfig.get_config_var("Py_GIL_DISABLED")),
           "gil_enabled_at_runtime": gil_enabled, "tasks": len(TASKS), "repeat_median_of": REPEAT,
           "sequential_s": seq, "threads": {}, "processes": {}}
    print(f"Python {out['python']}  GIL enabled: {gil_enabled}  sequential {seq:.2f}s")
    for mode in ("threads", "processes"):
        for n in NS:
            s = timed(mode, n)
            out[mode][n] = {"seconds": s, "speedup": seq / s}
            print(f"  {mode:9s} n={n}  {s:6.2f}s  S={seq / s:5.2f}x")
    p = Path("results/bonus") / f"ft_w1_{tag}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print("saved", p)


if __name__ == "__main__":
    main()
