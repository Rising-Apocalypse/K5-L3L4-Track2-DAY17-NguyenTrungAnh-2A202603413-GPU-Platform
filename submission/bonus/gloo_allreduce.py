"""Bonus · gloo all-reduce on CPU vs the ring formula  t ≈ 2(N−1)/N · S / B.

B is measured, not assumed: a 2-rank send/recv of the same tensor gives the point-to-point
bandwidth of this machine's loopback + gloo. Run from repo root:
    python -m submission.bonus.gloo_allreduce
Writes results/bonus/gloo_allreduce.json.
"""
from __future__ import annotations

import json
import os
import platform
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

SIZES_MB = [1, 4, 16, 64]
NS = [2, 3, 4]
REPEAT = 10


def _init(rank, n, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=n)


def _allreduce(rank, n, port, out):
    _init(rank, n, port)
    res = {}
    for mb in SIZES_MB:
        x = torch.ones(mb * 1024 * 1024 // 4)
        for _ in range(2):
            dist.all_reduce(x)
        ts = []
        for _ in range(REPEAT):
            dist.barrier()
            t0 = time.perf_counter()
            dist.all_reduce(x)
            ts.append(time.perf_counter() - t0)
        res[mb] = statistics.median(ts)
    if rank == 0:
        out.put(res)
    dist.destroy_process_group()


def _p2p(rank, n, port, out):
    _init(rank, 2, port)
    res = {}
    for mb in SIZES_MB:
        x = torch.ones(mb * 1024 * 1024 // 4)
        ts = []
        for i in range(REPEAT + 2):
            dist.barrier()
            t0 = time.perf_counter()
            if rank == 0:
                dist.send(x, 1); dist.recv(x, 1)
            else:
                dist.recv(x, 0); dist.send(x, 0)
            if i >= 2:
                ts.append((time.perf_counter() - t0) / 2)   # one-way
        res[mb] = mb * 1024 * 1024 / statistics.median(ts)  # bytes/s
    if rank == 0:
        out.put(res)
    dist.destroy_process_group()


def _launch(fn, n, port):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=fn, args=(r, n, port, q)) for r in range(n)]
    for p in ps:
        p.start()
    r = q.get()
    for p in ps:
        p.join()
    return r


def main():
    bw = _launch(_p2p, 2, 29510)
    rows = []
    print("size  N   measured ms   ring-model ms   ratio")
    for i, n in enumerate(NS):
        t = _launch(_allreduce, n, 29520 + i)
        for mb in SIZES_MB:
            s = mb * 1024 * 1024
            model = 2 * (n - 1) / n * s / bw[mb]
            rows.append({"size_mb": mb, "n": n, "measured_s": t[mb], "ring_model_s": model,
                         "B_bytes_s": bw[mb], "measured_over_model": t[mb] / model})
            print(f"{mb:3d}MB  {n}   {t[mb]*1e3:10.2f}   {model*1e3:12.2f}   {t[mb]/model:5.2f}")
    out = {"torch": torch.__version__, "python": platform.python_version(), "cpu_count": os.cpu_count(),
           "p2p_bandwidth_bytes_s": bw, "repeat_median_of": REPEAT, "rows": rows}
    p = Path("results/bonus/gloo_allreduce.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print("B (GB/s):", {k: round(v / 1e9, 2) for k, v in bw.items()}, "\nsaved", p)


if __name__ == "__main__":
    main()
