import time, sys
sys.path.insert(0, ".")
from concurrent.futures import ThreadPoolExecutor
from lab.s2.workloads import w1_route_cost as w
from lab.s2 import executors
def run(label, call):
    t=time.perf_counter(); [w(i) for i in range(1,17)]; seq=time.perf_counter()-t
    for n in (2,4,8):
        t=time.perf_counter(); call(n); print(label, n, round(seq/(time.perf_counter()-t),2))
run("direct map", lambda n: list(ThreadPoolExecutor(n).map(w, range(1,17))))
run("executors.run_threads", lambda n: executors.run_threads(w, [(i,) for i in range(1,17)], n))

# same function body, compiled in this process instead of imported from lab.s2.workloads
src = open("lab/s2/workloads.py").read()
g = {}
exec("W1_STEPS = 800_000\n" + src[src.index("def w1_route_cost"):src.index("_BLOCK =")], g)
w = g["w1_route_cost"]
run("same body, exec'd copy", lambda n: list(ThreadPoolExecutor(n).map(w, range(1, 17))))
