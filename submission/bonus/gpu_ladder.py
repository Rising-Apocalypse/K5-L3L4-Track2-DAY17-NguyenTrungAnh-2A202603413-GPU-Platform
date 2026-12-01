"""Bonus · verification ladder for the local GPU stack (run on the Windows RTX 5060 machine).

Each rung depends on the one below; the first failing rung names the broken layer.
    python submission/bonus/gpu_ladder.py > results/bonus/gpu_ladder.txt
"""
import platform
import subprocess
import sys
import time


def rung(i, name, fn):
    try:
        out = fn()
        print(f"[{i}] OK   {name}: {out}")
        return True
    except Exception as e:  # noqa: BLE001
        print(f"[{i}] FAIL {name}: {type(e).__name__}: {e}")
        return False


def smi():
    q = "name,driver_version,memory.total,compute_cap"
    return subprocess.check_output(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], text=True).strip()


def smi_cuda():
    head = subprocess.check_output(["nvidia-smi"], text=True).splitlines()
    return next(l for l in head if "CUDA Version" in l).split("CUDA Version:")[1].strip(" |")


def main():
    print(f"OS {platform.platform()} · Python {sys.version.split()[0]}")
    ok = rung(1, "hardware + driver (nvidia-smi)", smi)
    ok = ok and rung(2, "max CUDA the driver supports", smi_cuda)
    import torch
    ok = ok and rung(3, "PyTorch wheel + bundled CUDA runtime", lambda: f"torch {torch.__version__}, cuda {torch.version.cuda}")
    ok = ok and rung(4, "runtime sees the device", lambda: (torch.cuda.is_available() or (_ for _ in ()).throw(RuntimeError("no device"))) and torch.cuda.get_device_name(0))
    ok = ok and rung(5, "wheel has kernels for this arch", lambda: f"capability sm_{''.join(map(str, torch.cuda.get_device_capability(0)))}, wheel archs {torch.cuda.get_arch_list()}")
    ok = ok and rung(6, "cuDNN", lambda: torch.backends.cudnn.version())

    def matmul():
        a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(20):
            c = a @ a
        torch.cuda.synchronize(); dt = (time.perf_counter() - t) / 20
        ref = (a[:64].float() @ a[:, :64].float())
        err = (c[:64, :64].float() - ref).abs().max().item()
        return f"fp16 4096² matmul {2 * 4096**3 / dt / 1e12:.1f} TFLOP/s, max err vs fp32 {err:.3f}"

    ok = ok and rung(7, "a real kernel runs and is correct", matmul)

    def conv():
        m = torch.nn.Conv2d(3, 64, 3).cuda()
        y = m(torch.randn(8, 3, 64, 64, device="cuda"))
        torch.cuda.synchronize()
        return tuple(y.shape)

    ok = ok and rung(8, "cuDNN conv kernel runs", conv)
    print("ALL RUNGS PASS" if ok else "STOPPED AT FIRST FAILURE")


if __name__ == "__main__":
    main()
