"""W3: CPU vs GPU. (a) Same answers? (b) Where does the GPU start to win?

sysid picks its device once, at import (SYSID_DEVICE), so each device runs in its own process: this script
starts itself twice with --worker cpu / --worker cuda and compares what the two workers wrote.

(a) The headline pendulum calibration (rich excitation, 8 trajectories, 800 iterations, lr 0.1) on each device.
    Compared: one loss + gradient at the initial guess, and the final parameters.
    Tolerances, float32: 1e-4 relative for one loss/gradient evaluation (the loss is summed with atomic_add,
    whose order differs between devices), 1e-3 relative for parameters after 800 Adam steps (tiny differences
    pass through every step).
(b) Wall time of one forward + backward pass (pendulum, 1,000 steps) for 8 / 64 / 512 / 4,096 / 32,768
    trajectories: median of 5 after 2 warm-up passes, wp.synchronize() before reading the clock.

    python experiments/cpu_vs_gpu.py            # needs a CUDA GPU; without one it exits 3 and logs SKIPPED
Writes results/cpu_vs_gpu.csv and results/cpu_vs_gpu.md.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SIZES = (8, 64, 512, 4096, 32768)
TOL_EVAL, TOL_PARAMS = 1e-4, 1e-3


def worker(device, outfile):
    os.environ["SYSID_DEVICE"] = device
    sys.path.insert(0, os.path.dirname(HERE))
    import numpy as np
    import warp as wp

    from sysid import pendulum as P
    from sysid.common import DEV
    assert DEV == device, (DEV, device)
    res = dict(device=device, warp=wp.__version__)
    data = P.make_dataset(kind="rich")  # the headline dataset
    loss0, g0 = P.loss_and_grad(np.log(P.GUESS), data)
    res.update(loss_at_guess=loss0, grad_at_guess=[float(x) for x in g0])
    t0 = time.time()
    est, hist = P.calibrate(data, iters=800, verbose=False)
    res.update(params=[float(x) for x in est], final_loss=float(hist[-1, 1]), calibration_seconds=time.time() - t0)
    timing = {}
    for n in SIZES:
        d = P.make_dataset(n=n, kind="rich")
        p = np.log(P.GUESS)
        for _ in range(2):  # warm-up: kernel compilation / module load happen here, not in the timing
            P.loss_and_grad(p, d)
        wp.synchronize()
        ts = []
        for _ in range(5):
            t = time.perf_counter()
            P.loss_and_grad(p, d)  # ends with .numpy() copies, which also wait for the device
            wp.synchronize()
            ts.append(time.perf_counter() - t)
        timing[n] = statistics.median(ts)
        print(f"{device}: {n:6d} trajectories  {timing[n] * 1e3:9.1f} ms per forward+backward")
    res["fwd_bwd_seconds"] = timing
    json.dump(res, open(outfile, "w"), indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["cpu", "cuda"])
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.worker:
        return worker(a.worker, a.out)

    sys.path.insert(0, os.path.dirname(HERE))
    import warp as wp
    wp.config.quiet = True
    wp.init()
    results = os.path.join(os.path.dirname(HERE), "results")
    logs = os.path.join(os.path.dirname(HERE), "logs", "gaps_run")
    os.makedirs(logs, exist_ok=True)
    if wp.get_cuda_device_count() == 0:
        with open(os.path.join(logs, "SKIPPED.md"), "a") as f:
            f.write(f"- **W3 CPU vs GPU** ({time.strftime('%Y-%m-%d %H:%M')}): no CUDA device on this machine; "
                    "run experiments/cpu_vs_gpu.py on the GPU VM.\n")
        print("SKIPPED W3: no CUDA device")
        sys.exit(3)

    r = {}
    for dev in ("cpu", "cuda"):
        f = os.path.join(logs, f"cpu_vs_gpu_{dev}.json")
        subprocess.run([sys.executable, __file__, "--worker", dev, "--out", f], check=True)
        r[dev] = json.load(open(f))

    import numpy as np
    rel = lambda x, y: float(np.max(np.abs(np.array(x) - np.array(y)) / np.maximum(np.abs(np.array(y)), 1e-30)))
    d_loss = rel([r["cuda"]["loss_at_guess"]], [r["cpu"]["loss_at_guess"]])
    d_grad = rel(r["cuda"]["grad_at_guess"], r["cpu"]["grad_at_guess"])
    d_par = rel(r["cuda"]["params"], r["cpu"]["params"])
    ok = d_loss <= TOL_EVAL and d_grad <= TOL_EVAL and d_par <= TOL_PARAMS

    rows = []
    for n in SIZES:
        c, g = r["cpu"]["fwd_bwd_seconds"][str(n)], r["cuda"]["fwd_bwd_seconds"][str(n)]
        rows.append(dict(trajectories=n, cpu_ms=round(c * 1e3, 2), gpu_ms=round(g * 1e3, 2), gpu_speedup=round(c / g, 3)))
    import csv
    with open(os.path.join(results, "cpu_vs_gpu.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    first_win = next((row["trajectories"] for row in rows if row["gpu_speedup"] > 1), None)
    md = ["# CPU vs GPU (W3)", "", f"Warp {r['cpu']['warp']}. Pendulum, rich excitation.", "",
          "## (a) Same answers?", "",
          "| Quantity | Max relative difference, GPU vs CPU | Tolerance | Within? |", "| --- | ---: | ---: | --- |",
          f"| Loss at the initial guess | {d_loss:.2e} | {TOL_EVAL:.0e} | {'yes' if d_loss <= TOL_EVAL else 'NO'} |",
          f"| Gradient at the initial guess (3 components) | {d_grad:.2e} | {TOL_EVAL:.0e} | {'yes' if d_grad <= TOL_EVAL else 'NO'} |",
          f"| Parameters after 800 iterations (m, b, τc) | {d_par:.2e} | {TOL_PARAMS:.0e} | {'yes' if d_par <= TOL_PARAMS else 'NO'} |",
          "", f"CPU params {np.round(r['cpu']['params'], 6).tolist()}, GPU params {np.round(r['cuda']['params'], 6).tolist()}; "
          f"calibration time CPU {r['cpu']['calibration_seconds']:.1f} s, GPU {r['cuda']['calibration_seconds']:.1f} s.", "",
          "## (b) One forward + backward pass (1,000 steps), median of 5", "",
          "| Trajectories | CPU (ms) | GPU (ms) | GPU speedup |", "| ---: | ---: | ---: | ---: |"]
    md += [f"| {row['trajectories']:,} | {row['cpu_ms']:,.1f} | {row['gpu_ms']:,.1f} | {row['gpu_speedup']:.2f}× |" for row in rows]
    md += ["", f"GPU first faster at: {first_win:,} trajectories." if first_win else "GPU never faster in this range."]
    open(os.path.join(results, "cpu_vs_gpu.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
