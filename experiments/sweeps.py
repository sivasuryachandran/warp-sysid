"""B2 extra experiments: recovery error vs sensor noise, vs amount of data, and convergence from random starts.

    python experiments/sweeps.py [--iters 800] [--starts 20] [--only noise|data|init]
"""
import argparse

import numpy as np
from _util import out, write_csv

import matplotlib.pyplot as plt
from sysid import pendulum as P
from sysid.common import pct_err

ap = argparse.ArgumentParser()
ap.add_argument("--iters", type=int, default=800)
ap.add_argument("--starts", type=int, default=20)
ap.add_argument("--only", choices=["noise", "data", "init"])
a = ap.parse_args()


def row(tag, value, est, loss):
    e = pct_err(est, P.TRUE)
    return dict(sweep=tag, value=value, m=f"{est[0]:.4f}", b=f"{est[1]:.4f}", tau_c=f"{est[2]:.4f}",
                err_m_pct=f"{e[0]:+.2f}", err_b_pct=f"{e[1]:+.2f}", err_tauc_pct=f"{e[2]:+.2f}",
                max_abs_err_pct=f"{np.abs(e).max():.2f}", final_loss=f"{loss:.3e}")


fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))

if a.only in (None, "noise"):
    rows = []
    for sigma in (0.0, 0.001, 0.002, 0.005, 0.01):
        est, h = P.calibrate(P.make_dataset(noise=sigma), iters=a.iters, verbose=False)
        rows.append(row("noise_rad", sigma, est, h[-1, 1]))
        print(rows[-1])
    write_csv("sweep_noise.csv", rows)
    x = [r["value"] for r in rows]
    for k, n in (("err_m_pct", "m"), ("err_b_pct", "b"), ("err_tauc_pct", "tau_c")):
        axes[0].plot(x, [abs(float(r[k])) for r in rows], "o-", label=n)
    axes[0].set_xlabel("sensor noise sigma [rad]")
    axes[0].set_ylabel("|recovery error| [%]")
    axes[0].set_title("Error vs noise (8 trajectories)")
    axes[0].legend()

if a.only in (None, "data"):
    rows = []
    for n in (1, 2, 4, 8):
        est, h = P.calibrate(P.make_dataset(n=n), iters=a.iters, verbose=False)
        rows.append(row("n_trajectories", n, est, h[-1, 1]))
        print(rows[-1])
    write_csv("sweep_data.csv", rows)
    x = [r["value"] for r in rows]
    for k, n in (("err_m_pct", "m"), ("err_b_pct", "b"), ("err_tauc_pct", "tau_c")):
        axes[1].plot(x, [abs(float(r[k])) for r in rows], "o-", label=n)
    axes[1].set_xscale("log", base=2)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("trajectories (2 s each)")
    axes[1].set_title("Error vs amount of data (sigma = 0.002)")
    axes[1].legend()

if a.only in (None, "init"):
    rng = np.random.default_rng(42)
    data = P.make_dataset()
    rows = []
    for s in range(a.starts):
        guess = (P.TRUE * np.exp(rng.uniform(np.log(0.2), np.log(5.0), 3))).astype(np.float32)
        est, h = P.calibrate(data, guess=guess, iters=a.iters, verbose=False)
        r = row("random_start", s, est, h[-1, 1])
        r["guess"] = np.array2string(guess, precision=4)
        r["converged"] = float(r["max_abs_err_pct"]) < 2.0
        rows.append(r)
        print(r)
    write_csv("sweep_init.csv", rows)
    ok = np.mean([r["converged"] for r in rows])
    print(f"converged (all params within 2%): {ok * 100:.0f}% of {a.starts} starts")
    axes[2].bar(range(len(rows)), [float(r["max_abs_err_pct"]) for r in rows],
                color=["C2" if r["converged"] else "C3" for r in rows])
    axes[2].axhline(2.0, color="gray", ls=":")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("random start (0.2x-5x of truth)")
    axes[2].set_ylabel("max |error| [%]")
    axes[2].set_title(f"Initial-guess sweep: {ok * 100:.0f}% converge")

fig.tight_layout()
fig.savefig(out("sweeps.png" if a.only is None else f"sweep_{a.only}.png"), dpi=150)
