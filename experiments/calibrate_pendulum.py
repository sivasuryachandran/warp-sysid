"""B2: recover pendulum m, b, tau_c by backpropagating through 1,000 simulation steps.
Runs rich excitation (the main result) and weak excitation (the identifiability finding).

    python experiments/calibrate_pendulum.py [--iters 800]
"""
import argparse
import time

import numpy as np
from _util import fmt, out, write_csv

import matplotlib.pyplot as plt
from sysid import pendulum as P
from sysid.common import pct_err

ap = argparse.ArgumentParser()
ap.add_argument("--iters", type=int, default=800)
a = ap.parse_args()

rows, hists = [], {}
for kind in ("rich", "weak"):
    print(f"== {kind} excitation")
    data = P.make_dataset(kind=kind)
    t0 = time.time()
    est, hist = P.calibrate(data, iters=a.iters)
    secs = time.time() - t0
    hists[kind] = hist
    at300 = hist[min(299, len(hist) - 1), 2:]
    for j, name in enumerate(P.NAMES):
        rows.append(dict(excitation=kind, param=name, true=fmt(P.TRUE[j]), guess=fmt(P.GUESS[j]),
                         recovered_at_300=fmt(at300[j]), err_pct_at_300=fmt(pct_err(at300[j], P.TRUE[j])[()], 3),
                         recovered=fmt(est[j]), err_pct=fmt(pct_err(est[j], P.TRUE[j])[()], 3),
                         final_loss=f"{hist[-1, 1]:.3e}", noise_var=f"{0.002 ** 2:.1e}", iters=a.iters,
                         seconds=round(secs, 1)))
write_csv("pendulum_calibration.csv", rows)
for r in rows:
    print(f"{r['excitation']:5s} {r['param']:6s} true {r['true']:<7} -> {r['recovered']:<8} ({r['err_pct']:+.2f}%)"
          f"   @300: {r['recovered_at_300']} ({r['err_pct_at_300']:+.1f}%)")

fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
for kind, ls in (("rich", "-"), ("weak", "--")):
    h = hists[kind]
    axes[0].semilogy(h[:, 0], h[:, 1], ls, label=f"{kind} excitation")
    for j in range(3):
        axes[j + 1].plot(h[:, 0], h[:, 2 + j], ls, label=kind)
axes[0].axhline(0.002 ** 2, color="gray", ls=":", label="noise variance")
axes[0].set_title("loss (MSE, rad$^2$)")
for j, name in enumerate(P.NAMES):
    axes[j + 1].axhline(P.TRUE[j], color="black", lw=0.8, ls=":")
    axes[j + 1].set_title(f"{name} (true {P.TRUE[j]:g})")
for ax in axes:
    ax.set_xlabel("iteration")
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(out("pendulum_calibration.png"), dpi=150)
print("wrote results/pendulum_calibration.png")
