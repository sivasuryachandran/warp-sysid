"""B2: recover ground-contact stiffness k and damping c of a bouncing ball.

    python experiments/calibrate_contact.py [--iters 400]
"""
import argparse
import time

import numpy as np
import warp as wp
from _util import fmt, out, write_csv

import matplotlib.pyplot as plt
from sysid import contact as Ct
from sysid.common import DEV, pct_err

ap = argparse.ArgumentParser()
ap.add_argument("--iters", type=int, default=400)
a = ap.parse_args()

data = Ct.make_dataset()
t0 = time.time()
est, hist = Ct.calibrate(data, iters=a.iters)
secs = time.time() - t0
rows = [dict(param=n, true=fmt(Ct.TRUE[j]), guess=fmt(Ct.GUESS[j]), recovered=fmt(est[j]),
             err_pct=fmt(pct_err(est[j], Ct.TRUE[j])[()], 3), final_loss=f"{hist[-1, 1]:.3e}", iters=a.iters,
             seconds=round(secs, 1)) for j, n in enumerate(Ct.NAMES)]
write_csv("contact_calibration.csv", rows)
for r in rows:
    print(f"{r['param']} true {r['true']} -> {r['recovered']} ({r['err_pct']:+.2f}%)")

t = np.arange(data["T"] + 1) * Ct.DT
z_guess, _ = Ct.simulate(wp.array(np.log(Ct.GUESS), dtype=float, device=DEV), data["z0"], data["T"])
z_fit, _ = Ct.simulate(wp.array(np.log(est), dtype=float, device=DEV), data["z0"], data["T"])
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for i in range(len(data["z0"])):
    axes[0].plot(t, data["obs_np"][i], ".", ms=1.5, color=f"C{i}", alpha=0.5)
    axes[0].plot(t, z_guess.numpy()[i], ":", color=f"C{i}")
    axes[0].plot(t, z_fit.numpy()[i], "-", color=f"C{i}", lw=1)
axes[0].set_title("height: data (dots), initial guess (dotted), fit (line)")
axes[0].set_xlabel("t [s]")
axes[0].set_ylabel("z [m]")
axes[1].semilogy(hist[:, 0], hist[:, 1])
axes[1].set_title("loss")
axes[1].set_xlabel("iteration")
fig.tight_layout()
fig.savefig(out("contact_calibration.png"), dpi=150)
print("wrote results/contact_calibration.png")
