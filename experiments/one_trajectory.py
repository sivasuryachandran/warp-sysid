"""What actually happens with one trajectory (the n = 1 row of the data sweep).

After 800 Adam iterations the fit has b +81% and tau_c -90%, and its loss (4.3e-6) looks like the noise floor
(sigma^2 = 4.0e-6). This script checks whether that is a wrong answer the data cannot reject, or a fit that has
not finished: it compares the loss at the fit with the loss at the true parameters, keeps optimizing, and reports
the Fisher condition number that predicts the slow convergence.

    python experiments/one_trajectory.py [--more 3000]
"""
import argparse

import numpy as np
from _util import out, write_csv

import matplotlib.pyplot as plt
from sysid import pendulum as P
from sysid.common import pct_err

ap = argparse.ArgumentParser()
ap.add_argument("--first", type=int, default=800)
ap.add_argument("--more", type=int, default=3000)
ap.add_argument("--lr-more", type=float, default=0.02)
a = ap.parse_args()

data = P.make_dataset(n=1)  # same data as the n = 1 row of sweeps.py
crlb, H, ev = P.fisher_crlb(P.make_dataset(n=1, noise=0.0), 0.002)
Hi = np.linalg.inv(H)
cond8 = np.linalg.eigvalsh(P.fisher_crlb(P.make_dataset(n=8, noise=0.0), 0.002)[1])

est1, h1 = P.calibrate(data, iters=a.first, verbose=False)
est2, h2 = P.calibrate(data, guess=est1, iters=a.more, lr=a.lr_more, verbose=False)
loss_true = P.loss_and_grad(np.log(P.TRUE), data)[0]

rows = []
for stage, est, loss in (("after first run", est1, P.loss_and_grad(np.log(est1), data)[0]),
                         ("after continuing", est2, P.loss_and_grad(np.log(est2), data)[0]),
                         ("true parameters", P.TRUE, loss_true)):
    e = pct_err(est, P.TRUE)
    rows.append(dict(stage=stage, iterations={"after first run": a.first, "after continuing": a.first + a.more}.get(stage, ""),
                     m=f"{est[0]:.4f}", b=f"{est[1]:.4f}", tau_c=f"{est[2]:.4f}", err_m_pct=f"{e[0]:+.2f}",
                     err_b_pct=f"{e[1]:+.2f}", err_tauc_pct=f"{e[2]:+.2f}", loss=f"{loss:.4e}",
                     loss_vs_true=f"{loss / loss_true:.3f}"))
    print(rows[-1])
write_csv("one_trajectory.csv", rows)
write_csv("one_trajectory_fisher.csv", [dict(
    trajectories=1, condition_number=f"{ev[-1] / ev[0]:.3g}", condition_number_8_trajectories=f"{cond8[-1] / cond8[0]:.3g}",
    corr_b_tauc=f"{Hi[1, 2] / np.sqrt(Hi[1, 1] * Hi[2, 2]):+.4f}",
    crlb_std_m_pct=f"{100 * crlb[0]:.2f}", crlb_std_b_pct=f"{100 * crlb[1]:.2f}", crlb_std_tauc_pct=f"{100 * crlb[2]:.2f}")])

it = np.concatenate([h1[:, 0], h2[:, 0] + a.first])
hist = np.concatenate([h1, h2])
fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
axes[0].semilogy(it, hist[:, 1])
axes[0].axhline(loss_true, color="black", ls=":", label="loss at true parameters")
axes[0].set_title("loss, one trajectory")
for k, (j, name) in enumerate(((3, "b"), (4, "tau_c"))):
    axes[k + 1].plot(it, hist[:, j])
    axes[k + 1].axhline(P.TRUE[j - 2], color="black", ls=":", label="true")
    axes[k + 1].set_title(f"{name} (true {P.TRUE[j - 2]:g})")
for ax in axes:
    ax.axvline(a.first, color="gray", lw=0.8, ls="--")
    ax.set_xlabel("iteration (dashed: where the sweep stopped)")
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(out("one_trajectory.png"), dpi=150)
print("wrote results/one_trajectory.png")
