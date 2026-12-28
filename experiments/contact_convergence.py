"""W1: run the ball-contact calibration until k and c stop moving, instead of stopping at 400 iterations.

Same setup as calibrate_contact.py: same dataset (3 drops, 1,500 steps at 0.5 ms, noise 0.1 mm, seed 1), same
initial guess (k = 2,000 N/m, c = 6 N s/m), same Adam learning rate (0.05). The only differences: up to 3,000
iterations, and an early stop once BOTH k and c change by less than 1e-4 (relative) over the last 100 iterations.
The loop below is the same as contact.calibrate's, with the stop rule added.

    python experiments/contact_convergence.py [--max-iters 3000] [--window 100] [--tol 1e-4]

Writes results/contact_convergence.csv (every iteration), .png, .md, and .json (the stop iteration, used by W2).
"""
import argparse
import json
import time

import numpy as np
from _util import out, write_csv

import matplotlib.pyplot as plt
from sysid import contact as Ct
from sysid.common import Adam, pct_err

ap = argparse.ArgumentParser()
ap.add_argument("--max-iters", type=int, default=3000)
ap.add_argument("--window", type=int, default=100)
ap.add_argument("--tol", type=float, default=1e-4)
a = ap.parse_args()

NOISE = 1e-4  # metres, as in Ct.make_dataset's default
data = Ct.make_dataset()  # identical to the headline run's data (seed 1)
opt = Adam(np.log(Ct.GUESS), 0.05)
hist = []  # [iteration, loss, k, c]: the loss is evaluated at the parameters on the same row
stop_it = None
t0 = time.time()
for it in range(1, a.max_iters + 1):
    loss, g = Ct.loss_and_grad(opt.p, data)
    hist.append([it, loss, *np.exp(opt.p)])
    opt.step(g)
    if it % 100 == 0:
        k, c = np.exp(opt.p)
        print(f"it {it:4d} loss {loss:.4e}  k={k:.2f} c={c:.5f}")
    if it > a.window:
        now, then = np.array(hist[-1][2:]), np.array(hist[-1 - a.window][2:])
        if np.all(np.abs(now - then) / np.abs(then) < a.tol):  # both parameters have stopped moving
            stop_it = it
            break
secs = time.time() - t0
hist = np.array(hist)
final = hist[-1, 2:]
loss_true = Ct.loss_only(np.log(Ct.TRUE), data)  # loss of the true parameters on the same noisy data


def settle(col, rel):
    """First iteration from which the parameter stays within rel of its final value for the rest of the run."""
    dev = np.abs(hist[:, col] - hist[-1, col]) / abs(hist[-1, col])
    outside = np.nonzero(dev >= rel)[0]
    return int(hist[outside[-1] + 1, 0]) if len(outside) else 1


def settle_true(col, true, rel):
    """First iteration from which the parameter stays within rel of the TRUE value; None if it never does."""
    outside = np.nonzero(np.abs(hist[:, col] - true) / true >= rel)[0]
    if len(outside) and outside[-1] == len(hist) - 1:
        return None
    return int(hist[outside[-1] + 1, 0]) if len(outside) else 1


rows = [dict(iteration=int(h[0]), loss=f"{h[1]:.6e}", k=f"{h[2]:.3f}", c=f"{h[3]:.6f}",
             err_k_pct=f"{pct_err(h[2], Ct.TRUE[0]):+.4f}", err_c_pct=f"{pct_err(h[3], Ct.TRUE[1]):+.4f}") for h in hist]
write_csv("contact_convergence.csv", rows)
err = pct_err(final, Ct.TRUE)
summary = dict(stopped_early=stop_it is not None, stop_iteration=int(hist[-1, 0]), max_iters=a.max_iters,
               rule=f"|change| / value < {a.tol} over {a.window} iterations, for both k and c",
               k=float(final[0]), c=float(final[1]), err_k_pct=float(err[0]), err_c_pct=float(err[1]),
               final_loss=float(hist[-1, 1]), noise_var=NOISE ** 2, loss_at_true=loss_true,
               final_loss_over_noise_var=float(hist[-1, 1] / NOISE ** 2),
               final_loss_over_loss_at_true=float(hist[-1, 1] / loss_true),
               k_within_0p1pct_of_final_from=settle(2, 1e-3), c_within_0p1pct_of_final_from=settle(3, 1e-3),
               k_within_0p5pct_of_true_from=settle_true(2, Ct.TRUE[0], 0.005),
               err_k_pct_at_400=float(pct_err(hist[399, 2], Ct.TRUE[0])) if len(hist) >= 400 else None,
               seconds=round(secs, 1))
json.dump(summary, open(out("contact_convergence.json"), "w"), indent=2)
print(json.dumps(summary, indent=2))

md = ["# Contact calibration run to convergence (W1)", "",
      f"Same data and settings as the headline contact fit; up to {a.max_iters} iterations with the stop rule "
      f"\"{summary['rule']}\".", "",
      "| | Value |", "| --- | --- |",
      f"| Stopped | {'early, at iteration ' + str(summary['stop_iteration']) if stop_it else 'no: hit the iteration cap'} |",
      f"| k (true 5,000 N/m) | {final[0]:.2f} ({err[0]:+.3f}%) |",
      f"| c (true 2.0 N·s/m) | {final[1]:.5f} ({err[1]:+.3f}%) |",
      f"| k error at iteration 400 (the headline run) | {summary['err_k_pct_at_400']:+.3f}% |" if summary["err_k_pct_at_400"] is not None else "| k at 400 | n/a |",
      f"| k within 0.1% of its final value from iteration | {summary['k_within_0p1pct_of_final_from']} |",
      f"| c within 0.1% of its final value from iteration | {summary['c_within_0p1pct_of_final_from']} |",
      f"| k within 0.5% of the true value from iteration | {summary['k_within_0p5pct_of_true_from']} |",
      f"| Final loss | {summary['final_loss']:.4e} |",
      f"| Noise variance σ² | {NOISE ** 2:.1e} |",
      f"| Loss at the true parameters (same data) | {loss_true:.4e} |",
      f"| Final loss ÷ σ² | {summary['final_loss_over_noise_var']:.3f} |",
      f"| Final loss ÷ loss at truth | {summary['final_loss_over_loss_at_true']:.4f} |",
      f"| Time | {secs:.0f} s |"]
open(out("contact_convergence.md"), "w").write("\n".join(md) + "\n")
print("wrote results/contact_convergence.md")

fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
axes[0].semilogy(hist[:, 0], hist[:, 1], label="loss")
axes[0].axhline(NOISE ** 2, color="gray", ls=":", label="noise variance σ²")
axes[0].axhline(loss_true, color="black", ls="--", lw=0.8, label="loss at true parameters")
axes[0].set_title("loss")
for j, (col, name) in enumerate(((2, "k [N/m]"), (3, "c [N s/m]"))):
    axes[j + 1].plot(hist[:, 0], hist[:, col])
    axes[j + 1].axhline(Ct.TRUE[j], color="black", ls=":", label="true")
    axes[j + 1].axvline(400, color="gray", ls="--", lw=0.8, label="headline run stopped (400)")
    axes[j + 1].set_title(name)
for ax in axes:
    ax.set_xlabel("iteration")
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(out("contact_convergence.png"), dpi=150)
print("wrote results/contact_convergence.png")
