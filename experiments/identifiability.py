"""Identifiability, tested: Monte-Carlo calibration over noise seeds for weak vs rich excitation, compared with
the Cramer-Rao lower bound computed from Warp tape gradients (sysid.pendulum.fisher_crlb).

Weak excitation (one small slow torque, starts within +-0.1 rad) keeps speeds in a narrow band, where viscous
(b w) and Coulomb (tau_c tanh(w/eps)) braking look alike. The bound says how much wider the spread of the
estimates must be; the Monte-Carlo runs check it.

    python experiments/identifiability.py [--sigma 0.01] [--seeds 6] [--iters 500]
"""
import argparse

import numpy as np
import warp as wp
from _util import out, write_csv

import matplotlib.pyplot as plt
from sysid import pendulum as P
from sysid.common import DEV

ap = argparse.ArgumentParser()
ap.add_argument("--sigma", type=float, default=0.01)
ap.add_argument("--seeds", type=int, default=6)
ap.add_argument("--iters", type=int, default=500)
a = ap.parse_args()

def jacobian(data, h=1e-2):
    """d(all simulated angles) / d(log-params), central differences of the Warp simulation."""
    p = np.log(P.TRUE).astype(np.float64)

    def traj(q):
        th, _ = P.simulate(wp.array(q.astype(np.float32), dtype=float, device=DEV), data["th0"], data["w0"], data["u"])
        return th.numpy().astype(np.float64).ravel()

    return np.array([(traj(p + e) - traj(p - e)) / (2 * h) for e in np.eye(3) * h]).T


rows, summary, ests = [], [], {}
for kind in ("rich", "weak"):
    crlb, _, ev = P.fisher_crlb(P.make_dataset(kind=kind, noise=0.0), a.sigma)
    # Linearized estimator: delta log p = (J^T J)^-1 J^T noise. Checked per seed against the real calibration
    # below, then sampled 2,000 times to get a spread that 6 seeds cannot pin down.
    A = np.linalg.solve(*(lambda J: (J.T @ J, J.T))(jacobian(P.make_dataset(kind=kind, noise=0.0))))
    lin_std = 100 * (np.random.default_rng(9).normal(0, a.sigma, (2000, A.shape[1])) @ A.T).std(0)
    est = []
    for seed in range(a.seeds):
        # same initial angles and torques for every seed (seed 0 geometry), only the noise changes
        clean = P.make_dataset(kind=kind, noise=0.0)
        rng = np.random.default_rng(100 + seed)
        noisy = clean["obs_np"] + rng.normal(0, a.sigma, clean["obs_np"].shape).astype(np.float32)
        clean["obs_np"] = noisy
        clean["obs"] = wp.array(noisy, dtype=float, device=DEV)
        e, h = P.calibrate(clean, iters=a.iters, verbose=False)
        est.append(e)
        lin = 100 * A @ (noisy.astype(np.float64).ravel() - P.make_dataset(kind=kind, noise=0.0)["obs_np"].ravel())
        act = 100 * (np.log(e) - np.log(P.TRUE))
        rows.append(dict(excitation=kind, seed=seed, m=f"{e[0]:.4f}", b=f"{e[1]:.4f}", tau_c=f"{e[2]:.4f}",
                         final_loss=f"{h[-1, 1]:.3e}",
                         **{f"{n}_err_pct": f"{act[j]:+.3f}" for j, n in enumerate(P.NAMES)},
                         **{f"{n}_linear_pred_pct": f"{lin[j]:+.3f}" for j, n in enumerate(P.NAMES)}))
        print(rows[-1])
    est = np.array(est)
    ests[kind] = est
    err = 100 * (est - P.TRUE) / P.TRUE
    for j, name in enumerate(P.NAMES):
        summary.append(dict(excitation=kind, param=name, sigma=a.sigma, seeds=a.seeds,
                            crlb_std_pct=f"{100 * crlb[j]:.3f}", linearized_std_2000_draws_pct=f"{lin_std[j]:.3f}",
                            measured_std_pct=f"{err[:, j].std(ddof=1):.3f}",
                            mean_err_pct=f"{err[:, j].mean():+.3f}", worst_abs_err_pct=f"{np.abs(err[:, j]).max():.3f}",
                            fisher_condition=f"{ev[-1] / ev[0]:.3g}"))
write_csv("identifiability_runs.csv", rows)
write_csv("identifiability.csv", summary)
for s in summary:
    print(f"{s['excitation']:5s} {s['param']:6s} CRLB std {s['crlb_std_pct']:>7}%  linearized (2000 draws) "
          f"{s['linearized_std_2000_draws_pct']:>7}%  measured std ({a.seeds} seeds) {s['measured_std_pct']:>7}%"
          f"  worst |err| {s['worst_abs_err_pct']:>7}%")

fig, ax = plt.subplots(figsize=(5.5, 4.5))
for kind, mk in (("rich", "o"), ("weak", "s")):
    ax.scatter(ests[kind][:, 1], ests[kind][:, 2], marker=mk, label=f"{kind} excitation")
ax.scatter([P.TRUE[1]], [P.TRUE[2]], marker="*", s=200, color="black", label="truth")
ax.set_xlabel("viscous friction b [N m s]")
ax.set_ylabel("Coulomb friction tau_c [N m]")
ax.set_title(f"Estimates over {a.seeds} noise seeds (sigma = {a.sigma} rad)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(out("identifiability.png"), dpi=150)
print("wrote results/identifiability.png")
