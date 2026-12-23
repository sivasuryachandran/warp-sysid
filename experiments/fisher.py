"""Identifiability, quantified: Fisher information for weak vs rich excitation.

At the true parameters with noise-free data the residual is zero, so the Hessian of the MSE loss is exactly
H = (2 / N) J^T J, with J the Jacobian of all N simulated angles w.r.t. the log-parameters. Each Hessian column
is a central difference of Warp tape gradients. For Gaussian angle noise sigma the Fisher information is
J^T J / sigma^2 = N H / (2 sigma^2), so the Cramer-Rao lower bound on the standard deviation of each
log-parameter (= relative error) is sigma * sqrt(2 / N) * sqrt(diag(H^-1)).

    python experiments/fisher.py
"""
import numpy as np
import warp as wp
from _util import write_csv

from sysid import pendulum as P
from sysid.common import DEV

SIGMA = 0.002
rows = []
for kind in ("rich", "weak"):
    data = P.make_dataset(kind=kind, noise=0.0)
    _, om = P.simulate(wp.array(np.log(P.TRUE), dtype=float, device=DEV), data["th0"], data["w0"], data["u"])
    speed = np.abs(om.numpy())
    crlb, H, _ = P.fisher_crlb(data, SIGMA)
    crlb = 100 * crlb
    ev, evec = np.linalg.eigh(H)
    Hinv = np.linalg.inv(H)
    weakest = evec[:, 0] / np.abs(evec[:, 0]).max()
    rows.append(dict(excitation=kind, speed_p10=f"{np.percentile(speed, 10):.3f}", speed_p90=f"{np.percentile(speed, 90):.3f}",
                     condition_number=f"{ev[-1] / ev[0]:.3g}",
                     crlb_std_m_pct=f"{crlb[0]:.3f}", crlb_std_b_pct=f"{crlb[1]:.3f}", crlb_std_tauc_pct=f"{crlb[2]:.3f}",
                     corr_b_tauc=f"{Hinv[1, 2] / np.sqrt(Hinv[1, 1] * Hinv[2, 2]):+.3f}",
                     weakest_direction="[" + " ".join(f"{v:+.2f}" for v in weakest) + "] (log m, log b, log tau_c)"))
    print(rows[-1])
write_csv("fisher.csv", rows)
