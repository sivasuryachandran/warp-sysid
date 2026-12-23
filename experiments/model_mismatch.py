"""B2 extra: fit the tanh (viscous + Coulomb) friction model to data generated with Stribeck friction,
whose breakaway torque at low speed (tau_s) exceeds the Coulomb level. What do the fitted parameters absorb?

    python experiments/model_mismatch.py [--iters 600]
"""
import argparse

import numpy as np
from _util import write_csv

from sysid import pendulum as P
from sysid.common import pct_err

ap = argparse.ArgumentParser()
ap.add_argument("--iters", type=int, default=600)
a = ap.parse_args()

rows = []
for ts, vs in ((0.05, 0.1), (0.08, 0.1), (0.12, 0.1), (0.12, 0.3)):  # ts = tau_c (no mismatch) first
    data = P.make_dataset(stribeck=(ts, vs))
    est, h = P.calibrate(data, iters=a.iters, verbose=False)
    e = pct_err(est, P.TRUE)
    rows.append(dict(tau_static=ts, v_stribeck=vs, m=f"{est[0]:.4f}", b=f"{est[1]:.4f}", tau_c=f"{est[2]:.4f}",
                     err_m_pct=f"{e[0]:+.2f}", err_b_pct=f"{e[1]:+.2f}", err_tauc_pct=f"{e[2]:+.2f}",
                     final_loss=f"{h[-1, 1]:.3e}", noise_var=f"{0.002 ** 2:.1e}"))
    print(rows[-1])
write_csv("model_mismatch.csv", rows)
