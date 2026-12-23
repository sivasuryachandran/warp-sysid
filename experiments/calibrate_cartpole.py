"""B4 step 1: calibrate cart-pole m_cart, m_pole, l, b_c from known open-loop forces (no controller).
Writes results/cartpole_calibration.csv and results/cartpole_calibrated.json for the controller study.

    python experiments/calibrate_cartpole.py [--iters 600]
"""
import argparse
import json
import time

from _util import fmt, out, write_csv

from sysid import cartpole as C
from sysid.common import pct_err

ap = argparse.ArgumentParser()
ap.add_argument("--iters", type=int, default=600)
a = ap.parse_args()

data = C.make_dataset()
t0 = time.time()
est, hist = C.calibrate(data, iters=a.iters)
secs = time.time() - t0
rows = [dict(param=n, true=fmt(C.TRUE[j]), guess=fmt(C.GUESS[j]), recovered=fmt(est[j]),
             err_pct=fmt(pct_err(est[j], C.TRUE[j])[()], 3), final_loss=f"{hist[-1, 1]:.3e}", seconds=round(secs, 1))
        for j, n in enumerate(C.NAMES)]
write_csv("cartpole_calibration.csv", rows)
with open(out("cartpole_calibrated.json"), "w") as f:
    json.dump(dict(names=C.NAMES, calibrated=[float(v) for v in est], guess=[float(v) for v in C.GUESS],
                   true=[float(v) for v in C.TRUE]), f, indent=2)
print("wrote results/cartpole_calibrated.json")
