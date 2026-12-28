"""W2: the headline calibrations repeated over 10 noise seeds.

For each system, the clean trajectories are exactly the headline run's (same initial conditions, same known
inputs: make_dataset with the headline seed and noise = 0). Only the measurement noise is redrawn, from
numpy.random.default_rng(seed) for seed = 0..9, with the headline noise levels:
    pendulum   angle noise 0.002 rad                     800 iterations, lr 0.1   (calibrate_pendulum.py)
    contact    height noise 1e-4 m                       W1's stop iteration, lr 0.05 (results/contact_convergence.json)
    cart-pole  cart 0.001 m, pole angle 0.002 rad        600 iterations, lr 0.05  (calibrate_cartpole.py)
The optimizer settings are the library defaults the headline runs used; nothing in sysid/ is changed.

    python experiments/headline_seeds.py [--seeds 10] [--contact-iters N] [--only pendulum,contact,cartpole]

Writes results/headline_seeds.csv (one row per system, parameter and seed) and results/headline_seeds.md.
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import warp as wp
from _util import out, write_csv

from sysid import cartpole as C
from sysid import contact as Ct
from sysid import pendulum as P
from sysid.common import DEV, pct_err

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=10)
ap.add_argument("--contact-iters", type=int, default=None, help="default: W1's stop iteration")
ap.add_argument("--only", default="pendulum,contact,cartpole")
a = ap.parse_args()

if a.contact_iters is None:
    path = out("contact_convergence.json")
    if not os.path.exists(path):
        raise SystemExit("run experiments/contact_convergence.py (W1) first, or pass --contact-iters")
    a.contact_iters = json.load(open(path))["stop_iteration"]
print(f"contact iterations: {a.contact_iters}")


def with_noise(clean, sigma, rng):
    """clean + N(0, sigma) on every entry, in float32 like make_dataset."""
    return (clean + rng.normal(0, sigma, clean.shape)).astype(np.float32)


def headline(file, key="param", filt=None):
    """Single-seed headline errors from the existing results file, for the side-by-side column."""
    rows = list(csv.DictReader(open(out(file))))
    if filt:
        rows = [r for r in rows if all(r[k] == v for k, v in filt.items())]
    return {r[key]: float(r["err_pct"]) for r in rows}


systems = {}
# -- pendulum: rich excitation, 8 trajectories, seed 0 is the headline dataset
pc = P.make_dataset(kind="rich", noise=0.0)


def pend(seed):
    d = dict(pc)
    obs = with_noise(pc["obs_np"], 0.002, np.random.default_rng(seed))
    d.update(obs=wp.array(obs, dtype=float, device=DEV), obs_np=obs)
    est, hist = P.calibrate(d, iters=800, verbose=False)
    return est, hist[-1, 1]


systems["pendulum"] = (pend, P.NAMES, P.TRUE, headline("pendulum_calibration.csv", filt={"excitation": "rich"}))

# -- contact: 3 drops, seed 1 is the headline dataset (its seed only draws noise)
cc = Ct.make_dataset(noise=0.0)


def cont(seed):
    d = dict(cc)
    obs = with_noise(cc["obs_np"], 1e-4, np.random.default_rng(seed))
    d.update(obs=wp.array(obs, dtype=float, device=DEV), obs_np=obs)
    est, hist = Ct.calibrate(d, iters=a.contact_iters, verbose=False)
    return est, hist[-1, 1]


systems["contact"] = (cont, Ct.NAMES, Ct.TRUE, headline("contact_calibration.csv"))

# -- cart-pole: noise on cart position (column 0) and pole angle (column 2) only, as in make_dataset
kc = C.make_dataset(noise=(0.0, 0.0))


def cart(seed):
    rng = np.random.default_rng(seed)
    s = kc["obs_np"].copy()
    s[:, :, 0] += rng.normal(0, 0.001, s[:, :, 0].shape)
    s[:, :, 2] += rng.normal(0, 0.002, s[:, :, 2].shape)
    s = s.astype(np.float32)
    d = dict(kc)
    d.update(obs=wp.array(s, dtype=float, device=DEV), obs_np=s)
    est, hist = C.calibrate(d, verbose=False)
    return est, hist[-1, 1]


systems["cartpole"] = (cart, C.NAMES, C.TRUE, headline("cartpole_calibration.csv"))

rows = []
for name in a.only.split(","):
    fn, names, true, head = systems[name]
    for seed in range(a.seeds):
        t0 = time.time()
        est, loss = fn(seed)
        e = pct_err(est, true)
        for j, p in enumerate(names):
            rows.append(dict(system=name, param=p, seed=seed, true=float(true[j]), recovered=float(est[j]),
                             err_pct=round(float(e[j]), 4), final_loss=f"{loss:.4e}", seconds=round(time.time() - t0, 1)))
        print(f"{name} seed {seed}: " + "  ".join(f"{p} {x:+.3f}%" for p, x in zip(names, e)) + f"  ({time.time() - t0:.0f} s)")
write_csv("headline_seeds.csv", rows)

md = ["# Headline calibrations over noise seeds (W2)", "",
      f"{a.seeds} noise seeds per system; clean trajectories identical to the headline run, only the noise redrawn. "
      f"Contact used {a.contact_iters} iterations (W1). Errors are relative to the true value.", "",
      "| System | Parameter | Headline (single seed) | Mean | Std | Min | Max | Max \\|error\\| | Headline inside min–max? |",
      "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
for name in a.only.split(","):
    _, names, _, head = systems[name]
    for p in names:
        e = np.array([r["err_pct"] for r in rows if r["system"] == name and r["param"] == p])
        h = head.get(p)
        inside = "yes" if h is not None and e.min() <= h <= e.max() else "no"
        md.append(f"| {name} | {p} | {h:+.3f}% | {e.mean():+.3f}% | {e.std(ddof=1):.3f}% | {e.min():+.3f}% | "
                  f"{e.max():+.3f}% | {np.abs(e).max():.3f}% | {inside} |")
open(out("headline_seeds.md"), "w").write("\n".join(md) + "\n")
print("wrote results/headline_seeds.md")
