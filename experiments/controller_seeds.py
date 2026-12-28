"""W4: does "controllers designed on the uncalibrated model did better" survive new random draws?

controller_sensitivity.py made the comparison once, with numpy seeds 0 (training and test starts) and 1
(parameter-error draws). This repeats it for 10 seeds. Seed s draws new training starts (64), new held-out test
starts (200) and new ±50% parameter-error draws (10). Everything else is identical: the calibrated parameters
from results/cartpole_calibrated.json, the uncalibrated guess C.GUESS, train_controller's defaults (200 Adam
steps, lr 0.2), LQR with the default Q and R, a 10 N force limit and the same success test.

    python experiments/controller_seeds.py [--seeds 10]

Writes results/controller_seeds.csv (one row per seed and controller) and results/controller_seeds.md.
"""
import argparse
import json
import time

import numpy as np
from _util import out, write_csv

from sysid import cartpole as C

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=10)
ap.add_argument("--draws", type=int, default=10)
a = ap.parse_args()

calibrated = np.array(json.load(open(out("cartpole_calibrated.json")))["calibrated"], np.float32)
rows = []
for seed in range(a.seeds):
    t0 = time.time()
    rng = np.random.default_rng(1000 + seed)  # offset so no seed reuses the original run's streams (0 and 1)
    s0 = C.random_starts(rng, 64)
    test = C.random_starts(rng, 200)
    draws = [np.maximum(C.TRUE * (1 + 0.5 * rng.uniform(-1, 1, 4)), 0.01 * C.TRUE).astype(np.float32)
             for _ in range(a.draws)]
    controllers = {"trained_calibrated": C.train_controller(calibrated, s0, verbose=False)[0],
                   "trained_uncalibrated": C.train_controller(C.GUESS, s0, verbose=False)[0],
                   "lqr_calibrated": C.lqr_gains(calibrated), "lqr_uncalibrated": C.lqr_gains(C.GUESS)}
    for name, K in controllers.items():
        exact = C.success_rate(K, C.TRUE, test)
        at50 = [C.success_rate(K, phys, test) for phys in draws]
        rows.append(dict(seed=seed, controller=name, success_exact_pct=round(100 * exact, 2),
                         success_pm50_mean_pct=round(100 * float(np.mean(at50)), 2),
                         success_pm50_worst_pct=round(100 * float(np.min(at50)), 2)))
    print(f"seed {seed}: " + "  ".join(f"{r['controller']} {r['success_exact_pct']:.1f}/{r['success_pm50_mean_pct']:.1f}"
                                       for r in rows[-4:]) + f"  ({time.time() - t0:.0f} s)")
write_csv("controller_seeds.csv", rows)

md = ["# Calibrated vs uncalibrated controllers over seeds (W4)", "",
      f"{a.seeds} seeds; each draws new training starts, test starts and ±50% parameter errors ({a.draws} draws). "
      "Success = balanced (|θ| < 0.21 rad) and on the track (|x| < 2.4 m) for 5 s, on 200 held-out starts.", "",
      "| Controller | Exact model: mean ± std | min – max | ±50% error, mean of draws: mean ± std | min – max | ±50%, worst draw: mean |",
      "| --- | ---: | ---: | ---: | ---: | ---: |"]
for name in ("trained_calibrated", "trained_uncalibrated", "lqr_calibrated", "lqr_uncalibrated"):
    ex = np.array([r["success_exact_pct"] for r in rows if r["controller"] == name])
    m50 = np.array([r["success_pm50_mean_pct"] for r in rows if r["controller"] == name])
    w50 = np.array([r["success_pm50_worst_pct"] for r in rows if r["controller"] == name])
    md.append(f"| {name} | {ex.mean():.1f} ± {ex.std(ddof=1):.1f}% | {ex.min():.1f} – {ex.max():.1f}% | "
              f"{m50.mean():.1f} ± {m50.std(ddof=1):.1f}% | {m50.min():.1f} – {m50.max():.1f}% | {w50.mean():.1f}% |")
md += ["", "Per seed: does the uncalibrated design do at least as well as the calibrated one?", ""]
for kind in ("trained", "lqr"):
    for col, label in (("success_exact_pct", "exact model"), ("success_pm50_mean_pct", "±50% error")):
        c = np.array([r[col] for r in rows if r["controller"] == f"{kind}_calibrated"])
        u = np.array([r[col] for r in rows if r["controller"] == f"{kind}_uncalibrated"])
        md.append(f"- {kind}, {label}: uncalibrated ≥ calibrated in {int((u >= c).sum())} of {len(c)} seeds; "
                  f"mean difference {np.mean(u - c):+.1f} points.")
md += ["", "The original single run (controller_sensitivity.py): trained 97.5% (calibrated) vs 100% (uncalibrated) on "
       "the exact model; 91.2% vs 99.6% mean at ±50%."]
open(out("controller_seeds.md"), "w").write("\n".join(md) + "\n")
print("wrote results/controller_seeds.md")
