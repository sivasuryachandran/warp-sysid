"""B4: train a linear balance controller by differentiating through the calibrated Warp cart-pole, then measure
how its success rate degrades when the real system's parameters differ from the model.

Also: an LQR baseline on the same model, a controller trained on the uncalibrated guess, one-parameter-at-a-time
sensitivity, and a check of what the failures at 0% error are.

    python experiments/calibrate_cartpole.py      # first, writes results/cartpole_calibrated.json
    python experiments/controller_sensitivity.py
"""
import json
import os
import time

import numpy as np
import warp as wp
from _util import out, write_csv

import matplotlib.pyplot as plt
from sysid import cartpole as C
from sysid.common import DEV

LEVELS = [0.0, 0.1, 0.25, 0.5, 1.0]
DRAWS = 10
FACTORS = [0.5, 0.67, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0]

t_start = time.time()
cal_path = out("cartpole_calibrated.json")
if os.path.exists(cal_path):
    calibrated = np.array(json.load(open(cal_path))["calibrated"], np.float32)
    print(f"calibrated params from results/cartpole_calibrated.json: {np.round(calibrated, 4)}")
else:
    print("no calibration found, calibrating now")
    calibrated, _ = C.calibrate(C.make_dataset(), verbose=False)

rng = np.random.default_rng(0)
s0 = C.random_starts(rng, 64)        # training starts
test = C.random_starts(rng, 200)     # held-out evaluation starts

print("== training on calibrated model")
K_cal, hist = C.train_controller(calibrated, s0)
print("== training on uncalibrated guess")
K_unc, _ = C.train_controller(C.GUESS, s0, verbose=False)
controllers = {"trained_calibrated": K_cal, "trained_uncalibrated": K_unc,
               "lqr_calibrated": C.lqr_gains(calibrated), "lqr_uncalibrated": C.lqr_gains(C.GUESS)}
for k, v in controllers.items():
    print(f"{k:22s} K = {np.round(v, 2)}  success on true system: {C.success_rate(v, C.TRUE, test) * 100:.1f}%")
with open(out("controller_gains.json"), "w") as f:
    json.dump({k: [float(x) for x in v] for k, v in controllers.items()}, f, indent=2)

# ---- where calibration shows up directly: predicting the true system's open-loop response
held_out = C.make_dataset(seed=11, noise=(0.0, 0.0))
pred = []
for name, phys in (("calibrated", calibrated), ("uncalibrated_guess", C.GUESS)):
    s = C.simulate_open_loop(wp.array(np.log(phys), dtype=float, device=DEV), held_out["s0"], held_out["force"],
                             held_out["dt"]).numpy()
    err = s - held_out["obs_np"]
    pred.append(dict(model=name, rms_theta_err_rad=f"{np.sqrt((err[:, :, 2] ** 2).mean()):.2e}",
                     rms_x_err_m=f"{np.sqrt((err[:, :, 0] ** 2).mean()):.2e}",
                     max_theta_err_rad=f"{np.abs(err[:, :, 2]).max():.2e}"))
    print(pred[-1])
write_csv("cartpole_prediction_error.csv", pred)

# ---- success vs uniform parameter error (same random draws for every controller)
draw_rng = np.random.default_rng(1)
draws = {lvl: [np.maximum(C.TRUE * (1 + lvl * draw_rng.uniform(-1, 1, 4)), 0.01 * C.TRUE).astype(np.float32)
               for _ in range(DRAWS)] for lvl in LEVELS}
rows = []
for name, K in controllers.items():
    for lvl in LEVELS:
        rates = [C.success_rate(K, phys, test) for phys in draws[lvl]]
        rows.append(dict(controller=name, param_error_pct=int(lvl * 100), mean_success_pct=f"{np.mean(rates) * 100:.1f}",
                         worst_pct=f"{np.min(rates) * 100:.1f}", best_pct=f"{np.max(rates) * 100:.1f}"))
        print(rows[-1])
write_csv("controller_sensitivity.csv", rows)

# ---- one parameter at a time
prow = []
for j, pname in enumerate(C.NAMES):
    for fct in FACTORS:
        phys = C.TRUE.copy()
        phys[j] *= fct
        prow.append(dict(param=pname, factor=fct, success_pct=f"{C.success_rate(K_cal, phys, test) * 100:.1f}"))
write_csv("controller_per_param.csv", prow)

# ---- what are the failures at 0% error?
diag = {}
for name, K in controllers.items():
    _, _, st = C.rollout(K, C.TRUE, test)
    fail = ~C.success_mask(st)
    fixed = 0
    if fail.any():
        _, _, st2 = C.rollout(K, C.TRUE, test[fail], fmax=50.0)
        fixed = int(C.success_mask(st2).sum())
    diag[name] = dict(failures_on_true_system=int(fail.sum()), recovered_with_fmax_50N=fixed,
                      theta_limit_failures=int((np.abs(st[:, :, 2]).max(1) >= 0.21).sum()),
                      track_limit_failures=int((np.abs(st[:, :, 0]).max(1) >= 2.4).sum()),
                      failing_starts=np.round(test[fail], 3).tolist())
    print(f"{name}: {int(fail.sum())}/200 fail on the true system; {fixed} recover with a 50 N force limit")
json.dump(diag, open(out("controller_failures.json"), "w"), indent=2)

# ---- plots
fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
x = [int(l * 100) for l in LEVELS]
for i, name in enumerate(controllers):
    r = [row for row in rows if row["controller"] == name]
    mean = [float(v["mean_success_pct"]) for v in r]
    lo = [float(v["worst_pct"]) for v in r]
    hi = [float(v["best_pct"]) for v in r]
    lqr = name.startswith("lqr")
    axes[0].plot(x, mean, "o--" if lqr else "o-", color=f"C{i}", label=name.replace("_", " "))
    if not lqr:  # worst-to-best band for the trained controllers only, to keep the plot readable
        axes[0].fill_between(x, lo, hi, color=f"C{i}", alpha=0.15)
axes[0].set_xlabel("parameter error, each parameter uniform in ±e [%]")
axes[0].set_ylabel("episodes balanced for 5 s [%]")
axes[0].set_title(f"Success vs parameter error (band: worst-best of {DRAWS} draws, 200 starts)")
axes[0].legend()
axes[0].grid(alpha=0.3)
for j, pname in enumerate(C.NAMES):
    r = [row for row in prow if row["param"] == pname]
    axes[1].plot([v["factor"] for v in r], [float(v["success_pct"]) for v in r], "o-", label=pname)
axes[1].set_xscale("log")
axes[1].set_xticks(FACTORS)
axes[1].set_xticklabels([str(f) for f in FACTORS])
axes[1].xaxis.set_minor_formatter(plt.NullFormatter())
axes[1].set_xlabel("true parameter / model parameter")
axes[1].set_ylabel("success [%]")
axes[1].set_title("One parameter at a time (trained on calibrated model)")
axes[1].legend()
axes[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(out("controller_sensitivity.png"), dpi=150)
print(f"wrote results/controller_sensitivity.png ({time.time() - t_start:.1f} s)")
