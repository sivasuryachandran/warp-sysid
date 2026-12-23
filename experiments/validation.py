"""B3: simulator validation. Energy drift for 3 integrators across time steps, energy vs time, and the
large-angle period against the exact elliptic-integral solution.

    python experiments/validation.py
"""
import numpy as np
from _util import out, write_csv

import matplotlib.pyplot as plt
from sysid import integrators as I

TH0 = 1.0
DTS = [0.01, 0.005, 0.002, 0.001]
LABELS = {"explicit_euler": "explicit Euler", "semi_implicit_euler": "semi-implicit Euler", "rk4": "RK4"}

rows = []
for dt in DTS:
    r = dict(dt=dt)
    for m in I.METHODS:
        _, th, w = I.integrate(m, TH0, dt=dt, t_end=20.0)
        r[m] = f"{I.max_rel_energy_error(th, w):.2e}"
    rows.append(r)
    print(r)
write_csv("energy_drift.csv", rows)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for m in I.METHODS:
    errs = [float(r[m]) for r in rows]
    slope = np.polyfit(np.log(DTS), np.log(errs), 1)[0]
    axes[0].loglog(DTS, errs, "o-", label=f"{LABELS[m]} (slope {slope:.2f})")
axes[0].set_xlabel("time step dt [s]")
axes[0].set_ylabel("max |E - E0| / E0 over 20 s")
axes[0].set_title(f"Energy error vs time step, frictionless pendulum, theta0 = {TH0} rad")
axes[0].grid(True, which="both", alpha=0.3)
axes[0].legend()
for m in I.METHODS:
    t, th, w = I.integrate(m, TH0, dt=0.005, t_end=20.0)
    E = I.energy_per_mass(th, w)
    axes[1].plot(t, E / E[0] - 1, label=LABELS[m], lw=1)
axes[1].set_yscale("symlog", linthresh=1e-4)
axes[1].set_xlabel("t [s]")
axes[1].set_ylabel("E(t)/E0 - 1")
axes[1].set_title("Energy vs time at dt = 5 ms: growth / bounded band / ~constant")
axes[1].legend()
fig.tight_layout()
fig.savefig(out("energy_drift.png"), dpi=150)
print("wrote results/energy_drift.png")

exact, small = I.exact_period(TH0), I.small_angle_period()
prows = [dict(method="exact (elliptic K)", dt="", period_s=f"{exact:.7f}", rel_err_vs_exact="0"),
         dict(method="small-angle 2*pi*sqrt(L/g)", dt="", period_s=f"{small:.7f}",
              rel_err_vs_exact=f"{small / exact - 1:.2e}")]
for m, dt in (("rk4", 5e-4), ("rk4", 1e-3), ("semi_implicit_euler", 1e-3), ("explicit_euler", 1e-3)):
    t, th, w = I.integrate(m, TH0, dt=dt, t_end=10.0)
    p = I.measured_period(t, w)
    prows.append(dict(method=LABELS[m], dt=dt, period_s=f"{p:.7f}", rel_err_vs_exact=f"{p / exact - 1:.2e}"))
write_csv("period_check.csv", prows)
for r in prows:
    print(r)
