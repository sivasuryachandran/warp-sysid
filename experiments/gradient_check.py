"""B3: tape gradients vs central finite differences (float64 loss on float32 trajectories), pendulum and contact.

    python experiments/gradient_check.py
"""
import numpy as np
from _util import write_csv

from sysid import contact as Ct
from sysid import pendulum as P


def check(name, mod, data, p0, names, h=1e-3):
    loss, g = mod.loss_and_grad(p0, data)
    rows = []
    for j, pn in enumerate(names):
        e = np.zeros(len(p0), np.float32)
        e[j] = h
        fd = (mod.loss_only(p0 + e, data) - mod.loss_only(p0 - e, data)) / (2 * h)
        rel = abs(g[j] - fd) / max(abs(fd), 1e-12)
        rows.append(dict(system=name, param=f"log {pn}", tape_grad=f"{g[j]:.6e}", finite_diff=f"{fd:.6e}",
                         rel_err=f"{rel:.2e}", finite=bool(np.isfinite(g[j]))))
        print(rows[-1])
    return rows


pdata = P.make_dataset(n=4, T=300)
cdata = Ct.make_dataset(T=1000)
rows = check("pendulum", P, pdata, np.log(np.array([0.9, 0.12, 0.03], np.float32)), P.NAMES)
rows += check("contact", Ct, cdata, np.log(np.array([3500.0, 3.0], np.float32)), Ct.NAMES)
write_csv("gradient_check.csv", rows)
