"""Energy behavior of each integrator, and friction only removing energy."""
import numpy as np
import warp as wp

from sysid import integrators as I
from sysid import pendulum as P
from sysid.common import DEV


def test_semi_implicit_energy_bounded_no_trend():
    t, th, w = I.integrate("semi_implicit_euler", 1.0, dt=2e-3, t_end=20.0)
    E = I.energy_per_mass(th, w)
    rel = (E - E[0]) / E[0]
    assert np.abs(rel).max() < 1e-2
    n = len(rel) // 4  # no upward trend: mean error in the last quarter ~ the first quarter
    assert abs(rel[-n:].mean() - rel[:n].mean()) < 1e-3


def test_explicit_euler_gains_energy_first_order():
    e1 = I.max_rel_energy_error(*I.integrate("explicit_euler", 1.0, dt=2e-3, t_end=20.0)[1:])
    e2 = I.max_rel_energy_error(*I.integrate("explicit_euler", 1.0, dt=1e-3, t_end=20.0)[1:])
    _, th, w = I.integrate("explicit_euler", 1.0, dt=2e-3, t_end=20.0)
    assert I.energy_per_mass(th[-1], w[-1]) > I.energy_per_mass(th[0], w[0])  # energy grows
    assert 1.6 < e1 / e2 < 2.6  # halving dt roughly halves the error


def test_rk4_fourth_order():
    e1 = I.max_rel_energy_error(*I.integrate("rk4", 1.0, dt=4e-3, t_end=5.0)[1:])
    e2 = I.max_rel_energy_error(*I.integrate("rk4", 1.0, dt=2e-3, t_end=5.0)[1:])
    assert np.log2(e1 / e2) > 3.5


def test_friction_only_removes_energy():
    """With u = 0 and b, tau_c > 0, the energy at successive turning points (omega = 0, where E is all
    potential and the integrator's oscillating error vanishes) strictly decreases, and E never exceeds E0."""
    T, dt = 5000, 1e-3
    logp = wp.array(np.log(P.TRUE), dtype=float, device=DEV)
    u = wp.zeros((2, T), dtype=float, device=DEV)
    theta, omega = P.simulate(logp, np.array([1.0, -2.0], np.float32), np.zeros(2, np.float32), u, dt=dt)
    th, w = theta.numpy().astype(np.float64), omega.numpy().astype(np.float64)
    E = P.energy(th, w, P.TRUE[0])
    for i in range(2):
        turns = np.where(np.sign(w[i, 1:]) != np.sign(w[i, :-1]))[0] + 1
        assert len(turns) >= 4
        assert np.all(np.diff(E[i, turns]) < 0)
        assert E[i].max() <= E[i, 0] * (1 + 1e-6)
