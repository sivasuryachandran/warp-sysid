"""Equilibria and cross-checks of the model kernels."""
import numpy as np
import pytest
import warp as wp

from sysid import cartpole as C
from sysid import contact as Ct
from sysid.common import DEV


def test_cartpole_upright_at_rest_stays_exactly():
    """Any sign error in the dynamics or policy would push the state off the equilibrium."""
    s0 = np.zeros((1, 4), np.float32)
    _, _, st = C.rollout(np.array([-3.0, -4.0, -36.0, -7.0], np.float32), C.TRUE, s0, T=250)
    assert np.all(st == 0.0)


def test_cartpole_small_tilt_falls_the_right_way_without_control():
    s0 = np.array([[0.0, 0.0, 0.01, 0.0]], np.float32)
    _, _, st = C.rollout(np.zeros(4, np.float32), C.TRUE, s0, T=50)
    assert st[0, -1, 2] > 0.01        # pole falls further in the direction it leans
    assert st[0, -1, 0] < 0.0         # reaction pushes the cart the other way


def test_cartpole_kernel_matches_numpy_dynamics():
    rng = np.random.default_rng(0)
    s0 = rng.uniform(-1, 1, (16, 4)).astype(np.float32)
    dt = 0.01
    _, _, st = C.rollout(np.zeros(4, np.float32), C.TRUE, s0, T=1, dt=dt)
    for i in range(16):
        d = C.dynamics_np(s0[i].astype(np.float64), 0.0, C.TRUE)
        xd_n = s0[i, 1] + dt * d[1]
        thd_n = s0[i, 3] + dt * d[3]
        np.testing.assert_allclose(st[i, 1], [s0[i, 0] + dt * xd_n, xd_n, s0[i, 2] + dt * thd_n, thd_n], rtol=1e-5, atol=1e-6)


def test_lqr_stabilizes_linearization():
    K = C.lqr_gains(C.TRUE)
    rng = np.random.default_rng(1)
    s0 = (0.2 * rng.uniform(-1, 1, (32, 4)) * [1, 1, 0.3, 1]).astype(np.float32)
    _, _, st = C.rollout(K, C.TRUE, s0, fmax=1000.0)
    assert np.abs(st[:, -1]).max() < 1e-2


def test_ball_resting_on_ground_settles_at_force_balance():
    T = 8000  # 4 s at 0.5 ms
    z, v = Ct.simulate(wp.array(np.log(Ct.TRUE), dtype=float, device=DEV), np.zeros(1, np.float32), T)
    zf = float(z.numpy()[0, -1])
    pen = Ct.softplus_np(-Ct.BETA * zf) / Ct.BETA
    assert abs(float(v.numpy()[0, -1])) < 1e-4
    assert Ct.TRUE[0] * pen == pytest.approx(Ct.MASS * 9.81, rel=1e-3)
