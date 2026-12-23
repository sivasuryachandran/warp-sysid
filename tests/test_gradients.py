"""Tape gradients vs central finite differences, and NaN/Inf guards."""
import numpy as np
import pytest
import warp as wp

from sysid import cartpole as C
from sysid import contact as Ct
from sysid import pendulum as P
from sysid.common import DEV

TOL = 2e-2  # float32 kernels and finite-difference truncation/rounding: don't expect 1e-6


def fd_check(mod, data, p0, h=1e-3):
    _, g = mod.loss_and_grad(p0, data)
    assert np.all(np.isfinite(g)), f"non-finite gradient {g}"
    for j in range(len(p0)):
        e = np.zeros(len(p0), np.float32)
        e[j] = h
        fd = (mod.loss_only(p0 + e, data) - mod.loss_only(p0 - e, data)) / (2 * h)
        assert abs(g[j] - fd) / max(abs(fd), 1e-12) < TOL, f"param {j}: tape {g[j]:.4e} vs fd {fd:.4e}"


def test_pendulum_gradient_matches_finite_differences():
    data = P.make_dataset(n=4, T=300)
    fd_check(P, data, np.log(np.array([0.9, 0.12, 0.03], np.float32)))


def test_contact_gradient_matches_finite_differences():
    data = Ct.make_dataset(T=1000)
    fd_check(Ct, data, np.log(np.array([3500.0, 3.0], np.float32)))


def test_naive_sigmoid_gives_nan_gradient():
    """Regression test for the bug in the README: 1/(1+exp(-y)) at y = -beta*z = -800 overflows exp to inf, and
    the backward pass computes 0 * inf = NaN. The stable form above must stay finite on the same inputs."""
    data = Ct.make_dataset(T=200)
    p = np.log(Ct.GUESS)
    _, g_naive = Ct.loss_and_grad(p, data, naive=True)
    _, g_stable = Ct.loss_and_grad(p, data, naive=False)
    assert not np.all(np.isfinite(g_naive))
    assert np.all(np.isfinite(g_stable))


def test_cartpole_calibration_gradient():
    data = C.make_dataset(n=3, T=100)
    p0 = np.log(np.array([1.2, 0.08, 0.6, 0.15], np.float32))
    _, g = C.loss_and_grad(p0, data)
    assert np.all(np.isfinite(g))
    for j in range(4):
        e = np.zeros(4, np.float32)
        e[j] = 1e-3

        def L(p):
            s = C.simulate_open_loop(wp.array(p, dtype=float, device=DEV), data["s0"], data["force"], data["dt"]).numpy()
            d = (s - data["obs_np"]).astype(np.float64)
            return float((d[:, :, 0] ** 2 + d[:, :, 2] ** 2).mean())

        fd = (L(p0 + e) - L(p0 - e)) / 2e-3
        assert abs(g[j] - fd) / max(abs(fd), 1e-12) < TOL


def test_controller_gradient():
    rng = np.random.default_rng(0)
    s0 = C.random_starts(rng, 8)
    K = np.array([-1.0, -1.0, -20.0, -3.0], np.float32)
    _, g, _ = C.rollout(K, C.TRUE, s0, T=100, grad=True)
    assert np.all(np.isfinite(g))
    for j in range(4):
        e = np.zeros(4, np.float32)
        e[j] = 1e-2
        fd = (C.rollout(K + e, C.TRUE, s0, T=100)[0] - C.rollout(K - e, C.TRUE, s0, T=100)[0]) / 2e-2
        assert g[j] == pytest.approx(fd, rel=TOL, abs=1e-6)
