"""Simulator vs exact solutions."""
import numpy as np
import pytest
import warp as wp

from sysid import integrators as I
from sysid import pendulum as P
from sysid.common import DEV

L, G = 0.5, 9.81


def test_small_angle_matches_harmonic_solution_rk4():
    th0 = 0.01
    t, th, _ = I.integrate("rk4", th0, dt=1e-3, t_end=2.0)
    exact = th0 * np.cos(np.sqrt(G / L) * t)
    assert np.abs(th - exact).max() < 1e-3 * th0


def test_small_angle_semi_implicit_within_its_known_band():
    # symplectic Euler's angle oscillates around the true orbit with relative amplitude ~ omega*dt/2
    th0, dt = 0.01, 1e-3
    t, th, _ = I.integrate("semi_implicit_euler", th0, dt=dt, t_end=2.0)
    exact = th0 * np.cos(np.sqrt(G / L) * t)
    assert np.abs(th - exact).max() < np.sqrt(G / L) * dt * th0


@pytest.mark.parametrize("method,tol", [("semi_implicit_euler", 1e-4), ("rk4", 1e-8)])
def test_large_angle_period_vs_elliptic_integral(method, tol):
    th0 = 1.0
    t, _, w = I.integrate(method, th0, dt=1e-3, t_end=10.0)
    exact = I.exact_period(th0)
    assert abs(I.measured_period(t, w) / exact - 1) < tol
    # and the small-angle formula is measurably wrong at 1 rad (6%)
    assert abs(I.small_angle_period() / exact - 1) > 0.05


def test_exact_period_value():
    assert I.exact_period(1.0) == pytest.approx(1.512599, abs=1e-6)


def test_float32_model_kernel_matches_float64_integrator():
    """The calibration model (float32, with friction set to ~0 and no torque) follows the validated integrator."""
    th0, dt, T = 1.0, 1e-3, 2000
    logp = wp.array(np.log(np.array([1.0, 1e-12, 1e-12], np.float32)), dtype=float, device=DEV)
    u = wp.zeros((1, T), dtype=float, device=DEV)
    theta, _ = P.simulate(logp, np.array([th0], np.float32), np.zeros(1, np.float32), u, dt=dt)
    _, th64, _ = I.integrate("semi_implicit_euler", th0, dt=dt, t_end=T * dt)
    assert np.abs(theta.numpy()[0] - th64).max() < 1e-4
