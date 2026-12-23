"""Explicit Euler, semi-implicit (symplectic) Euler and RK4 for the frictionless pendulum, in float64 Warp
kernels, for validation: energy drift vs time step, period vs the exact elliptic-integral solution.

theta'' = -(g / L) sin(theta). One launch per step, state stored per step like the models, so the same
"one column per time step" layout is exercised.
"""
import numpy as np
import warp as wp
from scipy.special import ellipk

from .common import DEV

METHODS = {"explicit_euler": 0, "semi_implicit_euler": 1, "rk4": 2}


@wp.func
def accel(th: wp.float64, k: wp.float64):
    return -k * wp.sin(th)


@wp.kernel
def integrate_step(theta: wp.array2d(dtype=wp.float64), omega: wp.array2d(dtype=wp.float64),
                   k: wp.float64, dt: wp.float64, method: int, t: int):
    i = wp.tid()
    th = theta[i, t]
    w = omega[i, t]
    half = wp.float64(0.5)
    if method == 0:  # explicit Euler: both updates use the old state
        th_n = th + dt * w
        w_n = w + dt * accel(th, k)
    elif method == 1:  # semi-implicit Euler: velocity first, position uses the new velocity
        w_n = w + dt * accel(th, k)
        th_n = th + dt * w_n
    else:  # classic RK4
        k1t = w
        k1w = accel(th, k)
        k2t = w + half * dt * k1w
        k2w = accel(th + half * dt * k1t, k)
        k3t = w + half * dt * k2w
        k3w = accel(th + half * dt * k2t, k)
        k4t = w + dt * k3w
        k4w = accel(th + dt * k3t, k)
        sixth = dt / wp.float64(6.0)
        th_n = th + sixth * (k1t + wp.float64(2.0) * k2t + wp.float64(2.0) * k3t + k4t)
        w_n = w + sixth * (k1w + wp.float64(2.0) * k2w + wp.float64(2.0) * k3w + k4w)
    theta[i, t + 1] = th_n
    omega[i, t + 1] = w_n


def integrate(method, th0, w0=0.0, dt=1e-3, t_end=20.0, L=0.5, g=9.81):
    """Returns (t, theta, omega) as float64 NumPy arrays for a single trajectory."""
    T = int(round(t_end / dt))
    th = np.zeros((1, T + 1))
    om = np.zeros((1, T + 1))
    th[0, 0], om[0, 0] = th0, w0
    theta = wp.array(th, dtype=wp.float64, device=DEV)
    omega = wp.array(om, dtype=wp.float64, device=DEV)
    code = METHODS[method]
    for t in range(T):
        wp.launch(integrate_step, dim=1, inputs=[theta, omega, g / L, dt, code, t], device=DEV)
    return np.arange(T + 1) * dt, theta.numpy()[0], omega.numpy()[0]


def energy_per_mass(theta, omega, L=0.5, g=9.81):
    return 0.5 * L * L * omega ** 2 + g * L * (1 - np.cos(theta))


def max_rel_energy_error(theta, omega, L=0.5, g=9.81):
    E = energy_per_mass(theta, omega, L, g)
    return float(np.abs(E - E[0]).max() / E[0])


def exact_period(th0, L=0.5, g=9.81):
    """T = 4 sqrt(L/g) K(sin^2(th0/2)), SciPy's ellipk takes the parameter m = k^2."""
    return 4 * np.sqrt(L / g) * ellipk(np.sin(th0 / 2) ** 2)


def small_angle_period(L=0.5, g=9.81):
    return 2 * np.pi * np.sqrt(L / g)


def measured_period(t, omega):
    """Mean spacing of upward zero crossings of omega, with linear interpolation inside the step."""
    idx = np.where((omega[:-1] < 0) & (omega[1:] >= 0))[0]
    tc = t[idx] + (t[idx + 1] - t[idx]) * (-omega[idx]) / (omega[idx + 1] - omega[idx])
    return float(np.diff(tc).mean())
