"""Cart-pole (Barto, Sutton & Anderson 1983) with cart friction: calibration, controller training, sensitivity.

theta = 0 is upright, l is the half-length of the pole, b_c is viscous cart friction. Semi-implicit Euler.
State layout s[i, t, :] = [x, x', theta, theta'] with shape [n, T+1, 4]; step t writes t+1 only.
"""
import numpy as np
import scipy.linalg
import warp as wp

from .common import DEV, Adam

TRUE = np.array([1.0, 0.1, 0.5, 0.1], np.float32)     # m_cart [kg], m_pole [kg], l (half length) [m], b_c [N s/m]
GUESS = np.array([1.5, 0.05, 0.8, 0.3], np.float32)   # "uncalibrated" defaults: 1.5x, 0.5x, 1.6x, 3x
NAMES = ["m_cart", "m_pole", "l", "b_c"]
G = 9.81


@wp.func
def cartpole_accel(xd: float, th: float, thd: float, F: float, mc: float, mp: float, l: float, bc: float):
    sn = wp.sin(th)
    cs = wp.cos(th)
    M = mc + mp
    temp = (F - bc * xd + mp * l * thd * thd * sn) / M
    thdd = (9.81 * sn - cs * temp) / (l * (4.0 / 3.0 - mp * cs * cs / M))
    xdd = temp - mp * l * thdd * cs / M
    return wp.vec2(xdd, thdd)


@wp.kernel
def cartpole_step(s: wp.array3d(dtype=float), K: wp.array(dtype=float), phys: wp.array(dtype=float),
                  cost: wp.array(dtype=float), dt: float, fmax: float, t: int, wcost: float):
    """Closed loop: F = fmax * tanh(-(K . s) / fmax), a linear policy with a smooth actuator limit."""
    i = wp.tid()
    x = s[i, t, 0]
    xd = s[i, t, 1]
    th = s[i, t, 2]
    thd = s[i, t, 3]
    raw = -(K[0] * x + K[1] * xd + K[2] * th + K[3] * thd)
    F = fmax * wp.tanh(raw / fmax)
    a = cartpole_accel(xd, th, thd, F, phys[0], phys[1], phys[2], phys[3])
    xd_n = xd + dt * a[0]
    thd_n = thd + dt * a[1]
    s[i, t + 1, 0] = x + dt * xd_n
    s[i, t + 1, 1] = xd_n
    s[i, t + 1, 2] = th + dt * thd_n
    s[i, t + 1, 3] = thd_n
    c = x * x + 10.0 * th * th + 0.1 * xd * xd + 0.1 * thd * thd + 0.001 * F * F
    wp.atomic_add(cost, 0, wcost * c)  # running cost for training


@wp.kernel
def cartpole_force_step(s: wp.array3d(dtype=float), force: wp.array2d(dtype=float), logp: wp.array(dtype=float),
                        dt: float, t: int):
    """Open loop with a known applied force, log-parameters: used for calibration."""
    i = wp.tid()
    x = s[i, t, 0]
    xd = s[i, t, 1]
    th = s[i, t, 2]
    thd = s[i, t, 3]
    a = cartpole_accel(xd, th, thd, force[i, t], wp.exp(logp[0]), wp.exp(logp[1]), wp.exp(logp[2]), wp.exp(logp[3]))
    xd_n = xd + dt * a[0]
    thd_n = thd + dt * a[1]
    s[i, t + 1, 0] = x + dt * xd_n
    s[i, t + 1, 1] = xd_n
    s[i, t + 1, 2] = th + dt * thd_n
    s[i, t + 1, 3] = thd_n


@wp.kernel
def state_mse(s: wp.array3d(dtype=float), obs: wp.array3d(dtype=float), loss: wp.array(dtype=float), scale: float):
    """Loss on measured cart position and pole angle only (what encoders give you)."""
    i, t = wp.tid()
    dx = s[i, t, 0] - obs[i, t, 0]
    dth = s[i, t, 2] - obs[i, t, 2]
    wp.atomic_add(loss, 0, scale * (dx * dx + dth * dth))


# ------------------------------------------------------------------ controller
def rollout(K_np, phys_np, s0, T=250, dt=0.02, fmax=10.0, grad=False):
    """Returns (cost, dcost/dK or None, states [n, T+1, 4])."""
    n = s0.shape[0]
    S = np.zeros((n, T + 1, 4), np.float32)
    S[:, 0] = s0
    s = wp.array(S, dtype=float, device=DEV, requires_grad=grad)
    K = wp.array(np.asarray(K_np, np.float32), dtype=float, device=DEV, requires_grad=grad)
    phys = wp.array(np.asarray(phys_np, np.float32), dtype=float, device=DEV)
    cost = wp.zeros(1, dtype=float, device=DEV, requires_grad=grad)
    if grad:
        tape = wp.Tape()
        with tape:
            for t in range(T):
                wp.launch(cartpole_step, dim=n, inputs=[s, K, phys, cost, dt, fmax, t, 1.0 / (n * T)], device=DEV)
        tape.backward(loss=cost)
        return float(cost.numpy()[0]), K.grad.numpy().astype(np.float64), s.numpy()
    for t in range(T):
        wp.launch(cartpole_step, dim=n, inputs=[s, K, phys, cost, dt, fmax, t, 1.0 / (n * T)], device=DEV)
    return float(cost.numpy()[0]), None, s.numpy()


def random_starts(rng, n):
    return rng.uniform([-0.5, -0.5, -0.15, -0.5], [0.5, 0.5, 0.15, 0.5], (n, 4)).astype(np.float32)


def success_mask(states, th_max=0.21, x_max=2.4):
    """Balanced (|theta| < 12 deg) and on the track (|x| < 2.4 m) for the whole episode."""
    return (np.abs(states[:, :, 2]).max(1) < th_max) & (np.abs(states[:, :, 0]).max(1) < x_max)


def train_controller(phys, s0, K0=(-1.0, -1.0, -20.0, -3.0), iters=200, lr=0.2, verbose=True):
    """Gradient descent on linear-policy gains, backpropagating the running cost through the rollout."""
    opt = Adam(np.asarray(K0, np.float32), lr)
    hist = []
    for it in range(1, iters + 1):
        c, g, _ = rollout(opt.p, phys, s0, grad=True)
        hist.append([it, c, *opt.p])
        opt.step(g)
        if verbose and (it == 1 or it % 50 == 0):
            print(f"it {it:4d} cost {c:.4f}  K={np.round(opt.p, 2)}")
    return opt.p.copy(), np.array(hist)


def success_rate(K, phys, starts, fmax=10.0):
    _, _, st = rollout(K, phys, starts, fmax=fmax)
    return float(success_mask(st).mean())


# ------------------------------------------------------------------ LQR baseline
def dynamics_np(s, F, phys):
    mc, mp, l, bc = [float(v) for v in phys]
    x, xd, th, thd = s
    sn, cs, M = np.sin(th), np.cos(th), mc + mp
    temp = (F - bc * xd + mp * l * thd * thd * sn) / M
    thdd = (G * sn - cs * temp) / (l * (4 / 3 - mp * cs * cs / M))
    xdd = temp - mp * l * thdd * cs / M
    return np.array([xd, xdd, thd, thdd])


def lqr_gains(phys, Q=(1.0, 0.1, 10.0, 0.1), R=0.001):
    """Continuous-time LQR on the upright linearization, same weights as the training cost. F = -K s."""
    eps = 1e-6
    A = np.zeros((4, 4))
    for j in range(4):
        e = np.zeros(4)
        e[j] = eps
        A[:, j] = (dynamics_np(e, 0.0, phys) - dynamics_np(-e, 0.0, phys)) / (2 * eps)
    B = ((dynamics_np(np.zeros(4), eps, phys) - dynamics_np(np.zeros(4), -eps, phys)) / (2 * eps))[:, None]
    P = scipy.linalg.solve_continuous_are(A, B, np.diag(Q), np.array([[R]]))
    return (B.T @ P / R).ravel().astype(np.float32)


# ------------------------------------------------------------------ calibration
def force_signals(rng, n, T, dt, amp=4.0):
    """Known excitation forces: a sum of 3 random sinusoids per trajectory (no controller)."""
    t = np.arange(T) * dt
    F = np.zeros((n, T))
    for i in range(n):
        for _ in range(3):
            F[i] += amp / 3 * rng.uniform(0.3, 1.0) * np.sin(2 * np.pi * rng.uniform(0.2, 2.0) * t + rng.uniform(0, 6.28))
    return F.astype(np.float32)


def simulate_open_loop(logp, s0, force, dt):
    n, T = force.shape
    S = np.zeros((n, T + 1, 4), np.float32)
    S[:, 0] = s0
    s = wp.array(S, dtype=float, device=DEV, requires_grad=True)
    for t in range(T):
        wp.launch(cartpole_force_step, dim=n, inputs=[s, force, logp, dt, t], device=DEV)
    return s


def make_dataset(n=8, T=200, dt=0.01, noise=(0.001, 0.002), seed=3, true=TRUE):
    """Pole starts hanging down (theta ~ pi) and is shaken by known forces: a stable, rich, non-chaotic regime."""
    rng = np.random.default_rng(seed)
    s0 = np.zeros((n, 4), np.float32)
    s0[:, 2] = np.pi + rng.uniform(-0.5, 0.5, n)
    force = force_signals(rng, n, T, dt)
    force_wp = wp.array(force, dtype=float, device=DEV)
    s = simulate_open_loop(wp.array(np.log(true), dtype=float, device=DEV), s0, force_wp, dt).numpy()
    s[:, :, 0] += rng.normal(0, noise[0], s[:, :, 0].shape)
    s[:, :, 2] += rng.normal(0, noise[1], s[:, :, 2].shape)
    return dict(obs=wp.array(s, dtype=float, device=DEV), obs_np=s, s0=s0, force=force_wp, dt=dt, n=n, T=T)


def loss_and_grad(p, data):
    logp = wp.array(np.asarray(p, np.float32), dtype=float, device=DEV, requires_grad=True)
    loss = wp.zeros(1, dtype=float, device=DEV, requires_grad=True)
    tape = wp.Tape()
    with tape:
        s = simulate_open_loop(logp, data["s0"], data["force"], data["dt"])
        n, T1 = s.shape[0], s.shape[1]
        wp.launch(state_mse, dim=(n, T1), inputs=[s, data["obs"], loss, 1.0 / (n * T1)], device=DEV)
    tape.backward(loss=loss)
    return float(loss.numpy()[0]), logp.grad.numpy().astype(np.float64)


def calibrate(data, guess=GUESS, iters=600, lr=0.05, log_every=100, verbose=True):
    opt = Adam(np.log(guess), lr)
    hist = []
    for it in range(1, iters + 1):
        loss, g = loss_and_grad(opt.p, data)
        hist.append([it, loss, *np.exp(opt.p)])
        opt.step(g)
        if verbose and (it == 1 or it % log_every == 0):
            print(f"it {it:4d} loss {loss:.3e}  " + " ".join(f"{k}={v:.4f}" for k, v in zip(NAMES, np.exp(opt.p))))
    return np.exp(opt.p), np.array(hist)
