"""Pendulum with viscous + Coulomb joint friction and a known motor torque, and its calibration.

    m L^2 theta'' = u(t) - b theta' - tau_c tanh(theta' / eps) - m g L sin(theta)

Parameters are optimized as logs (logp = log[m, b, tau_c]) so they stay positive and have the same scale.
Trajectories are stored as [n, T+1] arrays: step t reads column t and writes column t+1, never overwriting a
state, so wp.Tape can replay every launch backwards.
"""
import numpy as np
import warp as wp

from .common import DEV, Adam, mse_loss

TRUE = np.array([1.2, 0.08, 0.05], np.float32)   # m [kg], b [N m s], tau_c [N m]
GUESS = np.array([0.6, 0.3, 0.01], np.float32)   # 2x, ~4x, 5x off
NAMES = ["m", "b", "tau_c"]
L_DEFAULT, G = 0.5, 9.81


@wp.kernel
def pendulum_step(theta: wp.array2d(dtype=float), omega: wp.array2d(dtype=float), u: wp.array2d(dtype=float),
                  logp: wp.array(dtype=float), L: float, g: float, dt: float, eps: float, t: int):
    i = wp.tid()  # one thread per trajectory
    m = wp.exp(logp[0])
    b = wp.exp(logp[1])
    tc = wp.exp(logp[2])
    th = theta[i, t]
    w = omega[i, t]
    inertia = m * L * L
    tau = u[i, t] - b * w - tc * wp.tanh(w / eps) - m * g * L * wp.sin(th)
    w_new = w + dt * tau / inertia  # semi-implicit (symplectic) Euler
    omega[i, t + 1] = w_new
    theta[i, t + 1] = th + dt * w_new


@wp.kernel
def pendulum_step_stribeck(theta: wp.array2d(dtype=float), omega: wp.array2d(dtype=float),
                           u: wp.array2d(dtype=float), p: wp.array(dtype=float),
                           L: float, g: float, dt: float, eps: float, t: int):
    """Data generator for the model-mismatch study: Stribeck friction (static > Coulomb at low speed)."""
    i = wp.tid()
    m = p[0]
    b = p[1]
    tc = p[2]
    ts = p[3]
    vs = p[4]
    th = theta[i, t]
    w = omega[i, t]
    fric = b * w + (tc + (ts - tc) * wp.exp(-(w / vs) * (w / vs))) * wp.tanh(w / eps)
    tau = u[i, t] - fric - m * g * L * wp.sin(th)
    w_new = w + dt * tau / (m * L * L)
    omega[i, t + 1] = w_new
    theta[i, t + 1] = th + dt * w_new


def simulate(logp, th0, w0, u, L=L_DEFAULT, g=G, dt=0.002, eps=0.05, kernel=pendulum_step):
    """logp: wp.array (requires_grad for calibration). u: wp.array2d [n, T]. Returns (theta, omega) [n, T+1]."""
    n, T = u.shape[0], u.shape[1]
    th = np.zeros((n, T + 1), np.float32)
    th[:, 0] = th0
    om = np.zeros((n, T + 1), np.float32)
    om[:, 0] = w0
    theta = wp.array(th, dtype=float, device=DEV, requires_grad=True)
    omega = wp.array(om, dtype=float, device=DEV, requires_grad=True)
    for t in range(T):
        wp.launch(kernel, dim=n, inputs=[theta, omega, u, logp, L, g, dt, eps, t], device=DEV)
    return theta, omega


def excitation(n, T, dt, kind="rich"):
    """Known motor torques. 'rich': amplitude and frequency differ per trajectory, so speeds span slow to fast.
    'weak': the same small, slow torque for every trajectory. Combined with small initial angles (see
    make_dataset) the pendulum only ever moves slowly: a narrow speed range."""
    tgrid = np.arange(T) * dt
    if kind == "rich":
        u = [(0.2 + 0.15 * k) * np.sin(2 * np.pi * (0.4 + 0.25 * k) * tgrid) for k in range(n)]
    elif kind == "weak":
        u = [0.2 * np.sin(2 * np.pi * 0.4 * tgrid) for _ in range(n)]
    else:
        raise ValueError(kind)
    return np.stack(u).astype(np.float32)


def make_dataset(n=8, T=1000, dt=0.002, noise=0.002, seed=0, kind="rich", true=TRUE, stribeck=None, th0_range=None):
    """Synthetic measurements: simulate with known parameters, add Gaussian angle noise [rad].
    Initial angles are uniform in +-th0_range (default 1 rad for rich, 0.1 rad for weak excitation).
    stribeck=(ts, vs) generates data with Stribeck friction instead (model mismatch)."""
    if th0_range is None:
        th0_range = 1.0 if kind == "rich" else 0.1
    rng = np.random.default_rng(seed)
    u_np = excitation(n, T, dt, kind)
    u = wp.array(u_np, dtype=float, device=DEV)
    th0 = rng.uniform(-th0_range, th0_range, n).astype(np.float32)
    w0 = np.zeros(n, np.float32)
    if stribeck is None:
        theta, _ = simulate(wp.array(np.log(true), dtype=float, device=DEV), th0, w0, u, dt=dt)
    else:
        p = wp.array(np.array([*true, *stribeck], np.float32), dtype=float, device=DEV)
        theta, _ = simulate(p, th0, w0, u, dt=dt, kernel=pendulum_step_stribeck)
    obs = theta.numpy() + rng.normal(0, noise, theta.shape).astype(np.float32)
    return dict(obs=wp.array(obs, dtype=float, device=DEV), obs_np=obs, u=u, th0=th0, w0=w0, dt=dt, n=n, T=T)


def loss_and_grad(p, data):
    """MSE between simulated and observed angles, and its gradient w.r.t. log-parameters, via wp.Tape."""
    logp = wp.array(np.asarray(p, np.float32), dtype=float, device=DEV, requires_grad=True)
    loss = wp.zeros(1, dtype=float, device=DEV, requires_grad=True)
    tape = wp.Tape()
    with tape:  # records every kernel launch
        theta, _ = simulate(logp, data["th0"], data["w0"], data["u"], dt=data["dt"])
        n, T1 = theta.shape
        wp.launch(mse_loss, dim=(n, T1), inputs=[theta, data["obs"], loss, 1.0 / (n * T1)], device=DEV)
    tape.backward(loss=loss)  # reverse mode through every time step
    g = logp.grad.numpy().astype(np.float64)
    tape.zero()
    return float(loss.numpy()[0]), g


def loss_only(p, data):
    theta, _ = simulate(wp.array(np.asarray(p, np.float32), dtype=float, device=DEV), data["th0"], data["w0"],
                        data["u"], dt=data["dt"])
    return float(((theta.numpy().astype(np.float64) - data["obs_np"]) ** 2).mean())


def calibrate(data, guess=GUESS, iters=800, lr=0.1, log_every=100, verbose=True):
    """Adam on log-parameters. Returns (params, history) where history rows are [iter, loss, m, b, tau_c]."""
    opt = Adam(np.log(guess), lr)
    hist = []
    for it in range(1, iters + 1):
        loss, g = loss_and_grad(opt.p, data)
        hist.append([it, loss, *np.exp(opt.p)])  # params at which this loss was evaluated
        opt.step(g)
        if verbose and (it == 1 or it % log_every == 0):
            m, b, tc = np.exp(opt.p)
            print(f"it {it:4d} loss {loss:.3e}  m={m:.4f} b={b:.4f} tau_c={tc:.4f}")
    return np.exp(opt.p), np.array(hist)


def energy(theta, omega, m, L=L_DEFAULT, g=G):
    return 0.5 * m * L * L * omega ** 2 + m * g * L * (1 - np.cos(theta))


def fisher_crlb(data, sigma, true=TRUE, h=1e-2):
    """Cramer-Rao lower bound on the std of each log-parameter (= relative error), from Warp tape gradients.

    data must be noise-free. At the truth the residual is zero, so Hess(loss) = (2/N) J^T J exactly; each
    column is a central difference of tape gradients. Fisher information = J^T J / sigma^2 = N H / (2 sigma^2).
    Returns (crlb_std [3], H, eigenvalues).
    """
    p = np.log(true).astype(np.float32)
    H = np.zeros((3, 3))
    for j in range(3):
        e = np.zeros(3, np.float32)
        e[j] = h
        H[:, j] = (loss_and_grad(p + e, data)[1] - loss_and_grad(p - e, data)[1]) / (2 * h)
    H = 0.5 * (H + H.T)
    N = data["n"] * (data["T"] + 1)
    crlb = sigma * np.sqrt(2.0 / N) * np.sqrt(np.diag(np.linalg.inv(H)))
    return crlb, H, np.linalg.eigvalsh(H)
