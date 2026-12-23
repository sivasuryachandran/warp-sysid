"""Ball with soft ground contact: a stiff spring-damper that acts only below z = 0, smoothed so it has gradients.

    pen = softplus(-beta z) / beta        smooth penetration depth
    act = sigmoid(-beta z)                smooth "in contact" weight
    m z'' = -m g + k pen - c v act

The smooth functions are written in an overflow-free form. The naive sigmoid 1 / (1 + exp(beta z)) has the
right forward value, but at beta = 2000, z = 0.4 exp(800) = inf, its gradient is inf/inf = NaN, and every
parameter becomes NaN on the first step (see tests/test_gradients.py::test_naive_sigmoid_gives_nan_gradient).
"""
import numpy as np
import warp as wp

from .common import DEV, Adam, mse_loss

TRUE = np.array([5000.0, 2.0], np.float32)   # k [N/m], c [N s/m]
GUESS = np.array([2000.0, 6.0], np.float32)
NAMES = ["k", "c"]
MASS, BETA, DT = 0.2, 2000.0, 0.0005


@wp.func
def softplus(y: float):  # log(1 + e^y) without overflow
    return wp.max(y, 0.0) + wp.log(1.0 + wp.exp(-wp.abs(y)))


@wp.func
def sigmoid(y: float):  # 1 / (1 + e^-y) without overflow
    e = wp.exp(-wp.abs(y))
    r = 1.0 / (1.0 + e)
    if y < 0.0:
        r = e / (1.0 + e)
    return r


@wp.func
def sigmoid_naive(y: float):  # kept only to demonstrate the NaN-gradient bug in a test
    return 1.0 / (1.0 + wp.exp(-y))


@wp.kernel
def ball_step(z: wp.array2d(dtype=float), v: wp.array2d(dtype=float), logp: wp.array(dtype=float),
              m: float, dt: float, beta: float, t: int, naive: int):
    i = wp.tid()
    k = wp.exp(logp[0])
    c = wp.exp(logp[1])
    zz = z[i, t]
    vv = v[i, t]
    pen = softplus(-beta * zz) / beta
    act = sigmoid(-beta * zz)
    if naive == 1:
        act = sigmoid_naive(-beta * zz)
    a = -9.81 + (k * pen - c * vv * act) / m
    v_n = vv + dt * a  # semi-implicit Euler
    v[i, t + 1] = v_n
    z[i, t + 1] = zz + dt * v_n


def simulate(logp, z0, T=1500, m=MASS, dt=DT, beta=BETA, v0=None, naive=False):
    n = len(z0)
    Z = np.zeros((n, T + 1), np.float32)
    Z[:, 0] = z0
    V = np.zeros((n, T + 1), np.float32)
    if v0 is not None:
        V[:, 0] = v0
    z = wp.array(Z, dtype=float, device=DEV, requires_grad=True)
    v = wp.array(V, dtype=float, device=DEV, requires_grad=True)
    for t in range(T):
        wp.launch(ball_step, dim=n, inputs=[z, v, logp, m, dt, beta, t, int(naive)], device=DEV)
    return z, v


def make_dataset(z0=(0.2, 0.3, 0.4), T=1500, noise=1e-4, seed=1, true=TRUE):
    rng = np.random.default_rng(seed)
    z0 = np.asarray(z0, np.float32)
    z, _ = simulate(wp.array(np.log(true), dtype=float, device=DEV), z0, T)
    obs = z.numpy() + rng.normal(0, noise, z.shape).astype(np.float32)
    return dict(obs=wp.array(obs, dtype=float, device=DEV), obs_np=obs, z0=z0, T=T)


def loss_and_grad(p, data, naive=False):
    logp = wp.array(np.asarray(p, np.float32), dtype=float, device=DEV, requires_grad=True)
    loss = wp.zeros(1, dtype=float, device=DEV, requires_grad=True)
    tape = wp.Tape()
    with tape:
        z, _ = simulate(logp, data["z0"], data["T"], naive=naive)
        wp.launch(mse_loss, dim=z.shape, inputs=[z, data["obs"], loss, 1.0 / z.size], device=DEV)
    tape.backward(loss=loss)
    return float(loss.numpy()[0]), logp.grad.numpy().astype(np.float64)


def loss_only(p, data):
    z, _ = simulate(wp.array(np.asarray(p, np.float32), dtype=float, device=DEV), data["z0"], data["T"])
    return float(((z.numpy().astype(np.float64) - data["obs_np"]) ** 2).mean())


def calibrate(data, guess=GUESS, iters=400, lr=0.05, log_every=100, verbose=True):
    opt = Adam(np.log(guess), lr)
    hist = []
    for it in range(1, iters + 1):
        loss, g = loss_and_grad(opt.p, data)
        hist.append([it, loss, *np.exp(opt.p)])
        opt.step(g)
        if verbose and (it == 1 or it % log_every == 0):
            k, c = np.exp(opt.p)
            print(f"it {it:4d} loss {loss:.3e}  k={k:.1f} c={c:.4f}")
    return np.exp(opt.p), np.array(hist)


def softplus_np(y):
    return np.maximum(y, 0) + np.log1p(np.exp(-np.abs(y)))
