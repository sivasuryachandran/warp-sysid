"""Device selection, shared kernels and a small Adam optimizer."""
import os

import numpy as np
import warp as wp

wp.config.quiet = True
wp.init()

# CPU works everywhere; CUDA is used if present. Override with SYSID_DEVICE=cpu|cuda.
DEV = os.environ.get("SYSID_DEVICE") or ("cuda" if wp.get_cuda_device_count() > 0 else "cpu")


@wp.kernel
def mse_loss(pred: wp.array2d(dtype=float), obs: wp.array2d(dtype=float), loss: wp.array(dtype=float), scale: float):
    i, t = wp.tid()
    d = pred[i, t] - obs[i, t]
    wp.atomic_add(loss, 0, scale * d * d)


class Adam:
    """Adam on a NumPy parameter vector (the parameters live on the host; gradients come from wp.Tape)."""

    def __init__(self, p, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.p = np.asarray(p, np.float32).copy()
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = np.zeros(len(self.p))
        self.v = np.zeros(len(self.p))
        self.t = 0

    def step(self, grad):
        grad = np.asarray(grad, np.float64)
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * grad
        self.v = self.b2 * self.v + (1 - self.b2) * grad ** 2
        mh = self.m / (1 - self.b1 ** self.t)
        vh = self.v / (1 - self.b2 ** self.t)
        self.p = (self.p - self.lr * mh / (np.sqrt(vh) + self.eps)).astype(np.float32)
        return self.p


def to_wp(a, dtype=float, grad=False):
    return wp.array(np.asarray(a, np.float32 if dtype is float else None), dtype=dtype, device=DEV, requires_grad=grad)


def pct_err(est, true):
    return 100.0 * (np.asarray(est, np.float64) - np.asarray(true, np.float64)) / np.asarray(true, np.float64)
