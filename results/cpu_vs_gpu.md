# CPU vs GPU (W3)

Warp 1.20.0. Pendulum, rich excitation.

## (a) Same answers?

| Quantity | Max relative difference, GPU vs CPU | Tolerance | Within? |
| --- | ---: | ---: | --- |
| Loss at the initial guess | 5.78e-07 | 1e-04 | yes |
| Gradient at the initial guess (3 components) | 2.25e-07 | 1e-04 | yes |
| Parameters after 800 iterations (m, b, τc) | 2.17e-06 | 1e-03 | yes |

CPU params [1.19878, 0.079941, 0.049896], GPU params [1.198781, 0.079941, 0.049896]; calibration time CPU 59.1 s, GPU 70.8 s.

## (b) One forward + backward pass (1,000 steps), median of 5

| Trajectories | CPU (ms) | GPU (ms) | GPU speedup |
| ---: | ---: | ---: | ---: |
| 8 | 72.4 | 89.2 | 0.81× |
| 64 | 79.9 | 88.9 | 0.90× |
| 512 | 147.8 | 86.2 | 1.71× |
| 4,096 | 541.6 | 94.7 | 5.72× |
| 32,768 | 4,243.5 | 290.1 | 14.63× |

GPU first faster at: 512 trajectories.
