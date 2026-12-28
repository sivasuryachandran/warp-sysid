# warp-sysid

Differentiable physics calibration with [NVIDIA Warp](https://github.com/NVIDIA/warp). A pendulum with
viscous and Coulomb joint friction, a cart-pole with cart friction, and a ball with soft ground contact are
each written as a Warp kernel that advances one time step. Physical parameters are recovered by
backpropagating a trajectory-matching loss through every step with `wp.Tape`. The simulator is validated
against exact solutions, energy behavior and finite-difference gradients. A balance controller trained
through the cart-pole is then stress-tested against parameter error.

**Headline:** mass and both friction coefficients of the pendulum recovered to **within 0.21%** from a guess
2–5× off, with the loss stopping exactly at the sensor-noise floor. Contact stiffness/damping recovered to within
**0.005%** once the fit is run to convergence (862 iterations; the earlier 1.2% was a fit stopped at 400), and all
four cart-pole parameters to within **0.4%**. Over 10 noise seeds the pendulum's worst error is 0.32% and the
cart-pole's 1.1% (cart friction). All numbers come from synthetic data with known ground truth, run on a laptop
CPU with Warp 1.20.0.

## Results

### Calibration (`experiments/calibrate_*.py`)

| System | Parameter | True | Initial guess | Recovered | Error |
| --- | --- | --- | --- | --- | --- |
| Pendulum | mass m (kg) | 1.200 | 0.600 | 1.199 | −0.10% |
| Pendulum | viscous friction b (N·m·s) | 0.0800 | 0.300 | 0.07994 | −0.07% |
| Pendulum | Coulomb friction τc (N·m) | 0.0500 | 0.0100 | 0.0499 | −0.21% |
| Ball contact | stiffness k (N/m) | 5,000 | 2,000 | 5,000.2 | +0.004% (862 iterations; +1.2% at 400) |
| Ball contact | damping c (N·s/m) | 2.000 | 6.000 | 2.0001 | +0.005% (862 iterations; +0.54% at 400) |
| Cart-pole | cart mass (kg) | 1.000 | 1.500 | 0.9997 | −0.03% |
| Cart-pole | pole mass (kg) | 0.100 | 0.050 | 0.1004 | +0.37% |
| Cart-pole | pole half-length l (m) | 0.500 | 0.800 | 0.5001 | +0.02% |
| Cart-pole | cart friction b_c (N·s/m) | 0.100 | 0.300 | 0.0997 | −0.26% |

- Pendulum: 8 trajectories × 1,000 steps (2 s at dt = 2 ms), angle noise σ = 0.002 rad, 800 Adam iterations,
  about 46 s on CPU. Final loss 4.02e-6 = σ² (4.0e-6): the fit stops at the noise floor, which is the right
  place to stop.
- Contact: 3 drops × 1,500 steps (dt = 0.5 ms), noise 1e-4 m. The original run stopped at 400 iterations (31 s)
  with k still moving. Run until k and c change by less than 1e-4 over 100 iterations, it stops at iteration 862
  (45 s) with the loss at 0.999 × σ² and equal to the loss at the true parameters
  (`experiments/contact_convergence.py`, `results/contact_convergence.md`).
- Cart-pole: 8 trajectories × 200 steps, pole hanging and shaken by known random forces (no controller),
  noise on cart position and pole angle only, 600 iterations, 5 s. Loss stops at the noise floor (5.2e-6).

![pendulum calibration](results/pendulum_calibration.png)

**Over 10 noise seeds** (`experiments/headline_seeds.py`): each system keeps its headline clean trajectories and
redraws only the noise.

| System | Parameter | Mean error ± std | Worst \|error\| |
| --- | --- | ---: | ---: |
| Pendulum | m / b / τc | −0.02 ± 0.04% / −0.01 ± 0.08% / −0.08 ± 0.21% | 0.10% / 0.15% / 0.32% |
| Ball contact (862 it.) | k / c | +0.012 ± 0.013% / +0.006 ± 0.006% | 0.033% / 0.014% |
| Cart-pole | cart mass / pole mass / l / b_c | 0.00 ± 0.03% / +0.01 ± 0.22% / 0.00 ± 0.02% / 0.00 ± 0.64% | 0.05% / 0.40% / 0.03% / **1.12%** |

The pendulum's spread is close to its Cramér–Rao bound (0.03 / 0.09 / 0.28%). Cart friction is the least certain
parameter in the repo: one seed in ten is off by 1.1%.

### Identifiability: viscous vs Coulomb friction (`experiments/fisher.py`, `experiments/identifiability.py`)

Viscous friction (b·ω) and Coulomb friction (τc·tanh(ω/ε)) both brake the joint. If the pendulum only ever
moves at a narrow range of speeds, they look alike. "Weak" excitation means the same small slow torque on
every trajectory and starts within ±0.1 rad, so the 10th–90th percentile of |ω| is 0.02–0.28 rad/s. "Rich"
excitation means a different torque amplitude and frequency per trajectory and starts within ±1 rad, so |ω| spans
0.28–3.0 rad/s.

The Fisher information comes from Warp's tape: at the truth the Hessian of the loss is (2/N)·JᵀJ, and each
column is a central difference of tape gradients. It gives the Cramér–Rao bound on each parameter's standard
deviation:

| Excitation | CRLB std m | CRLB std b | CRLB std τc | corr(b, τc) | Fisher condition number |
| --- | --- | --- | --- | --- | --- |
| rich | 0.032% | **0.086%** | 0.28% | −0.82 | 165 |
| weak | 0.073% | **1.03%** (12× worse) | 0.36% | −0.91 | 227 |

(σ = 0.002 rad.) Weak excitation makes b 12× less certain, and the weakest direction of the Fisher matrix
becomes almost pure log b. The condition number barely moves, because it only compares the best and worst
directions; the per-parameter bound is the more useful number.

**Checking the bound with real calibrations** (σ = 0.01 rad, same geometry and torques, 6 noise seeds per
excitation, full Warp calibration from the 2–5×-off guess each time):

| Excitation | Parameter | CRLB std | Linearized estimator, 2,000 draws | Measured std, 6 calibrations | Worst \|error\| |
| --- | --- | --- | --- | --- | --- |
| rich | m | 0.16% | 0.16% | 0.16% | 0.29% |
| rich | b | 0.43% | 0.43% | 0.31% | 0.47% |
| rich | τc | 1.41% | 1.41% | 1.14% | 1.82% |
| weak | m | 0.36% | 0.37% | 0.37% | 0.74% |
| weak | b | **5.14%** | 5.22% | 1.64% | **3.03%** |
| weak | τc | 1.80% | 1.80% | 0.68% | 1.70% |

Each converged Warp calibration lands on the linearized prediction (JᵀJ)⁻¹Jᵀ·noise for its own noise draw,
to within about 0.05 percentage points (`results/identifiability_runs.csv`). So the bound describes the real
estimator, and 2,000 linearized draws give the spread that 6 seeds can't pin down: under weak excitation b's
error is **12× wider (5.2% vs 0.43%)**. The 6-seed spread for weak b (1.6%) happens to be low. Each of those
six estimates matches its prediction, so it is small-sample luck, not the optimizer. Six samples are simply
too few to estimate a standard deviation. I checked this rather than trust whichever number looked better.

![identifiability](results/identifiability.png)

**What this is not.** With σ = 0.002 a single weak-excitation run still recovers b to 0.2%: a 1% standard
deviation is a wider error bar, not a failure. The b/τc coupling does show up in optimization. During the
rich run, iterations 100–280 sit on a plateau at b ≈ 0.10 (+25%) and τc ≈ 0.004 (−92%), a long valley along the
b–τc correlation direction, before the run escapes by iteration ~400 (see the plot above). Stopping early there
looks exactly like "the data can't separate the two frictions". The loss curve, not a fixed iteration count,
says when the fit is done.

### Validation (`experiments/validation.py`, `experiments/gradient_check.py`)

**Period vs the exact solution.** A frictionless pendulum released from θ₀ = 1 rad has the exact period
T = 4√(L/g)·K(sin²(θ₀/2)) = **1.5125987 s** (L = 0.5 m, SciPy `ellipk`). The small-angle formula 2π√(L/g) gives
1.4185 s (−6.2%).

| Integrator | dt | Measured period | Relative error |
| --- | --- | --- | --- |
| RK4 | 0.5 ms | 1.5125987 s | −1.1e-12 |
| RK4 | 1 ms | 1.5125987 s | −2.9e-11 |
| semi-implicit Euler | 1 ms | 1.5125980 s | −4.4e-7 |
| explicit Euler | 1 ms | 1.5229682 s | +6.9e-3 |

**Energy drift across integrators and time steps.** Maximum relative energy error over 20 s, θ₀ = 1 rad, float64 Warp kernels:

| dt | Explicit Euler | Semi-implicit (symplectic) Euler | RK4 |
| --- | --- | --- | --- |
| 10 ms | 4.7 (energy grows 470%) | 2.1e-2 | 1.6e-7 |
| 5 ms | 2.6 | 1.1e-2 | 5.1e-9 |
| 2 ms | 0.86 | 4.2e-3 | 5.9e-11 |
| 1 ms | 0.38 | 2.1e-3 | 2.2e-12 |

![energy drift](results/energy_drift.png)

- **Explicit Euler** adds energy every step: the pendulum swings higher and higher, and halving dt only halves
  the error (first order).
- **Semi-implicit Euler** (used by every model here) is also first order but symplectic: its energy error
  oscillates in a bounded band with no upward trend. That's why physics engines use it.
- **RK4** error falls ~30× per halving of dt (fourth order) at 4 evaluations per step. It isn't symplectic, so
  over very long runs its energy slowly drifts.

**Gradients vs finite differences** (central differences of a float64 loss on float32 trajectories, h = 1e-3 in log-parameters):

| System | Parameter | Tape gradient | Finite difference | Relative error |
| --- | --- | --- | --- | --- |
| pendulum | log m | −2.1273e-4 | −2.1367e-4 | 4.4e-3 |
| pendulum | log b | 9.6527e-4 | 9.6558e-4 | 3.2e-4 |
| pendulum | log τc | 1.2616e-4 | 1.2497e-4 | 9.6e-3 |
| contact | log k | −7.5433e-4 | −7.5492e-4 | 7.8e-4 |
| contact | log c | 1.1223e-3 | 1.1223e-3 | 1.3e-5 |

Agreement is 1e-5 to 1e-2. That's what to expect from float32 kernels, with finite differences carrying their
own truncation and rounding error.

### Controller robustness to parameter error (`experiments/controller_sensitivity.py`)

A linear policy F = −K·[x, ẋ, θ, θ̇] (10 N smooth force limit) is trained by backpropagating a quadratic running
cost through 250 steps (5 s at dt = 20 ms) of the calibrated cart-pole, from 64 random starts, with 200 Adam
steps. It is evaluated on 200 held-out starts against "real" systems whose parameters are perturbed: each
parameter uniform within ±e, 10 draws per level. Success means |θ| < 0.21 rad and |x| < 2.4 m for all 5 s.

| Parameter error | Trained on calibrated: mean | worst of 10 | LQR on calibrated: mean | worst of 10 |
| --- | --- | --- | --- | --- |
| 0% (exact) | 97.5% | 97.5% | 97.5% | 97.5% |
| ±10% | 97.1% | 95.5% | 97.7% | 96.0% |
| ±25% | 95.5% | 90.0% | 95.5% | 89.5% |
| ±50% | 91.2% | **49.5%** | 93.5% | 78.0% |
| ±100% | 79.0% | 0% | 58.9% | 0% |

![controller sensitivity](results/controller_sensitivity.png)

- **Average vs worst case.** The average falls slowly because linear feedback on a cart-pole is fairly robust.
  The worst case is the real story: at ±50% some parameter combinations break the controller (49.5% success).
- **Which parameter matters.** One parameter at a time (right plot): pole length dominates, as predicted
  before running, since it sets the time scale of falling. Cart mass comes second. Pole mass and cart friction
  barely matter. The effect is one-sided: a real pole 2× longer than modeled drops success to 2%, and a real cart
  2× heavier drops it to 19.5%. A system *lighter or shorter* than modeled is harmless (≥ 97% at 0.5×).
- **The 2.5% failures at 0% error** are starts near the edge (|θ₀| ≈ 0.12–0.145 rad with θ̇ pointing outward).
  The pole transiently overshoots the 0.21 rad limit; it never leaves the track. Raising the force limit to 50 N
  saves only 1 of the 5 for the trained controller (4 of 5 for LQR), so this is mostly a transient-response
  limit of the trained gains, not the actuator. (`results/controller_failures.json`)
- **LQR baseline.** LQR on the same linearized model (same Q, R as the training cost) gets the same 97.5% on the
  exact model and a similar curve up to ±25%. The gradient-trained gains are lower (K_θ = −36 vs −190) because
  the training cost includes the force limit.

**Calibrated vs uncalibrated: a result I did not expect.** Controllers designed on the *uncalibrated* guess
(cart 1.5×, pole 0.5×, length 1.6×, friction 3×) do **better** on the true system: 100% at 0% error and 99.6%
mean at ±50%, for both the trained and the LQR controller. That isn't a bug. It follows from the one-sided
sensitivity above: the guess *overestimates* pole length and cart mass, so it designs for a harder system than
the real one, which acts as a robustness margin. Calibration still matters where an accurate model is the
point. Predicting the true cart-pole's open-loop response to held-out forces over 2 s:

| Model | RMS pole-angle error | Max pole-angle error | RMS cart-position error |
| --- | --- | --- | --- |
| calibrated | 1.8e-5 rad | 7.0e-5 rad | 7.0e-5 m |
| uncalibrated guess | 0.22 rad | 0.68 rad | 0.12 m |

**Repeated over 10 seeds** (`experiments/controller_seeds.py`: new training starts, test starts and parameter
draws per seed), the uncalibrated design does at least as well in **10 of 10 seeds**, for both controllers:

| Controller | Exact model | ±50% error, mean of 10 draws |
| --- | ---: | ---: |
| trained, calibrated / uncalibrated | 95.8 ± 0.9% / 100.0 ± 0.0% | 90.9 ± 3.8% / 99.7 ± 0.4% |
| LQR, calibrated / uncalibrated | 96.9 ± 0.8% / 99.9 ± 0.2% | 92.3 ± 3.2% / 99.5 ± 0.4% |

So the honest conclusion is narrower than "calibration makes the controller better". Calibration makes the
model's pole-angle prediction ~12,000× more accurate (RMS error) and its cart-position prediction ~1,800× more
accurate. A linear balance controller doesn't need that precision. Underestimating pole
length or cart mass is what breaks it, so with an uncertain model you should design for the heavy/long end of
the range.

### Extra experiments (`experiments/sweeps.py`, `experiments/model_mismatch.py`)

All pendulum runs use 800 Adam iterations. At 400 iterations, 2 of 20 random starts and every noise level still
had τc off by 1–2% because the runs hadn't finished converging, so the iteration count matters.

**Noise sweep** (8 trajectories). The error scales linearly with σ, as it should for an estimator at the noise floor:

| σ (rad) | 0 | 0.001 | 0.002 | 0.005 | 0.01 |
| --- | --- | --- | --- | --- | --- |
| max \|error\| over m, b, τc | 0.00% | 0.10% | 0.21% | 0.52% | 1.04% |

**Data sweep** (σ = 0.002, 800 iterations):

| Trajectories | m error | b error | τc error | Final loss |
| --- | --- | --- | --- | --- |
| 1 | +2.9% | **+81%** | **−90%** | 4.34e-6 |
| 2 | −0.21% | +0.43% | −1.3% | 4.00e-6 |
| 4 | −0.07% | +0.06% | −0.57% | 3.98e-6 |
| 8 | −0.10% | −0.07% | −0.21% | 4.02e-6 |

**One trajectory: a stalled fit that looks finished** (`experiments/one_trajectory.py`). With one trajectory (one
torque amplitude and frequency) the 800-iteration fit ends with b +81% and τc −90%, and its loss (4.34e-6) looks
like the noise floor (σ² = 4.0e-6). It isn't the answer the data supports: the true parameters fit *better*
(3.83e-6), and continuing the same optimization to 3,800 iterations reaches the truth (m −0.17%, b −0.10%, τc −0.67%).

| One trajectory | m | b | τc | Loss | Loss / loss at truth |
| --- | --- | --- | --- | --- | --- |
| after 800 iterations | +2.9% | +81% | −90% | 4.34e-6 | 1.13 |
| after 3,800 iterations | −0.17% | −0.10% | −0.67% | 3.82e-6 | 1.00 |

The Fisher matrix explains why it was slow. With one trajectory the b–τc correlation is −0.998 and the condition
number is 8,050, against 165 with 8 trajectories: the loss is an extremely long, flat valley along the b/τc
trade-off, and Adam crawls along it. The Cramér–Rao bound for one trajectory (b 6.5%, τc 7.0%) also says the
converged answer is much less certain than with 8 trajectories (0.09%, 0.28%), but it does not predict an 80–90%
error; that error was the optimizer stopping early. Two lessons: compare the loss with the loss at a known
answer (or keep going until the parameters stop moving), not with σ²; and a second excitation turns 8,050
into 113 and makes the problem easy.

![one trajectory](results/one_trajectory.png)

**Initial-guess sweep.** 20 random starts, each parameter log-uniform in 0.2–5× of the truth: **20/20 converge**
(all parameters within 2%; 17 land on the same 0.21% solution and the rest within 0.42%). No local minima
showed up at this horizon (2 s), so no curriculum was needed.

**Model mismatch.** Data generated with Stribeck friction (breakaway torque τs at low speed, decaying to τc over
speed scale v_s), fitted with the tanh model:

| τs | v_s | m | b | τc | Final loss vs σ² = 4.0e-6 |
| --- | --- | --- | --- | --- | --- |
| 0.05 (= τc, no mismatch) | 0.1 | −0.10% | −0.07% | −0.21% | 4.02e-6 |
| 0.08 | 0.1 | −0.15% | −0.36% | +0.78% | 4.04e-6 |
| 0.12 | 0.1 | −0.22% | −0.77% | +2.2% | 4.13e-6 |
| 0.12 | 0.3 | −0.98% | −7.0% | **+25%** | **8.64e-6** |

The fitted τc absorbs the unmodeled static friction, and viscous b drops to compensate at higher speed. When
the Stribeck region is narrow (v_s = 0.1 rad/s) the loss barely rises above the noise floor, so the mismatch
is nearly invisible in the residual while τc is biased by 2%. When it's wide (v_s = 0.3) the loss doubles,
which is the signal to change the friction model rather than trust the numbers.

### CPU vs GPU (`experiments/cpu_vs_gpu.py`, RTX 4090 VM)

The same pendulum calibration on `cpu` and `cuda` gives the same answer: loss and gradient agree to 6e-7
(relative), and the parameters after 800 iterations to 2e-6. One forward + backward pass (1,000 steps):

| Trajectories | 8 | 64 | 512 | 4,096 | 32,768 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPU speedup over the same VM's CPU | 0.81× | 0.90× | 1.71× | 5.72× | 14.6× |

At the 8 trajectories every calibration here uses, the GPU is *slower* (the full calibration took 70.8 s vs
59.1 s): each step is one kernel launch with almost no work in it. The GPU pays off from about 512 parallel
trajectories, for example a large batch of calibrations or a controller trained from many starts.

## Reproduce

```bash
pip install -r requirements.txt          # warp-lang, numpy, scipy, matplotlib, pytest
pytest                                   # 20 tests, ~3 s on CPU
cd experiments && ./run_all.sh           # every table and plot above, ~35-45 min on a laptop CPU
```

CPU is enough. A CUDA GPU is used automatically if present (`SYSID_DEVICE=cpu|cuda` to override).

**Tested with:** Warp 1.20.0 (CPU, Apple arm64), Python 3.12, NumPy / SciPy current releases. The CPU-vs-GPU
check also ran on an RTX 4090 (Ubuntu 22.04, Python 3.11; Warp 1.20.0 needs Python ≥ 3.11).

**Follow-up experiments** (`experiments/run_gaps.sh`): W1 contact convergence, W2 seed spread, W3 CPU vs GPU,
W4 controller seeds. Predictions were committed before they ran (`results/gap_predictions.md`); the comparison,
including the three predictions that were wrong, is in `results/gap_findings.md`.

## Tests (`tests/`)

| Test | Pass condition |
| --- | --- |
| Small-angle pendulum (θ₀ = 0.01 rad) vs θ₀·cos(√(g/L)·t), RK4 | max error < 1e-3·θ₀ over 2 s at dt = 1 ms |
| Same, semi-implicit Euler | within its known band ω·dt·θ₀ |
| Large-angle period vs elliptic integral | relative error < 1e-4 (semi-implicit Euler), < 1e-8 (RK4) at dt = 1 ms |
| float32 model kernel vs float64 semi-implicit integrator | max angle difference < 1e-4 rad over 2 s |
| Energy, semi-implicit Euler, no friction | max relative error < 1e-2 over 20 s at dt = 2 ms, and no upward trend |
| Energy, explicit Euler / RK4 | energy grows; error ratio per halving of dt ≈ 2 / > 2^3.5 |
| Friction only removes energy | energy at successive turning points strictly decreases; never above E₀ |
| Gradients vs finite differences (pendulum, contact, cart-pole calibration, controller) | relative error < 2e-2, all finite |
| Naive sigmoid in contact | gradient contains NaN (regression test for the bug below); stable form stays finite |
| Cart-pole upright, at rest | stays *exactly* at the equilibrium (catches sign errors) |
| Cart-pole without control | a small tilt falls the way it leans, cart reacts the other way |
| Cart-pole Warp kernel vs NumPy equations | one step matches to 1e-5 |
| LQR gains | stabilize the model from small perturbations |
| Ball resting on the ground | settles where k·penetration = m·g (within 0.1%) |

## Design notes

**One column per time step.** Each trajectory is stored as a `[n_trajectories, T+1]` array (`[n, T+1, 4]` for
the cart-pole). Step t reads column t and writes column t+1, and no state is overwritten. `wp.Tape` records every
launch and replays them backwards, and the backward pass needs every intermediate state, which in-place updates
would destroy. One thread per trajectory, one launch per step.

**Log-parameters.** The optimizer works on log m, log b, log τc. That keeps them positive, and parameters of very
different sizes (1.2 kg vs 0.05 N·m, or 5,000 N/m vs 2 N·s/m) get the same scale for Adam.

**Known torque input.** Without an applied torque, the pendulum's motion depends only on g/L and b/(mL²), so m
itself isn't identifiable from data. The known u(t) is what pins down m.

**Smooth contact, written stably.** A hard `if z < 0` has zero gradient almost everywhere, so contact uses
softplus for penetration and sigmoid for the "in contact" weight, with sharpness β = 2000/m. The naive sigmoid
`1 / (1 + exp(-y))` has the right forward value. But at z = 0.4 m, y = −800, so `exp(800)` overflows to inf
and the backward pass computes 0·inf = NaN: every parameter turned to NaN on the first step. The stable forms
`max(y, 0) + log(1 + e^{−|y|})` and the sign-split sigmoid fixed it, and `test_naive_sigmoid_gives_nan_gradient`
keeps it fixed.

**Coulomb friction as tanh(ω/ε)** (ε = 0.05 rad/s): a smooth, differentiable stand-in for sign(ω).

## Layout

```text
sysid/common.py          device selection, MSE kernel, Adam
sysid/pendulum.py        pendulum model (+ Stribeck data generator), calibration, Fisher/CRLB
sysid/contact.py         ball with soft ground contact, calibration
sysid/cartpole.py        cart-pole: closed-loop and open-loop kernels, controller training, LQR, calibration
sysid/integrators.py     explicit Euler / semi-implicit Euler / RK4 (float64) for validation
experiments/*.py         one script per table/figure -> results/*.csv, *.png
tests/                   analytical, energy, gradient and model checks
```

## Limitations

- Synthetic data only, generated by the same model family (except the Stribeck mismatch study). Real hardware
  adds backlash, delays, unmodeled friction and sensor bias.
- One-joint and cart-pole systems written directly as Warp kernels, not a general articulated-body simulator.
- Linear controller, fixed 5 s horizon, a single cost function.
- Gradient descent from one start per run; the initial-guess sweep measures how often that is enough.
- The calibration table shows one noise seed per system; the 10-seed spread is in the table below it. Seeds
  vary only the measurement noise, not the initial conditions or inputs.
- No Cramér–Rao bound for the cart-pole or the contact model, so their seed spreads can't be checked against one.
