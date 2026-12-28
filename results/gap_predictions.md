# Predictions for the follow-up experiments (W1–W4)

Written and committed **before** any of these experiments ran. Not to be edited after the results come in: where
a measurement disagrees, `results/gap_findings.md` says so next to the prediction. Numbers called "earlier" are
from the results files already in this repo.

## W1 — Contact stiffness run to convergence

Same setup as the headline contact fit, with an early stop:
- 3 drops from 0.2 / 0.3 / 0.4 m, 1,500 steps at 0.5 ms, noise σ = 0.1 mm, start at k = 2,000 N/m, c = 6 N·s/m
- Adam, learning rate 0.05
- up to 3,000 iterations, stopping when k and c both change by less than 1e-4 (relative) over 100 iterations

Earlier, at 400 iterations, k was 5,061 (+1.2%) and still improving, and the final loss was 2.71e-8, which is
2.7× the noise variance σ² = 1e-8.

- **k settles within about 0.5% of 5,000 before about 1,500 iterations.**
- **c stays within 1%** of 2.0. It was already +0.54% at 400 iterations.
- **The final loss reaches the noise floor:** within 10% of σ² = 1.0e-8, and within 1% of the loss at the true
  parameters on the same data. That is the same test that showed the pendulum fit had finished.
- **Hypothesis for the slow k:** the stiffness only acts during the brief contact phases, a small fraction of the
  1,500 steps, so the loss is flat in k compared with c.

## W2 — Headline numbers over 10 noise seeds

Each system keeps its headline dataset's clean trajectories (same initial conditions and inputs as the headline
run). Only the measurement noise is redrawn, with 10 different seeds. Same optimizer settings as the headline runs:
- pendulum: 800 iterations
- cart-pole: 600 iterations
- contact: the iteration count W1 finds

- **Pendulum and cart-pole: every parameter's error stays well under 1% across seeds.** For the pendulum, the
  Cramér–Rao bound at σ = 0.002 gives standard deviations of 0.03% (m), 0.09% (b) and 0.28% (τc), so the
  10-seed std should come out close to those, and the worst |error| under about 1%.
- **Contact has the widest spread**, in % terms.
- **The single-seed headline values sit inside the 10-seed range** (between the min and max) for every parameter.

## W3 — CPU vs GPU

(a) **Same results:** the same pendulum calibration on `cpu` and `cuda`.
- One loss + gradient evaluation at the initial guess agrees to a relative difference of **1e-4 or better**
  (float32 arithmetic; the order of `atomic_add` in the loss differs between devices).
- After 800 Adam iterations, every parameter agrees to a relative difference of **1e-3 or better**. Small float
  differences go through 800 optimizer steps, so the bound is looser than for one evaluation.

(b) **Speed:** time for one forward + backward pass (pendulum, 1,000 steps) for 8, 64, 512, 4,096 and
32,768 trajectories.
- **The CPU is faster at 8 trajectories.** Each step is one kernel launch, so 1,000 launches forward plus the
  backward replay; the GPU's launch overhead dominates when there's almost no work per launch.
- **The GPU is faster from a few hundred trajectories up**, and the gap grows with the trajectory count.
- The crossover is somewhere between 64 and 512 trajectories.

## W4 — Is "the uncalibrated model gave a better controller" robust?

Earlier, from one set of training and test starts:
- **with no parameter error:** controllers designed on the uncalibrated guess balanced 100% of starts, those
  designed on the calibrated model 97.5%
- **at ±50% parameter error (mean):** 99.6% vs 91.2%

**No prediction: exploratory.** This reruns the comparison over 10 seeds. Each seed draws new training starts,
new held-out test starts and new parameter-error draws. It reports the success rates with their spread, so the
README can say whether the result holds or was one draw.
