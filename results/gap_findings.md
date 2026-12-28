# Follow-up experiments W1–W4: predictions vs measurements

The predictions are in `results/gap_predictions.md`, committed before anything ran (commit dbadd48). They are not
edited. This file puts each prediction next to what was measured, and says plainly where a prediction was wrong.

**Commit hashes.** On 2026-12-27 the repository history was rewritten to change only the commit email to a GitHub
noreply address (file contents, messages and dates unchanged), so every commit hash changed. Hashes here are the new ones.

Where each item ran:
- **W1, W2, W4:** Mac CPU (Apple arm64), Warp 1.20.0, Python 3.12. Logs: `logs/gaps_run/01_w1.log`, `02_w2.log`, `04_w4.log`.
- **W3:** a rented Ubuntu 22.04 VM with an RTX 4090, Warp 1.20.0, Python 3.11. Log: `logs/gaps_run/03_w3.log`.

Scorecard: **10 predictions held, 3 missed.** W4 was exploratory and had no prediction.

---

## W1 — Contact stiffness run to convergence

Results: `results/contact_convergence.md` / `.csv` / `.json` / `.png`.

| Prediction | Measured | Verdict |
| --- | --- | --- |
| k settles within about 0.5% of 5,000 before about 1,500 iterations | Within 0.5% from iteration 487; the run stopped on its own at iteration 862 with k = 5,000.22 (+0.004%) | **Held** |
| c stays within 1% of 2.0 | 2.00009 (+0.005%) | **Held** |
| Final loss within 10% of σ² = 1e-8 | 9.986e-9, 0.999 × σ² | **Held** |
| Final loss within 1% of the loss at the true parameters | 9.986e-9 vs 9.987e-9 (ratio 0.9999) | **Held** |

**What this changes.** The headline "contact recovered to within 1.2%" came from stopping at 400 iterations,
when k was still at +1.228% and moving. Run to convergence, the same data gives **k within 0.004% and c within
0.005%**. The 1.2% was an unfinished fit, not a limit of the method or the data.

The hypothesis for why k is slow (stiffness only acts during brief contacts, so the loss is flat in k) was not
tested directly. The run confirms that k converges more slowly than c, but not why. It stays a hypothesis.

## W2 — Headline numbers over 10 noise seeds

Results: `results/headline_seeds.md` / `.csv`. Each seed keeps the headline run's clean trajectories and redraws
only the noise. Contact used 862 iterations (from W1).

| Parameter | Headline (1 seed) | 10 seeds: mean ± std | Worst \|error\| |
| --- | ---: | ---: | ---: |
| pendulum m | −0.102% | −0.020 ± 0.042% | 0.102% |
| pendulum b | −0.074% | −0.010 ± 0.080% | 0.152% |
| pendulum τc | −0.208% | −0.080 ± 0.209% | 0.322% |
| contact k | +1.220% | +0.012 ± 0.013% | 0.033% |
| contact c | +0.540% | +0.006 ± 0.006% | 0.014% |
| cart-pole m_cart | −0.027% | −0.000 ± 0.034% | 0.054% |
| cart-pole m_pole | +0.368% | +0.014 ± 0.221% | 0.399% |
| cart-pole l | +0.023% | +0.001 ± 0.016% | 0.027% |
| cart-pole b_c | −0.256% | −0.004 ± 0.639% | **1.117%** |

| Prediction | Measured | Verdict |
| --- | --- | --- |
| Pendulum: every parameter well under 1%; 10-seed std close to the CRLB (0.03 / 0.09 / 0.28%) | Worst 0.32%; std 0.042 / 0.080 / 0.209% | **Held** |
| Cart-pole: every parameter well under 1% | b_c's worst seed is 1.117%; the other three stay under 0.4% | **Missed** for b_c |
| Contact has the widest spread in % terms | Contact has the **narrowest** spread (std ≤ 0.013%). Cart-pole b_c has the widest (0.64%) | **Missed** |
| The single-seed headline sits inside the 10-seed min–max for every parameter | Yes for pendulum and cart-pole. No for contact: its headline is the unconverged 400-iteration run, outside the converged seeds' range | **Missed** for contact (explained by W1) |

**Why the contact prediction was wrong.** I expected contact to be the hardest system because its headline
error was the largest. W1 showed that error was the optimizer stopping early, not noise. Once converged, the
contact fit (3 drops × 1,500 samples at σ = 0.1 mm) is very well determined.

**Cart-pole b_c.** A guess, not tested: cart friction is a small force next to the applied ones, so the data
says little about it. No Cramér–Rao bound is computed for the cart-pole in this repo, so the 0.64% standard
deviation can't be checked against one.

## W3 — CPU vs GPU

Results: `results/cpu_vs_gpu.md` / `.csv`.

| Prediction | Measured | Verdict |
| --- | --- | --- |
| Loss + gradient at the initial guess agree to 1e-4 relative or better | Loss 5.8e-7, gradient 2.3e-7 | **Held** |
| Parameters after 800 iterations agree to 1e-3 relative or better | 2.2e-6 | **Held** |
| CPU faster at 8 trajectories | CPU 72.4 ms, GPU 89.2 ms (GPU 0.81×) | **Held** |
| GPU faster from a few hundred trajectories up, gap growing | 1.71× at 512, 5.72× at 4,096, 14.6× at 32,768 | **Held** |
| Crossover between 64 and 512 trajectories | 64: GPU 0.90×; 512: GPU 1.71× | **Held** |

One thing the prediction did not cover: the **actual pendulum calibration (8 trajectories) is slower on the
GPU**: 70.8 s vs 59.1 s on the VM's CPU. At 8 trajectories each of the ~2,000 launches per iteration does almost no
work, so launch overhead decides. The GPU time is nearly flat from 8 to 4,096 trajectories (86–95 ms), which
is that overhead.

The VM's CPU is not the Mac's CPU. The CPU column compares the GPU with the CPU of the same machine, not with
the laptop the headline numbers came from.

## W4 — Calibrated vs uncalibrated controllers over 10 seeds (exploratory, no prediction)

Results: `results/controller_seeds.md` / `.csv`.

| Controller | Exact model | ±50% parameter error (mean of 10 draws) |
| --- | ---: | ---: |
| Trained on calibrated model | 95.8 ± 0.9% | 90.9 ± 3.8% |
| Trained on uncalibrated guess | 100.0 ± 0.0% | 99.7 ± 0.4% |
| LQR on calibrated model | 96.9 ± 0.8% | 92.3 ± 3.2% |
| LQR on uncalibrated guess | 99.9 ± 0.2% | 99.5 ± 0.4% |

The uncalibrated design did at least as well as the calibrated one **in 10 of 10 seeds**, for both controllers,
on the exact model and at ±50% error (mean gaps 3.0–8.8 points). The original single-run result was not one
lucky draw. The explanation in the README (the guess overestimates pole length and cart mass, which acts as a
robustness margin) was not tested further here.
