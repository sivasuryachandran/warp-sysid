# Calibrated vs uncalibrated controllers over seeds (W4)

10 seeds; each draws new training starts, test starts and ±50% parameter errors (10 draws). Success = balanced (|θ| < 0.21 rad) and on the track (|x| < 2.4 m) for 5 s, on 200 held-out starts.

| Controller | Exact model: mean ± std | min – max | ±50% error, mean of draws: mean ± std | min – max | ±50%, worst draw: mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| trained_calibrated | 95.8 ± 0.9% | 95.0 – 97.5% | 90.9 ± 3.8% | 85.4 – 97.8% | 62.6% |
| trained_uncalibrated | 100.0 ± 0.0% | 100.0 – 100.0% | 99.7 ± 0.4% | 98.8 – 100.0% | 97.1% |
| lqr_calibrated | 96.9 ± 0.8% | 95.5 – 98.0% | 92.3 ± 3.2% | 88.3 – 98.8% | 74.9% |
| lqr_uncalibrated | 99.9 ± 0.2% | 99.5 – 100.0% | 99.5 ± 0.4% | 98.8 – 100.0% | 97.8% |

Per seed: does the uncalibrated design do at least as well as the calibrated one?

- trained, exact model: uncalibrated ≥ calibrated in 10 of 10 seeds; mean difference +4.2 points.
- trained, ±50% error: uncalibrated ≥ calibrated in 10 of 10 seeds; mean difference +8.8 points.
- lqr, exact model: uncalibrated ≥ calibrated in 10 of 10 seeds; mean difference +3.0 points.
- lqr, ±50% error: uncalibrated ≥ calibrated in 10 of 10 seeds; mean difference +7.2 points.

The original single run (controller_sensitivity.py): trained 97.5% (calibrated) vs 100% (uncalibrated) on the exact model; 91.2% vs 99.6% mean at ±50%.
