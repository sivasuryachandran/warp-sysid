# Contact calibration run to convergence (W1)

Same data and settings as the headline contact fit; up to 3000 iterations with the stop rule "|change| / value < 0.0001 over 100 iterations, for both k and c".

| | Value |
| --- | --- |
| Stopped | early, at iteration 862 |
| k (true 5,000 N/m) | 5000.22 (+0.004%) |
| c (true 2.0 N·s/m) | 2.00009 (+0.005%) |
| k error at iteration 400 (the headline run) | +1.228% |
| k within 0.1% of its final value from iteration | 616 |
| c within 0.1% of its final value from iteration | 554 |
| k within 0.5% of the true value from iteration | 487 |
| Final loss | 9.9861e-09 |
| Noise variance σ² | 1.0e-08 |
| Loss at the true parameters (same data) | 9.9871e-09 |
| Final loss ÷ σ² | 0.999 |
| Final loss ÷ loss at truth | 0.9999 |
| Time | 45 s |
