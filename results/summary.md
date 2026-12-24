| Arm | n | Test acc. mean ± std (%) | 95% CI | Train s / run | Diverged | Tuning: best val / median val (12 trials) |
|---|---|---|---|---|---|---|
| hadamard | 10 | 89.30 ± 0.25 | [89.12, 89.48] | 393 | 0 | 89.04 / 87.52 |
| hadamard_nobn | 10 | 87.80 ± 0.22 | [87.65, 87.96] | 345 | 0 | 87.38 / 86.48 |
| kaiming | 10 | 89.06 ± 0.20 | [88.92, 89.21] | 405 | 0 | 88.82 / 87.37 |
| kaiming_nobn | 10 | 87.72 ± 0.26 | [87.54, 87.90] | 358 | 0 | 87.30 / 80.68 |
| orthogonal | 10 | 89.29 ± 0.18 | [89.16, 89.42] | 374 | 0 | 89.06 / 85.28 |
| orthogonal_nobn | 10 | 87.43 ± 0.27 | [87.24, 87.62] | 349 | 0 | 86.86 / 82.32 |

Treatment minus baseline (accuracy points; Welch; Holm over 4 comparisons; TOST margin ±1.0 pp)

| Arm | Δ (pp) | 95% CI | Cohen's d | p (raw) | p (Holm) | p (TOST) | Equivalent? |
|---|---|---|---|---|---|---|---|
| orthogonal_vs_kaiming | +0.23 | [+0.05, +0.41] | +1.18 | 0.0164 | 0.0654 | 0.0000 | yes |
| hadamard_vs_kaiming | +0.24 | [+0.02, +0.45] | +1.05 | 0.0315 | 0.0690 | 0.0000 | yes |
| orthogonal_nobn_vs_kaiming_nobn | -0.29 | [-0.54, -0.04] | -1.11 | 0.0230 | 0.0690 | 0.0000 | yes |
| hadamard_nobn_vs_kaiming_nobn | +0.08 | [-0.14, +0.31] | +0.34 | 0.4515 | 0.4515 | 0.0000 | yes |

Control (exploratory): treatment trained with the baseline's tuned configuration, minus baseline (same BatchNorm setting)

| Arm (baseline config) | mean ± std (%) | Δ vs baseline (pp) | 95% CI | Cohen's d | p (raw) | p (TOST) | Equivalent? |
|---|---|---|---|---|---|---|---|
| hadamard_nobn | 87.73 ± 0.16 | +0.01 | [-0.20, +0.21] | +0.03 | 0.9424 | 0.0000 | yes |
| hadamard | 89.34 ± 0.13 | +0.28 | [+0.12, +0.43] | +1.64 | 0.0021 | 0.0000 | yes |
| orthogonal_nobn | 87.68 ± 0.24 | -0.04 | [-0.28, +0.19] | -0.18 | 0.6954 | 0.0000 | yes |
| orthogonal | 89.13 ± 0.13 | +0.07 | [-0.09, +0.23] | +0.42 | 0.3640 | 0.0000 | yes |
