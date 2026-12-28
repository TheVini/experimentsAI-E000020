# E000020-r2 — Hadamard and orthogonal convolution initializations vs He initialization on a CIFAR-10 CNN, revised version

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000020 |
| Techniques | orthogonal initialization, Hadamard initialization, He initialization |
| References | [1], [2], [3], [4], [5], [6], [7] |
| Pros / cons | + Orthogonal and Hadamard initializations stay equivalent to He within 1.0 pp in all four comparisons under a stricter, matched-tuning protocol; The v1 shift with BatchNorm (+0.5 pp) shrinks to +0.23 pp and is no longer Holm-significant, so it is not evidence of a real benefit; A control that trains the treatments with the baseline's tuned configuration isolates the initialization: shifts of -0.04 to +0.28 pp, all equivalent; Hadamard kernels perform like orthogonal ones with entries in a single magnitude / − No accuracy gain: the BatchNorm-free network is not rescued by either initialization; Shallow four-conv network on one dataset (CIFAR-10): says nothing about deep plain networks, where orthogonal initializations are reported to help; Only the conv kernels were initialized this way; head and classifier use one scheme in all arms; Hadamard kernels are truncated and randomized, so rows are only approximately orthogonal when fan-in is not a power of two |
| Potential benefits | Cheap structured initializations at no accuracy cost in shallow CNNs; a reminder that single-seed tuning can manufacture small shifts |
| Processing time | 17:11:09 |
| Conclusion | Version 1 is replicated under the stricter protocol (independent tuning draws per arm at 30 epochs, 3 tuning seeds): orthogonal and randomized-Hadamard convolution initializations are statistically equivalent to He initialization within +-1.0 pp, with and without BatchNorm, in all four comparisons (4 of 4 verdicts agree with v1). The small shifts of v1 shrink and none is Holm-significant any more (+0.23 and +0.24 pp with BatchNorm, -0.29 and +0.08 pp without), consistent with the v1 weight-decay confound. |
| Concluded on | 2026-12-24 |
| Fields that may benefit | neural network initialization, image classification |
| Relevance at conclusion | 2.13N 1 · E 3.5 · R 3 · T 1.25 · A 1.5 · C 2 |
| Relevance at last commit | 2.13N 1 · E 3.5 · R 3 · T 1.25 · A 1.5 · C 2 |
| DOI (Zenodo) | [10.5281/zenodo.25606086](https://doi.org/10.5281/zenodo.25606086) (all versions); v1.0.1: [10.5281/zenodo.25701652](https://doi.org/10.5281/zenodo.25701652); v1.0.0: [10.5281/zenodo.25606087](https://doi.org/10.5281/zenodo.25606087) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000020](https://huggingface.co/datasets/Vigomba/experimentsAI-E000020) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

> This is revision 2 of the experiment (`E000020-r2`): it was rerun with a revised protocol (independent tuning draws per arm, tuning as long as the final stage, a replication criterion fixed before the first run). The first version was never published in a public repository.

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

> **ERS re-scored on 2026-12-27:** ERS at conclusion 2.25 to 2.13 (N 1.5 to 1.0). Results, code and data are unchanged; only the relevance score was revised after a review of identical score vectors (see section 5 and `experiment.yaml`, `rescored_on`). The six components (N novelty, E evidence, R reproducibility, T readiness, A applicability, C timeliness) are shown under each ERS in the tables.

Status: **concluded** · Concluded on: 2026-12-24 · ERS at conclusion: 2.13 · ERS at last commit: 2.13 · Total processing time: 17:11:08 (sum of all run durations in `logs/runs.jsonl`, smoke tests included) · Revised version (r2) of E000020, whose results stay unchanged as version 1 · Plan pre-registered by commit `b4f2e91` (pushed to `origin/exp/E000020-r2` before the first tuning or final run).

## Why this revision exists

Version 1 (E000020) stays unchanged. The critical review of 2026-12-22 (`docs/rigor-checklist.md`) found that tuning chose a different weight decay for the baseline and for the treatments, so the +0.5 pp with BatchNorm cannot be attributed to the initialization alone, and that tuning used one seed, shared draws and a 15-epoch proxy for 30-epoch final runs. This revision keeps the question, the six arms and the hypotheses, and changes the tuning protocol: **independent** random draws per arm, tuning as long as the final runs (30 epochs) and **3 tuning seeds** (all 12 trials with seed 1000; the best 3 trials per arm re-run with seeds 1001 and 1002 on their own validation splits; winner by mean validation accuracy). Because each arm still tunes its own weight decay, a second, **pre-registered control** isolates the initialization: each treatment arm is also trained with the *baseline's* tuned configuration (same lr, weight decay and head multiplier as `kaiming` of the same BatchNorm setting), 10 seeds, reported next to the main result.

**Replication criterion (decided now):** version 1 is *replicated* if the confirmatory verdict (difference / equivalent / inconclusive, rule in 2.5) agrees with v1 in at least 3 of the 4 comparisons (v1: all four *equivalent* within ±1 pp). The comparison with v1 is reported either way; the control is exploratory and does not enter the criterion.

## 1. Intention and hypothesis

Orthogonal initialization preserves signal norms through depth and is reported to help deep networks, mostly without normalization [1, 2]; Hadamard matrices are orthogonal, ±1-valued and cheap to store and apply, and we found no study of Hadamard-initialized convolutions. In a small CNN with BatchNorm the effect of the kernel initialization is expected to be small, and without BatchNorm it should matter more. We test both settings.

- **H1 (one confirmatory family of 4, Holm over all 4):** CIFAR-10 test accuracy of orthogonal-initialized (`orthogonal`) and Hadamard-initialized (`hadamard`) CNNs differs from He-initialized CNNs (`kaiming`) by at least **1.0 pp**, in the BatchNorm network (2 comparisons) and in the BatchNorm-free network (`*_nobn`, 2 comparisons); two-sided.
- **H0 (equivalence version):** a difference of 1.0 pp or more is rejected only if TOST at α = 0.05 (margin ±1.0 pp) shows the true difference lies inside it; otherwise "inconclusive".
- **Exploratory (not corrected):** `hadamard` vs `orthogonal`; seconds per run; tuned learning rates; share of diverged tuning trials per arm.
- **Pre-registered on 2026-12-23** by the commit named in `experiment.yaml` (`hypothesis.preregistered_commit`), pushed to `origin/exp/E000020-r2` before any tuning or final run (a one-epoch smoke test per arm may precede it; logged and counted; accuracy unused).

## 2. Methodology

### 2.1 Data
CIFAR-10 (Krizhevsky 2009), 50k train / 10k test, torchvision files copied from E000007's local `data/` folder (no new download). Per-channel standardization, random crop (reflect-pad 4) + horizontal flip on GPU. Tuning on a 45k/5k split (permutation seed 12345 for tuning seed 1000, 12346 and 12347 for the confirmation seeds); final runs on the full 50k train, evaluated once on the 10k test set after the last epoch.

### 2.2 Model and arms
E000007's full-precision CNN: conv 64-64-128-128 (3×3, ReLU, 2×2 max-pool after blocks 2-4), global average pooling, two head linears of width 256 (ReLU), classifier; about 0.55M parameters. BatchNorm after every conv and head linear (arms without suffix) or none (`*_nobn`, convs have biases). Head linears and classifier use E000007's initialization (normal, std = tuned multiplier / √fan_in) in **every** arm; only the four conv kernels differ:

| Arm | Conv kernel initialization (kernel viewed as an out × (in·9) matrix) |
|---|---|
| `kaiming` / `kaiming_nobn` | He normal, fan-in, ReLU gain: std √(2 / fan_in) |
| `orthogonal` / `orthogonal_nobn` | `torch.nn.init.orthogonal_` with gain √2 (rows or columns orthonormal × √2) |
| `hadamard` / `hadamard_nobn` | randomized Hadamard: rows of a Sylvester Hadamard matrix of order m = next power of two ≥ fan_in, columns randomly permuted and truncated to fan_in, rows multiplied by random signs, rows reused with fresh permutations if out > m; scaled by √(2 / fan_in). Rows have norm² 2 as in the other two schemes; truncation (fan_in = 27, 576, 576, 1 152 are not powers of two) makes rows only approximately orthogonal when fan_in < m |

The permutation and signs come from a generator seeded by the run seed, so each seed has its own initialization.

### 2.3 Training and tuning
AdamW + OneCycle (15% warm-up), batch 256, bf16, channels-last; 30 epochs for tuning and for final runs (v1 tuned for 15). **12 random-search trials per arm with independent draws** (each arm has its own random stream; sampler seed 20261223; v1 shared trial *i* across arms): lr log-U[3e-4, 0.01], weight decay log-U[1e-5, 0.1], head init multiplier log-U[0.1, 3]; the 12 trials run with tuning seed 1000; the best 3 trials per arm are re-run with seeds 1001 and 1002 (own validation splits) and the winner is the best mean validation accuracy over the 3 seeds. Each arm tunes its own weight decay, so the comparison is between initializations each at its own tuned setting (v1 also did this; the weight decay of each arm is reported). Final runs: seeds 0-9 with the best configuration per arm. Diverged runs are scored at chance (10%) and counted.

### 2.4 Metrics
**Primary (one):** CIFAR-10 test accuracy (%) after the last epoch. **Secondary:** seconds per run, divergences, tuning spread.

### 2.5 Statistics
Per arm: mean ± std, 95% t-interval. Confirmatory (treatment minus its `kaiming` baseline of the same BatchNorm setting): Welch two-sided, 95% CI, Cohen's d (pooled SD), Holm over 4, TOST margin ±1.0 pp. Rule fixed in advance: Holm-significant and |Δ| ≥ 1.0 pp → difference; TOST significant → equivalent; neither → inconclusive. Every run is in `logs/runs.jsonl`; no run is discarded.

### 2.6 Reproduce
```bash
cd experiments/E000020-r2-hadamard-orthogonal-init
uv sync --frozen && bash scripts/reproduce.sh
```
Downloads CIFAR-10 (about 163 MB) on first use if `data/` is absent.

### 2.7 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12; torch 2.16.0 (see `uv.lock`). Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`), following the pre-registered plan without deviations. CIFAR-10 test accuracy after the last epoch, 10 seeds per arm, 12 independent tuning trials per arm at 30 epochs (best 3 confirmed with 3 tuning seeds), no diverged runs. Seconds per run are for a GPU shared with up to three other jobs.

### 3.1 Main result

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

**Replication check (pre-registered):** version 1 found all four comparisons *equivalent* within +-1.0 pp. Here all four are again *equivalent* (TOST p < 1e-4 in every row), so 4 of 4 verdicts agree and the criterion (at least 3 of 4) is met: **replicated**. What changed is the size of the shifts: with BatchNorm +0.56 and +0.50 pp in v1 against +0.23 and +0.24 pp here, and none of the four is Holm-significant now (v1 had three of four significant at Holm p < 0.01).

| Comparison | v1 shift (pp) | r2 shift (pp) | verdict v1 | verdict r2 | agree |
|---|---|---|---|---|---|
| orthogonal vs kaiming (BatchNorm) | +0.56 | +0.23 | equivalent | equivalent | yes |
| hadamard vs kaiming (BatchNorm) | +0.50 | +0.24 | equivalent | equivalent | yes |
| orthogonal_nobn vs kaiming_nobn | -0.35 | -0.29 | equivalent | equivalent | yes |
| hadamard_nobn vs kaiming_nobn | -0.19 | +0.08 | equivalent | equivalent | yes |

### 3.2 Exploratory (not corrected)

Control (exploratory): treatment trained with the baseline's tuned configuration, minus baseline (same BatchNorm setting)

| Arm (baseline config) | mean ± std (%) | Δ vs baseline (pp) | 95% CI | Cohen's d | p (raw) | p (TOST) | Equivalent? |
|---|---|---|---|---|---|---|---|
| hadamard_nobn | 87.73 ± 0.16 | +0.01 | [-0.20, +0.21] | +0.03 | 0.9424 | 0.0000 | yes |
| hadamard | 89.34 ± 0.13 | +0.28 | [+0.12, +0.43] | +1.64 | 0.0021 | 0.0000 | yes |
| orthogonal_nobn | 87.68 ± 0.24 | -0.04 | [-0.28, +0.19] | -0.18 | 0.6954 | 0.0000 | yes |
| orthogonal | 89.13 ± 0.13 | +0.07 | [-0.09, +0.23] | +0.42 | 0.3640 | 0.0000 | yes |

- **Control reading:** training each treatment with the baseline's tuned configuration moves the BatchNorm shifts to +0.28 pp (Hadamard, uncorrected p = 0.002) and +0.07 pp (orthogonal, p = 0.36) and the BatchNorm-free shifts to +0.01 and -0.04 pp; all are equivalent within +-1.0 pp, and the largest is below 0.3 pp.
- **Hadamard vs orthogonal (exploratory, Welch, uncorrected):** with BatchNorm: +0.01 pp (Welch p = 0.91, n = 10 and 10); without BatchNorm: +0.37 pp (95% CI [+0.14, +0.60], Welch p = 0.003, n = 10 and 10). Indistinguishable with BatchNorm; without it Hadamard is 0.37 pp above orthogonal (uncorrected, post hoc, well inside the 1.0 pp margin).
- **BatchNorm:** removing BatchNorm costs about 1.5-2.2 pp in every initialization; the initialization did not make the BatchNorm-free network competitive.
- No arm diverged in tuning or final runs.

### 3.3 Negative and unexpected findings
- The +0.5 pp gain with BatchNorm of version 1 does not reproduce: it falls to +0.23 pp and is no longer Holm-significant, which supports the v1 reading that it was confounded with the tuned weight decay.
- Without BatchNorm, where initialization is expected to matter most, neither orthogonal nor Hadamard was better than He (-0.29 and +0.08 pp).

### 3.4 Threats to validity
- **What the seeds vary.** The 10 final seeds vary the initialization (including the Hadamard permutations and signs), data order and augmentation on the one standard CIFAR-10 train/test split; the intervals describe training randomness, not sampling of the data. The tuning seeds vary the same things.
- **Tuning.** 12 independent trials per arm at the full 30 epochs, but only the best 3 per arm are confirmed with 3 tuning seeds (a screening design chosen to bound the cost). Independent draws mean arms can land at different hyperparameter quality by chance; the control with the baseline's configuration removes that for the three treatments.
- **Scope.** One small CNN (about 0.55M parameters), one dataset (CIFAR-10), AdamW, bf16, a fixed 30-epoch schedule; conclusions apply to this setting only, not to deeper networks or other optimizers.
- **Pre-registration.** Plan committed and pushed before the first run; hash in `experiment.yaml`.
- **Replication.** A result that differs from v1 is reported as such, with both versions kept.
- **Results-time caveats.** The control is exploratory and uncorrected; seconds per run depend on a shared GPU; the Hadamard-vs-orthogonal contrast was computed after the fact.

### 3.5 Findings registered
- **F-096 (null):** BatchNorm network: orthogonal +0.23 pp, Hadamard +0.24 pp vs He, both equivalent within 1.0 pp, shifts no longer Holm-significant; supersedes F-050.
- **F-097 (null):** BatchNorm-free network: -0.29 and +0.08 pp, both equivalent; control with the baseline's configuration -0.04 to +0.28 pp; supersedes F-051.

## 4. Paper draft

**Abstract.** Version 1 found orthogonal and randomized-Hadamard initialization of convolution kernels equivalent to He initialization within 1.0 pp on a CIFAR-10 CNN, with a small shift confounded by tuning. With independent tuning draws at 30 epochs, three tuning seeds and a baseline-configuration control, all four comparisons are again equivalent within +-1.0 pp (TOST p < 1e-4); the shifts are +0.23 and +0.24 pp with BatchNorm and -0.29 and +0.08 pp without, none Holm-significant, and the control gives -0.04 to +0.28 pp.

**Discussion.** The equivalence verdicts replicate. The positive shift with BatchNorm seen in v1 shrinks by about half and loses Holm significance, which fits the earlier warning that the tuned weight decay differed between arms. In a shallow four-convolution network the kernel initialization is washed out by normalization and by the optimizer, and the BatchNorm-free network is not rescued by structured initializations.

**Conclusion.** In this shallow CNN, choose the initialization by cost or convenience: orthogonal and randomized-Hadamard kernels are interchangeable with He within 1.0 pp. Deep plain networks, where orthogonal initializations are reported to help, remain untested here.

## 5. Relevance score

Both dates: 2026-12-24. ERS = **2.13** (N 1.0, E 3.5, R 3.0, TRL 3 -> T 1.25, A 1.5, C 2.0). Re-scored on 2026-12-27 (was 2.25): N novelty 1.5 to 1.0.

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 1.0 | Orthogonal initialization is classic; the 2026-12-24 searches (snippet-level) found a Hadamard-transform initialization scheme (Zhao et al. 2022, cited in arXiv:2505.12909), a Walsh-matrix initializer and Delta-Orthogonal kernels for very deep CNNs, but no study of randomized-Hadamard convolution kernels against orthogonal and He in a shallow BatchNorm and BatchNorm-free CNN with equivalence tests. Re-scored on 2026-12-27 from 1.5 to 1.0: the searches found a Hadamard-transform initialization scheme, a Walsh-matrix initializer and orthogonal kernels, so only the equivalence test on a shallow CNN is new, which is a known method on a new setting (anchor 1). Re-scored on 2026-12-27 from 1.5 to 1.0: the searches found a Hadamard-transform initialization scheme, a Walsh-matrix initializer and orthogonal kernels, so only the equivalence test on a shallow CNN is new, which is a known method on a new setting (anchor 1). |
| E evidence | 3.5 | 10 seeds per arm, six arms, 12 independent tuning trials per arm at 30 epochs with 3 tuning seeds, Holm over 4 and TOST margin 1.0 pp; equivalence is confirmed in all four comparisons (TOST p < 1e-4) and replicates version 1 (4 of 4 verdicts agree); the shifts are +0.23, +0.24, -0.29 and +0.08 pp (d between -1.11 and +1.05, Holm p between 0.065 and 0.45); a control with the baseline configuration gives -0.04 to +0.28 pp. Limits: one small shallow network, one dataset. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first run (commit b4f2e91), seeded Hadamard permutations, CIFAR-10 from torchvision; about 17 h of summed run time on one consumer GPU shared with other jobs; one-command script, but not run from a clean clone and not bit-deterministic. |
| T readiness | TRL 3 (T = 1.25) | Experimental proof of concept on a small CNN. |
| A applicability | 1.5 | Directly usable as a practical rule: with BatchNorm in a shallow CNN, initialization scheme can be chosen for cost or convenience, and there is no accuracy gain to expect (practical limit: deep plain networks were not tested). |
| C timeliness | 2.0 | Initialization schemes are a mature topic, with some 2025 activity on structured and transform-based initializations. |

Search queries: "{SQ[0]}"; "{SQ[1]}".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: PASS

`tools/validate_ers.py` run on 2026-12-27: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000018 | 1.0 | 3.5 | 3.0 | 3 | 1.25 | 2.0 | 2.5 | 2.25 |
| E000018-r2 | 1.0 | 3.5 | 3.0 | 3 | 1.25 | 1.5 | 2.5 | 2.18 |
| E000019 | 1.0 | 3.5 | 2.5 | 3 | 1.25 | 2.5 | 2.0 | 2.20 |
| E000019-r2 | 1.0 | 3.0 | 3.0 | 3 | 1.25 | 2.0 | 2.5 | 2.13 |
| E000020 | 1.5 | 4.0 | 2.5 | 3 | 1.25 | 1.5 | 2.0 | 2.30 |
| **E000020-r2 (this)** | 1.0 | 3.5 | 3.0 | 3 | 1.25 | 1.5 | 2.0 | 2.13 |

No failure and no warning.

<!-- END:ers-validation -->

## 6. References
See `experiment.yaml`; same references as E000020.
