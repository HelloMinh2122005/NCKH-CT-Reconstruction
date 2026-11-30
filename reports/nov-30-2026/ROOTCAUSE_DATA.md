# Data-side root cause: why SOLAR_DualMamba is not the best, and where it is best

Run `20261130-solar-rootcause`, phd-experiment-analyst, 2026-11-30. All numbers are from HPC-UIT logs and per-slice CSVs only (no legacy numbers).

- **Setup.** AAPM 55/1/4 split: 8218 train slices, 133 val slices (L110), 757 test slices from L058, L064, L094 and L107. Seed 42 and a single run per model, 30 epochs, MIG 2g.35gb.
- **Test provenance.** 90° main `hpc-uit:136448`; 120° main `hpc-uit:142523`; ablation 90° `hpc-uit:141770`; ablation b 120° `hpc-uit:143289`.
- **Train and FBP provenance.** Train job IDs are listed in `report-2026-11-30/benchmark_results.csv`. FBP is `hpc-uit:10432` (90°) and `hpc-uit:42456` (120°).
- **Unit of inference.** The patient (n = 4). Per-slice figures are descriptive only: slices are nested in 4 patients, so any per-slice test would be pseudo-replication. No p-values are reported and no significance is claimed.

Reproduce:
1. `python3 parse_train_logs.py --out train_dynamics.csv --info-out train_run_info.csv`
2. `python3 parse_step_losses.py <train .out logs> > step_loss_summary.csv`
3. `<python with pandas, scipy 1.18, statsmodels> rootcause_analysis.py`

All tables are in `rootcause_tables/`, and the full text dump is `rootcause_analysis_output.txt`.

## 0. Summary (five findings)
1. **SOLAR loses to the strongest baseline on every patient at both angles. No slice subset reverses this.**
   - Per-patient ΔPSNR (SOLAR − RegFormer): −0.34 ± 0.16 dB (0/4) at 90° and −1.71 ± 0.28 dB (0/4) at 120°.
   - ΔPSNR (SOLAR − LEARN) at 120°: −1.72 ± 0.41 dB (0/4).
   - SOLAR wins on 29.9 % of slices at 90° and on 5.3 % at 120°.
   - No patient, slice-position bin or difficulty quintile has a positive mean Δ (§2).
2. **SOLAR's deficit is concentrated on the hardest slices.**
   - Difficulty proxy: DuDoTrans PSNR, independent of both models.
   - At 90°, mean Δ is −0.74 dB in the hardest quintile and −0.16 dB in the easiest.
   - At 120°, mean Δ is −2.6 to −3.1 dB in the hardest quintile and −1.1 to −1.4 dB in the easiest.
3. **SOLAR does not over-fit. It fits the training set less well than the baselines, and the gap grows at 120°.**
   - Median train step loss, SOLAR vs RegFormer: 1.04 dB higher at 90° and 1.75 dB higher at 120°.
   - The same quantity vs LEARN at 120° is 2.08 dB higher.
   - SOLAR's train loss ≈ its val loss.
   - Its test deficit at 120° (1.71 dB) is about the same size as this train-fit deficit.
4. **The sinogram-branch variants have heavy-tailed loss spikes early in training.**
   - Affected: full SOLAR and ablations b, c, d. The spikes appear in epochs 0–8: about 3–8 % of steps exceed 10× the median step loss, with maxima of 0.3–102.
   - These spikes produce the "train ≫ val" epochs (ep5: 0.00595 vs 0.00113).
   - Ablation a (no branch), RegFormer and LEARN show no such tail.
5. **Validation cannot rank SOLAR against the baselines.**
   - SOLAR's val_psnr uses `data_range=1.0`; baselines use the per-slice min–max range. On the test slices this convention offsets SOLAR by +0.44 dB on average (+0.29 to +0.65 dB per patient).
   - val_psnr fluctuates by 0.14–0.65 dB (std over epochs 20–29) on the single val patient.
   - So "32.0122 vs 32.0065" is not a like-for-like comparison.

**Where SOLAR is best.** SOLAR is best only against weaker comparators:
- vs LEARN at 90°: +1.40 ± 0.39 dB, 4/4, 97.9 % of slices. This LEARN run diverged and is evaluated at its epoch-8 checkpoint.
- vs DuDoTrans: +8.00 dB at 90° and +8.27 dB at 120°, 4/4.
- vs FBP.
- vs all of its own ablations at 90° (abl-a wins 1/4 patients).

**Cost.** SOLAR has 19 % of RegFormer's parameters (225K vs 1.2M) for −0.34 dB at 90°. It takes 2.2× RegFormer's time per epoch.

## 1. Main numbers (mean ± std over 4 patients, ddof = 1)
| angle | method | PSNR (dB) | SSIM | RMSE | provenance |
|:--|:--|--:|--:|--:|:--|
| 90 | FBP | 12.27 ± 0.16 | 0.5008 ± 0.0954 | 0.2894 ± 0.0108 | hpc-uit:10432 |
| 90 | LEARN | 28.91 ± 1.59 | 0.8669 ± 0.0109 | 0.0361 ± 0.0072 | hpc-uit:136448 |
| 90 | RegFormer | 30.65 ± 1.77 | 0.8867 ± 0.0207 | 0.0295 ± 0.0061 | hpc-uit:136448 |
| 90 | DuDoTrans | 22.31 ± 0.81 | 0.6883 ± 0.0224 | 0.0900 ± 0.0088 | hpc-uit:136448 |
| 90 | SOLAR_DualMamba | 30.31 ± 1.80 | 0.8685 ± 0.0202 | 0.0307 ± 0.0064 | hpc-uit:136448 |
| 120 | FBP | 13.90 ± 0.62 | 0.5426 ± 0.0844 | 0.2189 ± 0.0192 | hpc-uit:42456 |
| 120 | LEARN | 34.88 ± 1.92 | 0.9364 ± 0.0101 | 0.0181 ± 0.0038 | hpc-uit:142523 |
| 120 | RegFormer | 34.87 ± 2.05 | 0.9398 ± 0.0052 | 0.0182 ± 0.0040 | hpc-uit:142523 |
| 120 | DuDoTrans | 24.89 ± 0.80 | 0.7269 ± 0.0243 | 0.0630 ± 0.0086 | hpc-uit:142523 |
| 120 | SOLAR_DualMamba | 33.16 ± 1.79 | 0.9047 ± 0.0222 | 0.0223 ± 0.0043 | hpc-uit:142523 |

How the numbers were checked:
- Per-patient means recomputed from the CSVs match the test-log tables (max |diff| 5.2e-5, which is log rounding).
- The 120° rows in `136448` are identical to those in `142523` (max |diff| 0), so 120° is cited as `142523`.
- The std here is ddof = 1, so it is larger than the std in the test-log headlines, which use ddof = 0. Example: RegFormer 90° is 1.77 here and 1.54 in the log.

At 120°, LEARN and RegFormer are tied in PSNR: RegFormer − LEARN = −0.01 ± 0.36 dB, 2/4. RegFormer is ahead in SSIM: +0.0034, 3/4. Both are therefore used as reference at 120°.

## 2. Per-slice paired ΔPSNR (descriptive; pseudo-replication)
| angle | comparison | median Δ | IQR [q1, q3] | % slices SOLAR wins | per-patient % wins (L058/L064/L094/L107) |
|:--|:--|--:|:--|--:|:--|
| 90 | SOLAR − RegFormer | −0.33 | [−0.78, +0.09] | 29.9 | 33.8 / 25.8 / 38.2 / 24.3 |
| 90 | SOLAR − LEARN | +1.25 | [+0.80, +1.81] | 97.9 | 100 / 96.7 / 100 / 95.5 |
| 120 | SOLAR − RegFormer | −1.52 | [−2.32, −0.97] | 5.3 | 6.7 / 3.3 / 5.1 / 5.9 |
| 120 | SOLAR − LEARN | −1.60 | [−2.30, −0.95] | 5.8 | 11.0 / 9.1 / 0.7 / 0.5 |

**Patient effect.** At 90° the deficit vs RegFormer is smallest on L094 (−0.17 dB, IQR 0.58) and L058 (−0.23 dB). It is largest on L064 (−0.49) and L107 (−0.46). At 120° the patient ordering changes: the deficit vs RegFormer is largest on L094 (−2.00 dB). The per-slice Δ at 90° and Δ at 120° on the same slices have Spearman ρ = 0.30 (within-patient 0.09–0.41). This is only partial persistence: the slices where SOLAR loses at 90° are only weakly the same slices at 120°.

## 3. Conditions where SOLAR beats the strongest baseline
### 3.1 By slice position: not interpretable
**slice_idx is not anatomical order.**
- Lag-1 autocorrelation of PSNR along slice_idx is −0.27 to +0.04 for every method, patient and angle. Adjacent 3 mm slices in anatomical order would give strongly positive values. Table: `lag_1_autocorrelation_of_psnr_along_slice_idx_order_check.csv`.
- In the code, slice_idx is the 1-based rank of the file names in the sorted TCIA zip listing (`scripts/download_aapm_from_manifest.py:101-106`, `:150-153`).
- Hypothesis: the listing is sorted by UID or name rather than by table position. Checking this needs the DICOM `InstanceNumber`/`SliceLocation` (hpc-operator, server side).

The position bins (0–20 % … 80–100 %) show a flat deficit: at 90° the mean is −0.27 to −0.40 dB and no bin has a positive mean for any patient. Given the ordering problem, this says nothing about anatomy.

### 3.2 By difficulty
FBP per-slice values exist in the logs for only 8 slices per angle, so the FBP proxy is anecdotal (n = 8). Three per-slice proxies were used instead:
- (i) **DuDoTrans PSNR.** A third model, independent of both compared methods. This is the preferred proxy.
- (ii) **The mean of the two compared PSNRs** (Bland–Altman style).
- (iii) **The baseline's own PSNR**, as requested. It is biased by regression to the mean, because the baseline's noise enters both the proxy and Δ.

Pooled quintiles of ΔPSNR (SOLAR − baseline), proxy (i):

| angle, baseline | Q1 (hardest) | Q2 | Q3 | Q4 | Q5 (easiest) | % wins Q1 → Q5 |
|:--|--:|--:|--:|--:|--:|:--|
| 90, RegFormer | −0.74 | −0.45 | −0.23 | −0.17 | −0.16 | 19 / 28 / 33 / 39 / 30 |
| 120, LEARN | −3.07 | −1.39 | −1.23 | −1.49 | −1.44 | 0 / 11 / 11 / 8 / 0 |
| 120, RegFormer | −2.63 | −1.62 | −1.68 | −1.32 | −1.13 | 0 / 3 / 7 / 11 / 5 |

Descriptive OLS of Δ on proxy (i):

| angle, baseline | slope, pooled | R², pooled | slope, within patient | R², within patient |
|:--|--:|--:|--:|--:|
| 90, RegFormer | +0.089 dB per dB | 0.08 | +0.108 | 0.11 |
| 120, LEARN | +0.22 | 0.21 | +0.27 | 0.32 |
| 120, RegFormer | +0.19 | 0.19 | +0.22 | 0.27 |

The other two proxies:
- **Proxy (ii)** gives a U-shape at 90°: −0.60 (Q1), −0.11 (Q4), −0.33 (Q5).
- **Proxy (iii)** gives an almost flat profile at 90° (slope +0.005, R² < 0.001) and the most negative bins at both ends.
- In both, no bin is positive.

Within-patient quintiles give the same picture (`dpsnr_by_difficulty_quintile_within_patient.csv`).

**Conclusion.** No condition was found in which SOLAR beats RegFormer at 90°, or either baseline at 120°, on average. The deficit is smallest on the easier slices and on L094/L058 at 90°. There it shrinks to about −0.16 dB, and SOLAR wins 30–39 % of slices. That is the closest SOLAR comes to parity.

## 4. PSNR vs SSIM trade-off
| angle | comparison | ΔPSNR (k/4) | ΔSSIM (k/4) | % slices SSIM win | % slices PSNR win but SSIM loss |
|:--|:--|:--|:--|--:|--:|
| 90 | SOLAR − RegFormer | −0.34 (0/4) | −0.0182 ± 0.0022 (0/4) | 2.5 | 27.3 |
| 90 | SOLAR − LEARN | +1.40 (4/4) | +0.0017 ± 0.0127 (3/4) | 72.7 | 25.9 |
| 120 | SOLAR − RegFormer | −1.71 (0/4) | −0.0351 ± 0.0178 (0/4) | 0.1 | 5.3 |
| 120 | SOLAR − LEARN | −1.72 (0/4) | −0.0317 ± 0.0128 (0/4) | 0.0 | 5.8 |

**The SSIM deficit is more consistent than the PSNR deficit.** At 90° vs RegFormer, SOLAR wins PSNR on 29.9 % of slices but SSIM on only 2.5 %. Per patient, ΔSSIM lies between −0.016 and −0.021.

**L094 is the outlier.**
- At 90°, SOLAR beats LEARN by +1.94 dB PSNR on L094 but loses −0.0173 SSIM, winning SSIM on only 9.6 % of L094 slices.
- SOLAR has the lowest SSIM of LEARN/RegFormer/SOLAR on L094 at both angles: 0.8406 at 90° and 0.8721 at 120°. RegFormer has 0.8575 and 0.9337.
- At 120° the L094 SSIM gap vs RegFormer (−0.0616) is about twice that of the other patients (−0.023 to −0.028).
- L094 is also the patient with the highest FBP SSIM (0.6329 at 90° `hpc-uit:10432`, 0.6604 at 120° `hpc-uit:42456`) and the fewest slices (136).

*Hypothesis (not tested):* L094 contains larger homogeneous regions, where SSIM penalises residual low-amplitude texture or over-smoothing more than PSNR does. Visual inspection of the reconstructions is needed.

ΔPSNR and ΔSSIM are positively correlated per slice (Spearman 0.32–0.81 within patient), so SOLAR loses SSIM mostly where it also loses PSNR. It also carries an SSIM offset at equal PSNR.

## 5. Why the gap is larger at 120°
Per-patient PSNR gain from 90° to 120°:

| method | gain (dB), mean ± std |
|:--|:--|
| LEARN | +5.97 ± 0.46 (inflated by LEARN's diverged 90° run) |
| RegFormer | +4.22 ± 0.52 |
| SOLAR | +2.85 ± 0.35 |
| SOLAR abl-b | +3.15 ± 0.12 |
| DuDoTrans | +2.59 ± 0.36 |
| FBP | +1.63 ± 0.49 |

SOLAR's gain is closer to DuDoTrans's than to RegFormer's. The Newton-CG advantage (full − abl-b) shrinks from +1.80 dB at 90° to +1.50 dB at 120°. The RMSE ratio SOLAR/RegFormer grows from 1.04 (90°) to 1.23 (120°).

What the data show:
1. **The train-fit gap grows with the angle.**
   - Median train step loss at the end of training. For SOLAR this is ep29, the end of its cosine schedule. For the baselines it is ep25, the LR minimum of their cyclic schedule. Table: `step_loss_summary.csv`.
   - 90°: SOLAR 0.000505 vs RegFormer 0.000398, a ratio of 1.27 (1.04 dB).
   - 120°: SOLAR 0.000247 vs RegFormer 0.000165, a ratio of 1.50 (1.75 dB); LEARN is 0.000153, a ratio of 1.61 (2.08 dB).
   - At 120° the train-fit gap (≈ 1.75–2.1 dB) is close to the test gap (1.71–1.72 dB).
   - At 90°, RegFormer's 1.04 dB training advantage turns into only 0.34 dB on test.
2. **SOLAR-120 stops improving on validation early.**
   - The best checkpoint is epoch 17 (val_psnr 34.5662). After ep17, val_psnr stays at 33.8–34.6.
   - Over ep17 → ep29, train_loss_epoch falls 34 % (0.000483 → 0.000318) while val_loss rises from 0.000387 to 0.000439.
   - The baselines keep improving on validation until ep25–27, where their LR schedule has its minima.
   - With one validation patient we cannot tell over-fitting to train from val noise. No test of SOLAR-120's last.ckpt exists.

Hypotheses (labelled, not tested):
- **H1 (capacity).** One tied regularizer is shared over K = 8 stages (brief F1), against 14 untied blocks in RegFormer and LEARN. At 120° the problem is better conditioned and the attainable PSNR is higher. Item 1 above is consistent with a capacity ceiling that binds harder at 120°.
- **H2 (schedule confound).** The baselines use `CosineAnnealingLR(T_max=5)` per epoch, which cycles the LR between 1e-4 and 1e-5 with a 10-epoch period (`baselines/{LEARN,RegFormer,DuDoTrans}/models.py`). SOLAR uses a single cosine with T_max = 30. The baselines' selected checkpoints sit at LR minima (RegFormer ep25 at both angles, LEARN-120 ep27). The schedules differ, so part of the gap may be optimisation rather than architecture.
- **H3 (data term).** The CG data term uses FBP∘A rather than AᵀA (brief F3), and the sinogram branch cannot add views (brief F2). Either may limit how much SOLAR gains from the extra 30° of measured arc. The data show that SOLAR's angular gain is the second-lowest among the trained models. They do not identify the mechanism.

## 6. Training dynamics (from `.out` progress bars; values as displayed)
Full tables: `rootcause_tables/training_dynamics_{90,120}_deg_*.csv` (every epoch, every run) and `train_dynamics.csv`.

Selected epochs. val_psnr is the displayed value (2 dp); the selected checkpoint's exact value is in its file name.

| run (train job) | ep0 train / val_psnr | ep5 train / val | ep8 | ep17 | ep25 | ep29 train / val |
|:--|:--|:--|:--|:--|:--|:--|
| SOLAR-90 (90890) | 0.0842 / 28.3 | 0.00595 / 29.9 | 0.00283 / 30.8 | 0.000908 / 31.7 | 0.000713 / 32.0 | 0.000688 / 31.6 |
| abl-a-90 (106034) | 0.00265 / 26.7 | 0.00135 / 30.2 | 0.00114 / 30.8 | 0.000867 / 30.9 | 0.000754 / 31.2 | 0.000730 / 31.6 |
| RegFormer-90 (99107) | 0.00283 / 28.9 | 0.000898 / 30.3 | 0.000965 / 30.2 | 0.000618 / 31.6 | 0.000505 / 32.0 | 0.000611 / 29.9 |
| LEARN-90 (92482) | 0.00255 / 28.9 | 0.00121 / 29.6 | 0.00105 / 30.8 | 1.86e7 / 4.24 | 0.00291 / 25.0 | 0.00242 / 26.2 |
| SOLAR-120 (115155) | 0.0820 / 31.2 | 0.00389 / 33.2 | 0.00282 / 33.5 | 0.000483 / 34.6 | 0.000333 / 34.1 | 0.000318 / 34.0 |
| RegFormer-120 (129061) | 0.00157 / 31.4 | 0.000432 / 33.3 | 0.000473 / 33.2 | 0.000280 / 34.7 | 0.000206 / 35.6 | 0.000280 / 34.6 |
| LEARN-120 (126792) | 0.00125 / 31.9 | 0.000362 / 33.9 | 0.000385 / 34.3 | 0.000246 / 35.2 | 0.000187 / 35.7 | 0.000227 / 35.8 |

**Under- vs over-fitted.** SOLAR looks under-fitted relative to the baselines, not over-fitted.
- SOLAR's train loss stays above RegFormer and LEARN at their comparable LR-minimum epochs (§5, item 1).
- SOLAR's train and val losses are about equal at the end: 90° ep28 0.000692 / 0.000692; 120° ep29 0.000318 / 0.000439.
- **Sino-term caveat.** SOLAR's logged `train_loss` = `loss_img + 0.1·loss_sino` (`models.py:684-688`). `loss_img` and `loss_sino` are logged with `on_epoch=True, prog_bar=False`, so they exist only in the TensorBoard event files on the server, under the job's `--log_dir`. They are not in `.out` or `.err`, and no hpc-uit tfevents file is present locally. The split therefore cannot be computed from local logs.
- **Clean lower bound from abl-a.** In abl-a `sino_restored = sino`, so `loss_sino ≡ 0` and its train_loss is the pure image loss.
  - abl-a ep29: 0.000730 epoch mean, 0.000534 median step loss.
  - This is above RegFormer-90 ep25 (0.000505 mean, 0.000398 median).
  - Even without the sino term, the SOLAR family fits the training images less well than RegFormer.
  - Full SOLAR's ep29 median (0.000505) is below abl-a's, so the sino term is small by the end of training.
- **To get the exact split,** hpc-operator can pull the `SOLAR_DualMamba_LA/version_*/events.out.tfevents*` file for 90890 and 115155.

**Early-epoch spikes.**
- For full SOLAR, abl-b, abl-c and abl-d, in epochs 0–8:
  - median step loss is 0.0009–0.005, close to abl-a;
  - p99 is 0.03–0.42 and the max is 0.3–102;
  - 2.8–7.5 % of steps exceed 10× the median.
- For abl-a, RegFormer-90/120 and LEARN-120, p99 ≤ 0.0103, max ≤ 0.03, and almost no step exceeds 10× the median.
- At SOLAR-90 ep5 the median is 0.00110 (abl-a 0.00095) but the epoch mean is 0.00595. The "train ≫ val" gap (0.00595 vs val 0.00113) is therefore a heavy tail of rare spike steps, not a uniformly higher loss.
- abl-c (Conv2D sinogram branch) shows the same tail, so it is tied to having a sinogram branch with its auxiliary term, not to Mamba.
- By ep25–29 the tail is gone for full SOLAR (max 0.0021–0.0051) and for abl-b/abl-d (max ≤ 0.0070), with essentially no step above 10× the median. Exception: abl-c still has 0.2–0.4 % of steps above 10× the median at ep27–29 (max 0.0185–0.0375).
- Whether the spikes come from `loss_sino` itself or from a bad `sino_restored` raising `loss_img` needs the TensorBoard split above.

**Other runs.**
- RegFormer-90's last epoch: val_psnr 29.9 at ep29, down from 31.8 at ep28. This is in the rising-LR half of its cycle.
- DuDoTrans train losses (0.09–4.2) include `0.1·MSE(A x, y)` on the unnormalised sinogram, so their scale is not comparable with the other runs.

## 7. LEARN 90° divergence (`hpc-uit:92482`, log only)
- **Before.** Epoch 8 is healthy: train_loss_epoch 0.00105, step max 0.00661, median 0.00077, val_psnr 30.8. The selected checkpoint is `epoch=08-val_psnr=30.8147`.
- **Onset.** Epoch 9, around step 1724–1732 of 8218:
  - train_loss_step is 0.005 / 0.0038 / 0.0009 / 0.0109 / 0.0111 at steps 1724–1728;
  - it is 0.107 at step 1729, 0.346, 1.36, and 7.01 at step 1732;
  - the epoch-9 step maximum is 6.93e11.
- **No NaN** appears in the log.
- **After.** The epoch-mean train loss is 5.09e8 (ep9) and peaks at 6.63e12 (ep13). It falls below 0.04 only at ep21 (0.0372) and reaches 0.00242 at ep29.
- **val_psnr** is 4.35 at ep9 and 3.84–6.59 over ep9–19. It recovers to 12.6 (ep20), 24.1 (ep23) and 26.2 (ep29).
- **No gradient clipping.** No `gradient_clip_val` is set in any trainer (`baselines/*/train_*la.py`).
- **LR context, from the scheduler formula** (the LR is not in `.out`). Under `T_max=5` the LR is about 6.9e-5 at ep8, 9.1e-5 at ep9 and 1e-4 at ep10, so the divergence happens while the cyclic LR is rising. This is consistent with an LR-driven instability (hypothesis). LEARN-120 (126792) uses the same schedule and did not diverge.

## 8. Cost-normalised view
Time per epoch is the epoch-29 train phase on MIG 2g.35gb. Elapsed is from sacct, as recorded in jobs.md.

| angle | method | params | time/epoch | total train | PSNR | SSIM |
|:--|:--|--:|--:|--:|--:|--:|
| 90 | RegFormer | 1.2M | 35:22 | 18:02:09 | 30.65 | 0.8867 |
| 90 | SOLAR_DualMamba | 225K | 1:17:55 | 1-15:34:35 | 30.31 | 0.8685 |
| 90 | abl-a (no sino branch) | 87.8K | 52:11 | 1-01:49:52 | 30.18 | 0.8686 |
| 90 | abl-d (CNN for Swin) | 267K | 1:16:10 | 1-13:57:03 | 30.13 | 0.8668 |
| 90 | abl-c (Conv2D for Bi-Mamba) | 172K | 52:10 | 1-02:18:30 | 29.86 | 0.8623 |
| 90 | LEARN (diverged, ep8 ckpt) | 841K | 20:28 | 10:21:35 | 28.91 | 0.8669 |
| 90 | abl-b (GD for Newton-CG) | 225K | 46:29 | 23:28:07 | 28.51 | 0.8436 |
| 90 | DuDoTrans | 129K | 4:18 | 2:10:33 | 22.31 | 0.6883 |
| 120 | LEARN | 841K | 20:11 | 10:09:58 | 34.88 | 0.9364 |
| 120 | RegFormer | 1.2M | 35:01 | 17:41:14 | 34.87 | 0.9398 |
| 120 | SOLAR_DualMamba | 225K | 1:18:38 | 1-15:39:50 | 33.16 | 0.9047 |
| 120 | abl-b | 225K | 46:35 | 23:24:47 | 31.66 | 0.8936 |
| 120 | DuDoTrans | 129K | 4:06 | 2:04:49 | 24.89 | 0.7269 |

**SOLAR vs the baselines.**
- SOLAR has the fewest parameters among the three models with PSNR ≥ 30 dB at 90°: 0.19× RegFormer and 0.27× LEARN.
- It has the longest time per epoch: 2.2× RegFormer and 3.8× LEARN.
- At 120° it is below both baselines while costing more wall time. The parameter advantage does not translate into a PSNR advantage at either angle.

**What the sinogram branch costs.** Full vs abl-a: +137K params, +25.7 min per epoch (+49 %) and +13.7 h of training, for +0.13 ± 0.18 dB with 3/4 patient wins. The Bi-Mamba branch (full) and the Conv2D branch (abl-c) have almost the same params and time difference versus abl-a. The Mamba branch is +0.45 dB over Conv2D, but abl-c is −0.32 dB below having no branch at all (abl-a), so the auxiliary branch as built adds little.

## 9. Limitations and failure modes
- **Sample size.** n = 4 test patients and one validation patient (L110). There is one seed per configuration, so no seed variance is available: the ± values are between-patient std (ddof = 1), not run-to-run uncertainty. No significance claims.
- **Validation scale.** SOLAR's validation PSNR/SSIM use `data_range=1.0`; LEARN/RegFormer/DuDoTrans use the per-slice min–max. This does not affect each model's own checkpoint choice (constant offset per slice), but val numbers across model families are not comparable. Test metrics use the same per-slice min–max for all methods (`baselines/eval_utils.py:192-228`), so the test comparison is unaffected.
- **Training protocols differ** (cyclic vs monotone LR schedule, Adam vs AdamW). Architecture effects are confounded with optimisation (§5, H2).
- **Known failure modes.**
  - LEARN-90 diverged at ep9 (§7); its 90° number is from a pre-divergence checkpoint, which makes "SOLAR vs LEARN at 90°" a weak comparison.
  - Early-epoch spikes in all sinogram-branch variants (§6).
  - Brief F2–F5 code defects (sinogram identity target, FBP∘A Hessian, no shifted windows, Python scan loop) are code-side and are covered by the theory-architect.
- **Missing artefacts.** slice_idx is not anatomical order (§3.1), so no slice-position conclusion can be drawn. FBP per-slice values exist only for 8 slices per angle locally. The full FBP per-slice CSV was written on the server to `reports/fbp_benchmark/per_slice_test.csv`, a path shared by 10432 and 42456; whether the 90° rows survive the 120° run is unknown.
- **Tooling gap.** `.claude/tools/collect_metrics.py` returns "no test metrics found" for the batched test logs and the FBP logs, so the values here were parsed directly from the logs by the scripts in this folder.
