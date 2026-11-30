# SOLAR_DualMamba v2: proposal (Task B)

Run `20261130-solar-rootcause`, phd-theory-architect, 2026-11-30.
Companion: `theory/rootcause-architecture.md`, cited below as RC §n. Specs: `theory/spec-v2-{untie,fastscan,sinotarget,hygiene,diag}.md`.

Integrity:
- Every expected gain below is a **hypothesis**. Each one is anchored to measured numbers from the brief (job tags given), never stated as a promised dB value.
- Costs are *derived* from the RC §6 cost model.
- Only the full SOLAR_DualMamba is retrained. No other SOLAR variant is rerun.

## 1. What has to change, and why (summary of RC)
1. **The capacity/depth gap at 120°** (F1, H1) is the largest measured deficit: −1.71 dB vs RegFormer and −1.72 dB vs LEARN, both 0/4 (`hpc-uit:142523`). Both baselines are 14 untied stages with different blocks.
2. **The CG data step is the asset** (abl-b −1.80 dB at 90° `hpc-uit:141770`, −1.50 dB at 120° `hpc-uit:143289`). RC §3 shows it solves the ramp-weighted normal equations $\sqrt2A^*GA$. These are symmetric PSD in exact arithmetic and act as a soft null-space projection. **Keep the operator** and add a curvature guard.
3. **The sinogram Bi-Mamba branch cannot fill the void** (F2, RC §3.4). Its aux loss pins it to the identity (D4). It costs ≈ 26 min/epoch for a measured −0.13 dB when removed (abl-a, 1/4). Fix the target and make it fast. The branch stays for thesis identity, but its role has to be described honestly.
4. **Python scan** (F5): about 33% of the epoch. Removing it pays for depth.
5. **Selection metric mismatch** (D5): align the validation metric with the test metric before any v2 selection.

## 2. Candidates

| Rank | ID | Change | Defect addressed | Expected gain (hypothesis, anchor) | Cost: min/epoch (×1:18) | Impl. risk | Thesis identity | Decision |
|---|---|---|---|---|---|---|---|---|
| 1 | **i-14** | Untied regularizers, **K = 14**, CG 4 (needs v) | F1, D9, H1 | Largest potential. Targets the 1.71 dB 120° gap. Evidence for depth/untying: two different 14-stage untied baselines share the same margin. At 90° the gap to close is 0.34 dB. | 93 (1.20×) with v; 117 (1.50×) without | Medium (time, VRAM: v1 peak 5.3 GB `hpc-uit:90890`, so 14 blocks should fit in 35 GB) | Kept (dual-domain, Bi-Mamba, CG). Loses the "lightweight / weight sharing" claim (≈ 1.37M params, *derived*). | **Primary** |
| 2 | **i-8** | Untied regularizers, K = 8, CG 4 | F1, D9 | Moderate. Isolates untying from depth when compared with i-14. | 55 (0.70×) with v; 78 (1.0×) without | Low | Kept; ≈ 0.84M params (*derived*) | **Fallback** |
| 3 | **v** | `selective_scan_fn` CUDA kernel for the angular scan | F5 | **None by design** (same recurrence). Enabler for 1–2. | −≈24 (to 0.69× of v1) | Low–medium (kernel built in env, `setup_env_hpcuit.sh:107`, `:130-141`; must pass the GPU equivalence test) | Kept, and faster | **In primary and fallback** |
| 4 | **sino-t** | Aux target $A_{256}x_{\rm gt}$ instead of $y$; relative MSE | F2, D4, D8 | Small. Bounded above by the whole branch's measured contribution (0.13 dB, abl-a) unless the mismatch ε (T-F2b) is large. | +0.5 (one extra $A$) | Low | Gives the branch a defined physical task (operator-consistent sinogram) | **In primary and fallback** |
| 5 | **hyg** | Val metric = test metric; CG curvature guard; optional no-wd on scalars | D5, D3, D6 | Metric: no direct accuracy effect, but correct selection. Guard: no effect if T-F3 shows SPD. No-wd: ≈ 0 (*derived* shrink factor 0.9986, RC D6). | ≈0 | Low | Neutral | **Metric + guard in both; no-wd off** |
| 6 | iv | Shifted windows on odd stages (roll by 4 plus attention mask) | F4 | Small. Bounded by the whole Swin branch's measured contribution (0.18 dB, abl-d `hpc-uit:141770`). The repo's RegFormer has no shift either. | ≈0 | Low–medium (mask) | Kept | Not in v2 (one more confound, small expected effect) |
| 7 | vi-loss | L1 or SSIM term | SSIM gap | Trade-off: likely raises SSIM and may lower PSNR. The main gap is in PSNR. Also breaks loss parity with the baselines (all MSE). | ≈0 | Low | Neutral | Not in v2 |
| 7 | vi-opt | Warm-up, gradient clipping | early spikes | The spikes are explained by D4 (sino term), which sino-t fixes. No other run collapsed except LEARN-90. | 0 | Low | Neutral | Not in v2 |
| 8 | iii-b | Replace $\sqrt2A^*GA$ by the true normal operator $A^*A$ (with step normalisation) | F3 | **Predicted negative**: removes the ramp preconditioning, so 4 CG steps stay unconverged at high frequency (RC §3.4 item 4) | 0 | Low | Kept | **Rejected.** The current form already is the $A^TRA$ form with $R=G$. Only add the guard (hyg). |
| 9 | ii | Angular extrapolator (predict views outside the arc, supervised by $A_{\rm wide}x_{\rm gt}$, confidence-weighted extra data term inside CG) | F2 identity | **Uncertain.** It is the only design where an angular sequence model has a physical task. Extrapolation is partially constrained only for low-order projection moments (Helgason–Ludwig consistency conditions); the rest is a learned prior expressed in the sinogram domain. Risk flag: the sinogram-restoration baseline DuDoTrans trails SOLAR by ≈ 8 dB here (4/4, `hpc-uit:136448`/`142523`). | K=8: ×1.5 views gives ≈ 76 (0.97×) with v; full 360° gives 96–170 (1.2–2.2×) | **High** (new geometry, mask tokens, two-operator CG, tuning of the confidence weight) | Best rationale for "angular Bi-Mamba" | **Deferred** (not feasible to implement, test and tune by 12-05; post-T4 or future work) |

Notes on (ii), so it can be picked up later:
- Place the 64 measured views on a wider angular grid. Fill the missing positions with a learned mask token.
- Run the Bi-Mamba over the extended view axis. Supervise only the missing positions against $A_{\rm ext}x_{\rm gt}$, projected on the fly.
- Add $\tfrac{\lambda^{e}_t}{2}\|W_c^{1/2}G^{1/2}(A_{\rm ext}x-\hat y_{\rm ext})\|^2$ to $\Phi_t$, with confidence $W_c=\mathrm{diag}(\sigma(\gamma)\,e^{-d_v/\tau})$ decaying with angular distance $d_v$ from the arc. $H_t$ stays SPD.
- The narrow version (+16 views on each side) is the one with a physical rationale: views adjacent to the arc are the most constrained.

## 3. Recommendation

### Primary: `v2-P` = i-14 + v + sino-t + hyg (metric, guard)
| Switch | Value | v1 value |
|---|---|---|
| `--n_iterations` | 14 | 8 |
| `--cg_iters` | 4 (3 only under the contingency below) | 4 |
| `--untie_regularizer` | true | false |
| `--scan_impl` | cuda | python |
| `--sino_target` | consistent | measured |
| `--sino_loss_norm` | rel | abs |
| `--sino_loss_weight` | 0.1 | 0.1 |
| `--val_metric_range` | gt_minmax | unit |
| `--cg_curv_guard` | true | false |
| `--no_wd_on_scalars` | false | false |
| everything else | as v1 (lr 1e-4→1e-5 cosine over E, AdamW wd 1e-4, batch 1, MSE, seed 42, E = 30) | |

Expected cost (*derived*): ≈ 93 min/epoch, ≈ 47 h at E = 30. That fits under 60 h, and the 72 h job limit leaves margin.

### Fallback: `v2-F` = i-8 + v + sino-t + hyg
Same as v2-P except `--n_iterations 8`. Expected cost ≈ 55 min/epoch, ≈ 27 h.

### Contingencies (pre-registered)
- **The fast scan fails** the GPU equivalence test (spec-v2-fastscan T1/T2):
  - v2-P runs with `--scan_impl python --cg_iters 3`, if T-F3e shows $\|r_3\|/\|b\|\le10^{-2}$ on 8 val slices. Expected ≈ 103 min/epoch, ≈ 52 h.
  - Otherwise v2-P is dropped and only v2-F runs, with `--scan_impl python` (≈ 78 min, ≈ 39 h).
- **The timing smoke run** (200 steps, sbatch) projects more than 55 h for any run: switch v2-P to `--cg_iters 3` if T-F3e allows. Otherwise run v2-F only.
- **T-F3** finds $\lambda_{\min}(M)<0$ beyond round-off, or a skew ratio ρ ≥ 1e-2 on GPU: keep the guard on, and report the numbers in the thesis instead of claiming SPD. Do **not** switch to iii-b.

### Why this pair
- v2-P tests the main hypothesis H1 (depth + untying) at the largest affordable scale, while keeping the CG data step that the ablation identifies as the asset.
- v2-F differs from v2-P only in K. The pair attributes depth on validation, and v2-F is the low-risk fallback if v2-P fails (time, VRAM, NaN).
- Both share the same fixes (scan, sino target, metric, guard). The difference v2 − v1 is therefore a package; the thesis must say so. The single-factor attribution inside the package (scan is exact; sino-t is bounded by abl-a) relies on the ablation anchors, not on new runs.

## 4. Schedule (≤ 3 concurrent jobs, ≥ 1 h between submits, all trains submitted by ≈ 2026-12-05)
| Date | Step | Who |
|---|---|---|
| 12-01 | Implement the specs. CPU unit tests (spec invariants). CPU diag T-F3a–d, T-D1 on a workstation (not the login node). | ml-engineer |
| 12-02 | GPU sbatch ≤ 30 min: fast-scan equivalence (T1–T3), T-F3 GPU variant, T-F3e, T-F2b, 200-step timing for v2-P and v2-F | hpc-operator |
| 12-03 | Submit v2-P-90, then v2-P-120 (+1 h), then the LEARN-90 re-check (+1 h) | hpc-operator |
| 12-04 | LEARN-90 done (≈ 10 h): submit v2-F-90 | hpc-operator |
| 12-05 | First v2-P done (≈ 47 h after submit): submit v2-F-120 | hpc-operator |
| 12-06/07 | Re-score v1 best checkpoints on L110 with the test metric (inference only). Apply the selection rule §5. One test job on the frozen choice. | hpc-operator, professor |
| ≤ 12-17 | T4 tables | phd-researcher |

## 5. Selection protocol (pre-registered, validation only)
1. **Candidates:** v1 (re-scored on L110 with the test metric), v2-P, v2-F. The metric is best-epoch val_psnr on L110 (133 slices) with `data_range=(gt.min, gt.max)`, i.e. the test metric.
2. **One configuration for both angles.** Choose the candidate with the highest mean over the two angles. If the top two are within 0.05 dB on that mean (a pre-registered tie margin, not a result), choose the one with fewer parameters. Reason: L110 separated SOLAR and RegFormer by 0.006 dB at 90° while the test differed by 0.34 dB (brief), so val resolution is poor.
3. **Single test run** (`test_benchmark` style, 4 patients, 757 slices) on the frozen choice, both angles. If v1 wins, there is no new test run, and v2-P/v2-F are reported as tried, with val numbers only.
4. **Report every tried variant**: v2-P and v2-F at both angles (val curves, best epoch, time/epoch, params, peak VRAM), including failed or contingency runs. n = 4 test patients means paired per-patient deltas with k/4 and no significance claims. Std uses ddof = 1 over per-patient means.

## 6. Fairness note (goes into the thesis Experimental Setup)
- **Baselines keep their configurations as implemented in the repo:** LEARN and RegFormer K = 14 untied, Adam, CosineAnnealing T_max = 5, MSE, E = 30, batch 1. DuDoTrans is as is. They get no tuning.
- **SOLAR v2 uses more operator calls per sample** than RegFormer (71 vs 14 pairs) and more time per epoch (≈ 1.2×v1, ≈ 2.6× RegFormer, *derived*; measured values to be reported). Report time/epoch, parameters and inference latency under the latency protocol (GPU model, CUDA/PyTorch versions, batch 1, FP32, ≥ 20 warm-up, ≥ 100 timed, synchronised). Do not mix hardware.
- **LEARN-90 must be re-checked:** `hpc-uit:92482` diverged (val 30.8 at ep8 → 4.35 at ep9) and its selected checkpoint is epoch 8. Rerun it with the identical config and seed 42. If it diverges again, report both runs and keep the val-selected checkpoint; do not hand-tune LEARN. If it does not diverge, the new run replaces the old one in the table and both are disclosed.
- **v2 changes the validation metric** to the one the baselines already use. Say so, and re-score v1 the same way.
- **v2 is a package of changes.** Do not attribute v2 − v1 to any single module.

## 7. Expected failure modes (by design or by risk)
| Mode | Trigger | Handling |
|---|---|---|
| Time overrun | the cost model is off by > 15% | 200-step smoke timing; contingency §3 |
| OOM | 14 untied Swin blocks plus a 71-pair graph | Smoke run prints peak VRAM. Expected well below 35 GB (v1 uses 5.3 GB). If OOM: v2-F. |
| Fast-scan mismatch | kernel numerics or layout | T1/T2 in spec-v2-fastscan fail → `--scan_impl python` contingency. Never a silent fallback. |
| Curvature guard active often | unmatched CUDA pair | Log the guard counter. Report it in the thesis. |
| Sino-t harmful | if ε (T-F2b) is ≈ round-off, the new target ≈ $y$ and behaves like v1 | No harm expected; the branch stays near the identity |
| v2 loses on val | H1 refuted | Report it. The thesis states that capacity/depth did not close the 120° gap, and the band-split diagnostic (RC H1/H2) becomes the analysis. |

## 8. Claims in docs and docstrings that the code does not support (do not repeat in the thesis)
| Claim | Where | What the code shows |
|---|---|---|
| The sinogram branch "ngoại suy và chữa lành các góc chiếu bị khuyết" / "Sinogram Inpainting & Extrapolation" / "Angular Bi-Mamba Extrapolator" | `models.py:49`, `:257-261`, `:630`; `SOLAR_DualMamba/README.md:17`, `:30`, `:64` | Input and output are the 64 measured views (`models.py:282-289`); nothing is predicted outside the arc. Through $A^*G\hat y$ it can only change measured-band content (RC §3.4). The aux target is the input (`:685`). |
| "Strictly SPD", "loại bỏ 100% lỗi NaN", "Zero-NaN guarantee", "hội tụ tuyệt đối" | `models.py:302-303`; README `:53`, `:80`; `SOLAR_ARCHITECTURE.md:159`, `:213-217`, `:294`, `:369`, `:562`, `:590-601`, `:1067`; `EXPLANATION_RHS_AND_SPD_DAMPING.md` §4 | The operator is $\sqrt2A^*GA$, not $A^TA$. It is SPD only for a matched projector pair; astra_cuda is unmatched (RC §3.3). There is no curvature guard (`:330`). "No NaN" is an empirical observation for these runs, not a guarantee. |
| The Hessian is $\lambda A^TA+\mu I$; the bridge is "Toán tử Adjoint $A^T$"; "toán tử chiếu vi phân" | `models.py:297-300`, `:498`; README `:18`, `:36`, `:52`, `:78-79` | `backward_module` is FBP (`:618-623`), so the Hessian is $\lambda\sqrt2A^*GA+\mu I$ |
| "Newton-CG", "second-order", "superlinear convergence", "1 SOLAR stage ≈ 3–4 first-order stages" | `models.py:4`, `:499`, `:668`; `SOLAR_ARCHITECTURE.md:242`, `:510`; `EXPLANATION…:226` | A proximal-gradient step: an explicit prior step plus an inexact CG prox of the quadratic data term (RC §3.4). CG converges linearly. No measured stage-equivalence exists. |
| "~150K params" / "siêu nhẹ ~150K" / "8 stages dùng chung 1 bộ Sinogram Bi-Mamba" | `models.py:500`; README `:85`, `:101` | 225,414 parameters (*derived* from code; Lightning reports 225K, `hpc-uit:90890`). The sinogram branch runs once, not per stage (`:639`). |
| Swin window "giam hãm / tường lửa artifact, chống rò rỉ ra toàn ảnh" | `models.py:352`; README `:44`, `:84`; `SOLAR_ARCHITECTURE.md:499-503`, `:605-632` | No shifted windows, but the conv branches, the fusion layers and the global data step mix across windows every stage. No confinement was measured. |
| RegFormer uses "Shifted Window MSA" | `SOLAR_ARCHITECTURE.md:459` | The repo's RegFormer has no shift (`RegFormer/models.py:105-140`) |
| "270° / 240° missing wedge" for 90°/120° scans | `SOLAR_ARCHITECTURE.md:61-65`, `:101`, `:331`, `:354`, `:406`, `:460`, `:492`, `:500`, `:632`; `EXPLANATION…:12`, `:125` | 90° leaves a 180°/360° void (50%); 120° leaves 120°/360° (33.3%) |
| Direction-aware angular window $W(\theta)$ in the CG operator; "Masked FBP" initialisation; multi-scale 3×3/5×5 local branch; 2×2-token long-sequence branch | `SOLAR_ARCHITECTURE.md:169`, `:176-178`, `:221-225` | None of these exist in `SOLAR_DualMamba/models.py` (plain cached FBP init, 3×3 convs only, 8×8 windows) |
| "Kiến trúc đột phá SOTA đầu tiên", "Mô hình Đột Phá", dose reductions "50–75%", "66.7%", "Siemens Somatom geometry" | README `:16`, `:9`, `:93-94`; `models.py:494` | Hyperbole or clinical claims with no support (integrity rules) |
| Legacy numbers (e.g. "34.43 dB SOLAR_DualMamba", the 6.2 tables) | `EXPLANATION…:231`; `SOLAR_ARCHITECTURE.md` §6 | No hpc-uit provenance. Legacy L310 numbers cannot be mixed with hpc-uit numbers. |
| CG "hội tụ siêu nhanh chỉ sau đúng K = 4 bước" because the damping makes κ small | `EXPLANATION…:199` | Untested. RC §3.4 predicts fast convergence for a different reason (two eigenvalue clusters); T-F3e measures it. |
