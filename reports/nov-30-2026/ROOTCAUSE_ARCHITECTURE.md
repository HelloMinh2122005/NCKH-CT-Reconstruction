# SOLAR_DualMamba: architecture-side root cause (Task A)

Run `20261130-solar-rootcause`, phd-theory-architect, 2026-11-30.
Scope: the code as it is in the local repo (`temp-github/NCKH-CT-Reconstruction/`). All paths below are relative to that repo unless they start with `.lab/`.

## Provenance conventions in this file
- **Measured** numbers are copied from `.lab/20261130-solar-rootcause/brief.md` with the job tag given there. Examples: paired ΔPSNR are from `hpc-uit:136448` (90° main), `hpc-uit:142523` (120° main), `hpc-uit:141770` (ablation 90°) and `hpc-uit:143289` (ablation b 120°). Epoch times are from the 90° train logs: SOLAR `hpc-uit:90890` (re-checked by me: 1:20:32 and 1:21:01 in the first two epochs of `90890.out`), abl-a `hpc-uit:106034` (51–52 min per epoch, re-checked), abl-b `hpc-uit:91646`, abl-c `hpc-uit:111206`, abl-d `hpc-uit:100299`, RegFormer `hpc-uit:99107`, LEARN `hpc-uit:92482`. Peak VRAM (re-checked): SOLAR 5386 MB (`hpc-uit:90890`, `115155`), RegFormer 4297 MB (`hpc-uit:99107`).
- **Derived** numbers come from arithmetic on the code or on measured numbers (parameter counts, softplus initial values, the cost model in §6). They are labelled *derived*. They are not results.
- **Hypothesis** marks any statement about expected accuracy. Each one comes with the evidence that would confirm or refute it.
- Physics convention: a 90° source arc measures two opposite 90° wedges of the 2D Fourier plane (Fourier slice theorem plus Hermitian symmetry). That leaves a void of 180°/360° (50%). For 120° the void is 120°/360° (33.3%). These are the parallel-beam (and isocentre) values. With the fan-beam geometry used here the per-point angular coverage varies away from the isocentre, but the headline fractions do not change.

## 1. Notation

| Symbol | Meaning | Shape / type |
|---|---|---|
| $x\in\mathbb R^{H\times W}$ | image, $H=W=256$, pixel 1.5625 mm (ODL space $[-200,200]^2$ mm, `models.py:595-601`) | `(B,1,256,256)` float32 |
| $y\in\mathbb R^{N_\theta\times N_s}$ | measured sinogram, $N_\theta=64$ views over the arc, $N_s=512$ detectors | `(B,1,64,512)` float32 |
| $A$ | ODL `RayTransform`, fan-beam, src 600 mm, det 290 mm, flat detector $[-480,480]$ mm (`models.py:603-616`) | image → sino |
| $A^{*}$ | ODL adjoint of $A$ (ASTRA backprojection) | sino → image |
| $G$ | ODL FBP filter operator: zero-pad to $2N_s-1=1023$, FFT along the detector, multiply by the ramp $r(\xi)$, IFFT, crop | sino → sino |
| $F=\sqrt2\,A^{*}G$ | `backward_module` = `fbp_op(A,'Ram-Lak',0.9)·√2` (`models.py:618-623`) | sino → image |
| $M=F A$ | the "Hessian" operator used by CG (`models.py:320-321`) | image → image |
| $\hat y=y+\Delta_\phi(y)$ | output of the sinogram branch (`models.py:282-289`) | `(B,1,64,512)` |
| $R_\theta(x)$ | output of `RegFormerDualBranchRegularizer` (one shared instance, `models.py:564-570`) | `(B,1,256,256)` |
| $\lambda_t,\mu_t$ | $\mathrm{softplus}(\cdot)+10^{-4}$ (`models.py:659-660`) | scalars, per stage |
| $P_\Omega$, $P_\Omega^\perp$ | Fourier-domain projectors onto the measured double wedge and onto the void | image → image |

## 2. Verdicts on F1–F5

| ID | Verdict | Evidence (file:line) |
|---|---|---|
| F1 | **Confirmed** (tying). The under-capacity reading is still a hypothesis: the logged SOLAR `train_loss` includes `0.1·loss_sino`, so the comparison must use `loss_img`. | One regularizer instance: `models.py:564-570`, called every stage at `:652`/`:663`. Untied 14 blocks: `RegFormer/models.py:264-266`, `LEARN/models.py:179-181`. Logged loss composition: `models.py:684-690`. |
| F2 | **Confirmed, in a stronger form.** The branch cannot fill the void even in principle, not just in practice. | Aux target = its own input: `models.py:685`. Output geometry = measured arc: `models.py:256-289`, `:639`, `:643`. Noiseless data: `scripts/train_solar_dualmamba_la.sh:137-138`, tag `_noise_0` at `train_solar_dualmamba_la.py:280-284`. Range argument in §3.4. |
| F3 | **Half confirmed.** "Hessian is FBP∘A, not $A^TA$": confirmed. "Not symmetric": refuted in exact arithmetic for ODL 0.8.3 in 2D, where $FA=\sqrt2A^*GA$ with $G$ symmetric PSD. A residual asymmetry can only come from ASTRA-CUDA's unmatched projector/backprojector pair and float32 rounding. It must be measured (T-F3, `spec-v2-diag.md`). | `models.py:320-321`, `:618-623`; ODL 0.8.3 `fbp_op = ray_trafo.adjoint * fbp_filter_op(...)` with no fan-beam weighting in 2D (upstream source read 2026-11-30, tag v0.8.3); env pin `scripts/setup_env_hpcuit.sh:89-93`. |
| F4 | **Confirmed**, but it is **not a SOLAR-vs-RegFormer differentiator**: the repo's RegFormer has no shifted windows either. Information still crosses windows through the conv branches, the fusion 3×3 and the global data step. | No `torch.roll` and no attention mask: SOLAR `models.py:418-438`, RegFormer `RegFormer/models.py:105-140` (grep for `roll`/`mask`/`shift` returns nothing). |
| F5 | **Confirmed** (Python loop; `selective_scan_fn` imported but unused). **"Main cause of 1h18" partly refuted:** the derived cost model (§6) attributes ≈ 26 min (33%) of the epoch to the scan and ≈ 40 min (51%) to the 40.5 operator pairs of the CG. | Import `models.py:28-32`, unused anywhere in the file. Loop `:147-162` over $V=64$, $B_\text{eff}=B\cdot D=512$ at `:181`. `mamba-ssm==2.3.1` is built in the env with a selective-scan GPU check: `scripts/setup_env_hpcuit.sh:107`, `:130-141`. |

## 3. F3 in detail: what CG actually solves

### 3.1 Structure of `backward_module` (ODL 0.8.3, 2D)
In the upstream source of ODL 0.8.3 (`odl/tomo/analytic/filtered_back_projection.py`), the 2D branch of `fbp_filter_op` builds:
$$G = C\,\mathcal F^{-1}\,\mathrm{diag}(\rho)\,\mathcal F\,P,\qquad \rho(\xi)=\frac{|\xi|\,\mathbb 1\{|\xi|\le 0.9\,\xi_{\max}\}}{2\,\alpha_{\rm len}}\cdot w,$$
- $P$ is zero-padding from 512 to 1023 detector cells; $C=P^{*}$ crops back.
- $\mathcal F$ is the 1D FFT along the detector axis.
- $\alpha_{\rm len}$ is the arc length in rad ($\pi/2$ at 90°, $2\pi/3$ at 120°).
- $w=1$ because the ODL spaces are weighted.
- 2D adds **no** fan-beam cosine pre-weighting and **no** magnification factor. The code never reads `src_radius`/`det_radius` in 2D. So the "W" in the brief's $A^TRWA$ is the identity here.

Then `fbp_op` $=A^{*}G$, and the model multiplies it by $\sqrt2$.

### 3.2 Symmetry and PSD of $G$
- $\rho$ is real, $\ge0$ and even in $\xi$.
- The padded length 1023 is odd, so there is no unpaired Nyquist bin, and the frequency grid is symmetric about 0.
- The FFT phase factors that ODL adds for the grid offset are diagonal in $x$ (pre-processing) and in $\xi$ (post-processing). The $\xi$-diagonal factors commute with $\mathrm{diag}(\rho)$ and cancel against the inverse, so they drop out. What remains is $\mathcal F^{-1}\mathrm{diag}(\rho)\mathcal F$: a real circulant matrix with kernel $h_j=\frac1N\sum_m\rho(\xi_m)\cos(\xi_m x_j)$. It is symmetric, and its eigenvalues $\rho(\xi_m)\ge0$ make it PSD.
- $G=P^{*}\,\mathrm{Circ}\,P$ is a principal sub-block of a symmetric PSD matrix, so **$G=G^{T}\succeq0$**. Its null space contains the DC bin and the band above $0.9\,\xi_{\max}$.

### 3.3 Symmetry and PSD of $M=FA$
- In the Euclidean inner product on pixel arrays (the one CG uses: `torch.sum(p*Ap)`, `models.py:329`), the ODL adjoint is $A^{*}=c\,A^{T}$, with $c=\Delta\theta\Delta s/\Delta x^2>0$ (both spaces have constant cell weights).
- Hence $M=\sqrt2\,c\,A^{T}GA$ and:
  - **symmetric**: $M^T=\sqrt2c\,A^TG^TA=M$;
  - **PSD**: $x^TMx=\sqrt2c\,(Ax)^TG(Ax)\ge0$.
- Under the same assumption, $H_t=\lambda_tM+\mu_tI$ is SPD with $\lambda_{\min}(H_t)\ge\mu_t\ge10^{-4}$.

**The assumption that fails in training.** "$A^{*}$ is the exact transpose of $A$" does not hold for `impl='astra_cuda'` (`models.py:614`). The CUDA forward projector and backprojector are different discretisations (an unmatched pair). With $B_{\rm cuda}$ the actual backprojection matrix:
$$M_{\rm cuda}=\sqrt2\,B_{\rm cuda}GA,\qquad M_{\rm cuda}-M_{\rm cuda}^T=\sqrt2\,(B_{\rm cuda}GA-A^TGB_{\rm cuda}^T)\neq0.$$
The size of this skew part is unknown. T-F3 measures it. On CPU (`astra_cpu`), ODL's backprojection comes from the same projector matrix, so the CPU test is expected (hypothesis) to show symmetry at float32 round-off level. The CPU result therefore says nothing about the GPU operator, and the GPU variant of the test is required too.

**Do not test symmetry with autograd.** ODL defines the adjoint of $A^{*}$ as $A$ itself. A vector-Jacobian product through `backward_module∘forward_module` therefore returns $M^{T}_{\rm ODL}=M$ by construction, whatever ASTRA does. Only forward evaluations $\langle Mx,y\rangle$ vs $\langle x,My\rangle$ are informative.

### 3.4 What the CG step does: a ramp-weighted proximal step
- `b_t = λ_t·F(ŷ) + μ_t·x_t − R(x_t)` (`models.py:666`). Together with $H_t$, $x_{t+1}$ is the (4-step CG approximation of the) minimiser of
$$\Phi_t(x)=\frac{\lambda_t\sqrt2c}{2}\,\|G^{1/2}(Ax-\hat y)\|_2^2+\frac{\mu_t}{2}\,\Big\|x-\big(x_t-\tfrac1{\mu_t}R(x_t)\big)\Big\|_2^2 .$$
- So each SOLAR stage is a **forward-backward (proximal-gradient) step**:
  - a gradient-like step $-R/\mu_t$ on the learned prior;
  - then the proximal map of a **ramp-weighted** least-squares data term, solved inexactly by CG.
- The quadratic data term is the only "second-order" ingredient. $R$ is never differentiated, so this is not a Newton step on the full objective.
- This is the MoDL scheme (Aggarwal, Mani, Jacob, *MoDL: Model-Based Deep Learning Architecture for Inverse Problems*, IEEE TMI 38(2), 2019): a shared-weight prior plus a CG data-consistency block. The thesis should cite it as prior art. Verify the bib entry with `bibtex_auditor.py` before use.

**Spectral picture (parallel-beam heuristic, hypothesis to be measured).** For continuous parallel-beam data, $\sqrt2\,A^{*}GA\approx s\,P_\Omega$ restricted to frequencies below the cutoff. Here $s\approx\sqrt2\,\pi/\alpha_{\rm len}$ (*derived*: $\approx2.8$ at 90°, $\approx2.1$ at 120°). It ignores fan-beam magnification (≈ 890/600) and discretisation, so T-F3e must measure $s$. With $\hat y$ consistent, $Ax^\dagger=\hat y$:
$$H_t\approx(\lambda_ts+\mu_t)P_\Omega+\mu_tP_\Omega^\perp\ \Rightarrow\ x_{t+1}\approx P_\Omega\,\frac{\lambda_ts\,x^\dagger+\mu_tx_t-R(x_t)}{\lambda_ts+\mu_t}+P_\Omega^\perp\Big(x_t-\frac{R(x_t)}{\mu_t}\Big).$$

Consequences, each a hypothesis that T-F3c/T-D1 can check:
1. **CG converges in about 2 iterations.** $H_t$ has two eigenvalue clusters, so 4 CG iterations are close to an exact solve. Today's `cg_iters=4` may be more than needed (T-F3c measures $\|r_k\|/\|b\|$ for $k=1..8$).
2. **Band routing.** With the initial values (*derived*: $\lambda_0=\mathrm{softplus}(0.54)+10^{-4}=0.9993$, $\mu_0=\mathrm{softplus}(-2.25)+10^{-4}=0.1003$):
   - in the measured band, the iterate is reset close to the data, with weight $\lambda s/(\lambda s+\mu)$ close to 1;
   - in the void, the prior acts with step $1/\mu_t\approx10$.

   The CG step therefore sends the prior's update mostly into the void and suppresses it in the measured band. This works like a soft null-space projection (cf. Schwab, Antholzer, Haltmeier, *Deep null space learning for inverse problems*, Inverse Problems 2019; verify the bib entry). It is the mechanistic candidate for why replacing CG by one GD step costs −1.80 dB (abl-b, `hpc-uit:141770`).
3. **The ablation-b confound.** abl-b (`models.py:648-656`) removes two things at once:
   - (a) the exact proximal data step;
   - (b) the per-stage scaling $1/\mu_t$ of the shared prior. abl-b subtracts `grad_r` unscaled, with no per-stage factor.

   So "CG is the main contributor" really means "proximal DC plus per-stage prior step size". The thesis must state this.
4. **The ramp metric acts as a preconditioner.** $G\approx(AA^{*})^{-1}$ on the measured band, which makes $A^{*}GA$ close to a projector. Swapping in the true normal operator $A^{*}A$ (candidate iii-b) would spread the spectrum over the $1/|\omega|$ profile of $A^{*}A$, so 4 CG steps would stay far from converged at high frequency. **Hypothesis: (iii-b) would hurt, not help.**

### 3.5 What this means for CG on $(\lambda FA+\mu I)x=b$
- **Exact arithmetic, matched pair:** the system is SPD. CG is valid, monotone in the $H$-norm and division-safe ($p^THp\ge\mu\|p\|^2$).
- **astra_cuda:** the system is SPD + skew perturbation. CG's guarantees no longer hold.
  - With a small skew part (T-F3 ratio $\rho$ near float32 round-off up to about $10^{-3}$), 4 iterations behave like CG.
  - With a large one, `pAp` can become small or negative. `alpha = rs_old/(pAp+1e-7)` (`models.py:330`) has no guard against that.
  - In either case the 4-step CG is a fixed differentiable layer trained end-to-end, so the model does not need convergence to work. The thesis must not claim convergence guarantees or "Strictly SPD" without the T-F3 numbers.
- **Docstring vs code:** `models.py:297-303` and `:498` say $\lambda A^TA$ and "Adjoint $A^T$". The code uses $\sqrt2A^{*}GA$ and FBP.

### 3.6 Numerical test (spec: `spec-v2-diag.md`, T-F3a–e)
| Test | What | Pass/interpretation |
|---|---|---|
| a | 16 random pairs plus 8 structured pairs. $\rho=\dfrac{|\langle Mx,y\rangle-\langle x,My\rangle|}{\tfrac12(\|Mx\|\|y\|+\|x\|\|My\|)}$, inner products in float64 | Report max/median, on CPU and on GPU. No hard threshold: the value decides whether to add the curvature guard. |
| b | Rayleigh quotients $q(x)=\langle x,Mx\rangle/\|x\|^2$ on random, GT, measured-band and void-band vectors | PSD is refuted if any $q<-10^{-4}\,q_{\max}$ |
| c | Power iteration on $M$ gives $\lambda_{\max}$; shifted power iteration on $cI-M$ with $c=1.1\lambda_{\max}$ gives $\lambda_{\min}$ | Sign of $\lambda_{\min}$. Oscillating Rayleigh quotients mean complex pairs, i.e. a non-symmetric $M$. |
| d | Exact dense check on a 64×64 grid (32 views, 128 detectors, same arc and geometry): $\|M-M^T\|_F/\|M\|_F$ and `eigvalsh` of the symmetric part, float64 | Exact answer at small size (CPU only) |
| e | CG residual $\|r_k\|/\|b\|$, $k=1..8$, with v1 $\lambda_t,\mu_t$ and real $b_t$ from val slices; plus $s$ = Rayleigh quotient on GT | Decides `cg_iters` for v2 (see the proposal) |

## 4. Why SOLAR is closest to RegFormer at 90° and furthest at 120°

Measured anchors:
- SOLAR vs RegFormer: −0.34 dB at 90° (0/4) and −1.71 dB at 120° (0/4).
- SOLAR vs LEARN at 120°: −1.72 dB (0/4).
- abl-b: −1.80 dB at 90° and −1.50 dB at 120°.
- abl-a: −0.13 dB (1/4); abl-d: −0.18 dB (0/4).

Sources: `hpc-uit:136448`, `142523`, `141770`, `143289`. n = 4, so none of these statements carries significance.

**H1. Capacity and depth matter most at 120° (hypothesis).**
- Mechanism:
  - By §3.4, the void content of the final image is generated entirely by the prior: $\sum_t -R_t/\mu_t$ in $P_\Omega^\perp$.
  - At 120° the void is narrower (33%), and neighbouring measured directions constrain it, so a richer stage-specialised prior can infer more structure. That favours 14 untied blocks (RegFormer 1.2M, LEARN 841K) over one shared 87.8K block applied 8 times.
  - At 90° the void is 50%. All priors become information-limited and their outputs converge, so capacity pays less.
- Supporting observation: LEARN and RegFormer have very different blocks (CNN vs CNN+Swin) but reach the **same** 120° margin over SOLAR (−1.72 vs −1.71). Their common feature is K = 14 untied first-order stages, not the block design.
- Confirming evidence:
  - (i) Band-split error on val L110 with the existing checkpoints: $E_\Omega=\|P_\Omega(\hat x-x)\|^2$ and $E_\perp=\|P_\Omega^\perp(\hat x-x)\|^2$. H1 predicts that SOLAR's excess over RegFormer at 120° sits mainly in $E_\perp$.
  - (ii) v2-P (K = 14 untied) vs v2-F (K = 8 untied) vs v1 on val.
  - (iii) `loss_img` (not `train_loss`) of SOLAR above RegFormer's train MSE at 120°.

**H2. The proximal DC is worth most at 90° (hypothesis).**
- Mechanism: at 90° the FBP start and each prior update leak more error into the measured band. CG resets that band almost exactly every stage (§3.4 item 2). A first-order baseline with scalar step $\alpha_t$ (init 0.1, `RegFormer/models.py:214`) only contracts it by about $(1-\alpha_ts)$ per stage. That edge offsets SOLAR's capacity deficit at 90°.
- Weak support: abl-b costs −1.80 dB at 90° vs −1.50 dB at 120° (n = 4, not significant).
- Confirming evidence: band split as in H1. H2 predicts SOLAR's $E_\Omega$ below RegFormer's at 90°, and a smaller (or reversed) $E_\Omega$ gap at 120°.

**H3. The data-term weight differs by angle (hypothesis, low prior).**
- The gain $s\propto\pi/\alpha_{\rm len}$ (§3.4) is larger at 90°. With the learned $\lambda_t,\mu_t$ this changes how strongly measured-band data are imposed.
- Evidence: dump $\lambda_t,\mu_t$ from the 90° and 120° v1 checkpoints (T-D1), and measure $s$ per angle (T-F3e). If the learned $\mu_t$ at 120° is large, i.e. small prior steps $1/\mu_t$, the shared prior is being under-used at 120°. That would support H1 over H3.

**H4. Selection noise and metric mismatch (hypothesis).**
- Validation is one patient (L110). It separates SOLAR and RegFormer at 90° by only 0.0057 dB in best val_psnr, while the test gap is 0.34 dB (brief).
- SOLAR's val PSNR/SSIM use `data_range=1.0` with no clamping (`models.py:698-699`). The test (`baselines/eval_utils.py:215-224`) and the RegFormer/LEARN validation (`RegFormer/models.py:323-325`) use the per-slice GT (min, max) tuple, which also clamps predictions. So SOLAR's checkpoint was selected on a slightly different metric from the one it was tested on.
- The SOLAR-120 best checkpoint is epoch 17 of 30 (brief).
- Evidence: re-score all v1 epochs' L110 predictions with the test metric, or at least re-score the saved best and last checkpoints. If the best epoch under the test metric differs, part of the gap is selection.

**H5. LR schedule (hypothesis, low prior).**
- RegFormer and LEARN use `CosineAnnealingLR(T_max=5)` with epoch stepping (`RegFormer/models.py:287-299`, `LEARN/models.py:216-227`). Past `T_max` this is periodic: lr oscillates between 1e-4 and 1e-5 with period 10 epochs.
- SOLAR uses one cosine over `max_epochs` (`models.py:722-735`).
- Evidence: the val curves near epoch 29. If SOLAR-120 val_psnr is still rising at epoch 29, it is under-trained at E = 30.

**Caveat.** At 90° the comparison with LEARN carries no information: LEARN-90 (`hpc-uit:92482`) diverged and its selected checkpoint is epoch 8.

## 5. Other defects found

| ID | Defect | Where | Effect (hypothesis unless derived) |
|---|---|---|---|
| D1 | Effective initial prior step $1/\mu_0\approx10$ in the void and DC weight close to 1 in the measured band (*derived*, §3.4) | `models.py:579-584` | Not a bug. It explains the band routing. No change proposed. |
| D2 | CG early break `torch.max(rs_new) < 1e-6` uses an absolute threshold on a squared norm over 65,536 pixels | `models.py:336-337` | Probably never fires (T-F3e logs whether it does). Costs one GPU→CPU sync per iteration. For B > 1 the `max` semantics ("all samples converged") are correct. |
| D3 | No curvature guard: `alpha = rs_old/(pAp+1e-7)` | `models.py:330` | If the CUDA pair makes $p^THp\le0$, alpha becomes negative or huge. Guard in `spec-v2-hygiene.md`. |
| D4 | Aux sinogram loss target = input, in **unnormalised physical units**. Line integrals in mm of a [0,1] image are O(10–100) (hypothesis; T-F2b measures them). | `models.py:685-686` | A small $\Delta_\phi$ already makes `0.1·loss_sino` comparable to or larger than image MSE, so the term pins $\Delta_\phi\to0$. Consistent with the early `train_loss_epoch` ≫ `val_loss` at ep5 in the brief: if loss_img ≈ val_loss, then 0.1·loss_sino ≈ 0.0048 (*derived inference, check `loss_sino` in TensorBoard*). |
| D5 | Validation metric differs from the test metric and from the baselines' validation metric (see H4) | `models.py:698-699` vs `eval_utils.py:215-224` | Possible checkpoint mis-selection. Fix in `spec-v2-hygiene.md`. |
| D6 | AdamW weight decay 1e-4 on everything, including `raw_lambda`/`raw_mu`, norms, biases and relative-position tables | `models.py:723` | *Derived:* the decoupled decay shrinks a parameter by $\exp(-\sum_k \mathrm{lr}_k\cdot\mathrm{wd})\approx\exp(-246{,}540\cdot5.5\times10^{-5}\cdot10^{-4})\approx0.9986$ over 30 epochs. That is negligible. Hygiene only. |
| D7 | Sinogram branch applied **once**, before the loop, so the image domain never feeds back to it. The "dual-domain" interaction is one-way. | `models.py:634-643` | It limits what the branch can learn. Contrast Learned Primal-Dual (Adler & Öktem, IEEE TMI 2018), which alternates per stage. |
| D8 | Train/model operator mismatch. $y$ and $x_{\rm FBP}$ are computed on a **512×512** grid and then resized (`data/aapm/CTSlice_Provider_LA.py:252-254`, `:342`, `:359`, `:365-377`). The model's $A$ is on **256×256** (`models.py:596-601`). | data provider vs model | $y\neq A_{256}x_{\rm gt}$. Exact DC to $y$ biases the image slightly. Inside the measured arc, this mismatch is the **only** thing the sinogram branch could legitimately learn to correct. T-F2b measures $\varepsilon=\|y-A_{256}x_{\rm gt}\|/\|y\|$. |
| D9 | No stage conditioning: the shared $R_\theta$ does not know $t$. Only the scalars $\lambda_t,\mu_t$ vary per stage. | `models.py:663` | Part of F1. Untying (spec-v2-untie) removes it. |
| D10 | `shortcut` assigned but unused in the Swin block; comments say "Forward −60°→+60°" also at 90° | `models.py:420`, `:47`, `:188` | Cosmetic. |
| D11 | ODL `OperatorModule` round-trips every operator call GPU→NumPy→ASTRA→NumPy→GPU, and the ramp filter runs as a **CPU FFT** | `models.py:616`, `:623` | Part of the ≈1 min/epoch per operator pair (§6). A torch-native GPU ramp filter is a possible speed item. It needs profiling first and is not in v2. |
| D12 | The repo's RegFormer is not a "shifted-window" Swin (F4), although `SOLAR_ARCHITECTURE.md:459` says so | `RegFormer/models.py:105-140` | The thesis must describe the baseline as implemented. |

## 6. Derived cost model (MIG 2g.35gb, per training epoch of 8218 samples)

Fitted by hand on four measured epoch times: SOLAR 77.92, abl-a 52.18, abl-b 46.48, RegFormer 35.37 min. Model:
$$T\approx r\,N_R+o\,N_P+S,$$
- $N_R$ = regularizer calls per sample;
- $N_P$ = (A, FBP) operator pairs per sample, with forward and backward included in the coefficients;
- $S$ = cost of the sinogram branch.

Pair counts: full model $N_P=8\times(1+4)+0.5=40.5$; abl-b $8+0.5=8.5$. The fit gives:
- $o=(77.92-46.48)/32\approx0.98$ min;
- $S=77.92-52.18=25.7$ min;
- $r=(52.18-40.5\,o)/8\approx1.55$ min.

Consistency checks:
- RegFormer predicted $14r+14o\approx35.5$ min vs 35.37 measured.
- abl-c (conv sino branch) ≈ abl-a (52:10 vs 52:11), so almost all of $S$ is the Python scan.
- abl-d is 1:16:10: Swin costs ≈ 0.2 min per call more than the CNN.

Accuracy is roughly ±10% (it ignores memory effects). Any v2 run needs a 200-step timing smoke job before submission.

| Configuration | $N_R$ | $N_P$ | $S$ | Predicted min/epoch | ×today | Predicted h at E = 30 |
|---|---|---|---|---|---|---|
| v1 (K=8 tied, CG4) | 8 | 40.5 | 25.7 | 77.8 | 1.00 | 38.9 |
| v1 + fast scan | 8 | 40.5 | ~2 (hyp.) | 54 | 0.69 | 27 |
| K=8 untied, CG4, fast scan | 8 | 40.5+0.5 | ~2 | 54.6 | 0.70 | 27.3 |
| K=14 untied, CG4, fast scan | 14 | 70.5+0.5 | ~2 | 93.3 | 1.20 | 46.7 |
| K=14 untied, CG3, fast scan | 14 | 56.5+0.5 | ~2 | 79.6 | 1.02 | 39.8 |
| K=14 untied, CG3, **slow** scan | 14 | 57 | 25.7 | 103 | 1.32 | 51.6 |
| K=14 untied, CG4, **slow** scan | 14 | 71 | 25.7 | 117 | 1.50 | 58.5 (over the safety margin) |

The +0.5 pair is the extra $A x_{\rm gt}$ projection for the consistent sinogram target (`spec-v2-sinotarget.md`). $S_{\rm fast}\approx2$ min is a hypothesis; `spec-v2-fastscan.md` T3 measures it. If the kernel gives only a 5× speed-up, $S\approx5$ and the predictions move by +3 min/epoch.

## 7. Claims not supported by the code
The list is in `solar-v2-proposal.md` §8. The thesis must not repeat any of them.
