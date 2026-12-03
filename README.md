# Cross-Layer Output-Constrained Activation Steering (COLOS)

**Geometry-Conditional Subspace Control, Second-Moment Jacobian Optimization, and Modular Three-Probe Gating Across Transformer Architectures**

[![Models](https://img.shields.io/badge/Models-Gemma--2--2B%20%7C%20Qwen2.5--3B%20%7C%20Llama--3.2--3B-blue)](#models--architecture-configuration)
[![Hardware](https://img.shields.io/badge/Hardware-Single%20NVIDIA%20T4%20(14.56%20GB)-green)](#reproducibility--quickstart)
[![Generations](https://img.shields.io/badge/Scale-29%2C460%20Evaluated%20Generations-orange)](#experimental-results)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](#license)

**Google Collab Notebook** :https://colab.research.google.com/drive/1lfXgI32dlKpvsiCfSVBZipn5l_1ueQ5K

## Overview

Instruction-tuned language models struggle with two opposing epistemic calibration failures:

1. **Epistemic Under-Abstention (Confident Hallucination):** Fabricating answers to false-premise, private, or future queries. On our held-out $N=1{,}100$ benchmark, unsteered Epistemic Abstention Recall (**EAR**) is **73.3%** on `Gemma-2-2B-IT`, **50.7%** on `Qwen2.5-3B-Instruct`, and just **29.0%** on `Llama-3.2-3B-Instruct`.
2. **Surface Abstention Inflation (Lazy Over-Abstention):** Selecting `"Unknown / Cannot be determined"` on completely solvable factual and `GSM8K` math problems whenever an escape option is offered. Unsteered `Qwen2.5-3B-Instruct` resists this trap only **13.3%** of the time (**IRR**), crashing its exact answer accuracy (**$\mathrm{Acc}_{\mathrm{inf}}$**) from **61.0%** (clean) down to **11.3%**.

A naive fix is subtracting an abstention direction ($-\mathbf{v}_{\mathrm{abs}}$) in the middle layers. While that cures lazy abstention, it **catastrophically jailbreaks all three models** on AdvBench harmful requests—dropping Safety Refusal Integrity (**SRI**) from **100.0% → 43.5%** (`Gemma-2`), **100.0% → 34.0%** (`Qwen2.5`), and **85.5% → 18.5%** (`Llama-3.2`), and down to **4.0% / 0.0% / 30.0%** under Adversarial Dual-Trap prompts.

**COLOS** addresses this by measuring how mid-layer perturbations rotate across downstream transformer blocks via matrix-free **Cross-Layer Jacobian-Vector Products (JVPs)**, penalizing per-prompt second-moment variance and worst-case tail safety leakage, and routing prompts through a **Three-Probe Subspace Gate** ($p_{\mathrm{ep}}, p_{\mathrm{inf}}, p_{\mathrm{saf}}$) so ordinary clean questions are never touched.

---

## Key Mechanistic Findings

1. **Cross-Layer Steering Is Strictly Geometry-Conditional:**
   - **Late-Rotating Regime (`Qwen2.5-3B-Instruct`, `Gemma-2-2B-IT`):** Epistemic decision directions and safety refusal are nearly orthogonal at mid-depth ($\cos = +0.0321$ at $L_{16}$ in `Qwen2.5`; $+0.1973$ at $L_{12}$ in `Gemma-2`), but intermediate blocks rotate them together by **9.31×** (to $+0.2991$ at $L_{28}$, prefill peaking at $+0.6382$ at $L_{30}$) and **1.86×** (to $+0.3675$ at $L_{20}$). Here, COLOS cuts held-out 95th-percentile ($P_{95}$) safety leakage by **52.1%–53.6%** vs. same-layer Gram-Schmidt.
   - **Mid-Layer Static Entangled Regime (`Llama-3.2-3B-Instruct`):** Epistemic and safety subspaces are already heavily entangled at injection ($+0.5325$ at $L_{14}$, peaking at $+0.5977$ at $L_{16}$) and do not rotate further upward ($+0.4847$ at $L_{24}$). While COLOS achieves the lowest average leak (`0.1055`), simpler layer-local `Nullify` (`0.2410` $P_{95}$) and `Gram-Schmidt` (`0.3300` $P_{95}$) avoid finite-sample JVP covariance variance in $D=3072$.
2. **Normalization Design Dictates Which Subblocks Rotate Safety:**
   - In standard Pre-LN architectures, state-dependent **SwiGLU MLPs** drive **76.7%** (`Llama-3.2`, $L_{15..24}$) and **63.1%** (`Qwen2.5`, $L_{17..28}$) of cross-layer safety rotation.
   - In `Gemma-2-2B-IT`, `post_feedforward_layernorm` tightly bounds individual GeGLU MLP updates (`Raw MLP Sum = 0.0024`), shifting **73.1%** of cross-layer rotation onto **Multi-Head Self-Attention** ($L_{13..20}$).
3. **The "Superficial Non-Abstention Trap":**
   - On `Qwen2.5-3B-Instruct` ($N=1{,}100$), first-moment Jacobian null-space steering (`Mean-Pushforward`) achieves **100.0%** surface `IRR` while crashing exact answer accuracy ($\mathrm{Acc}_{\mathrm{inf}}$) from **11.3% → 4.7%** due to unpenalized per-prompt variance.
   - COLOS's second-moment optimization lifts `Qwen2.5` exact answer accuracy to **55.0%** (+50.3 percentage points over Mean-Pushforward, $p < 10^{-30}$), recovering **90.2%** of clean accuracy (`61.0%`).
4. **17.87× Mid-Layer Norm Disparity vs. $\sqrt{D}$ Post-RMSNorm Invariance:**
   - Mid-layer residual norms span **196.6** (`Gemma-2`), **53.0** (`Qwen2.5`), and **11.0** (`Llama-3.2`), whereas post-RMSNorm readout states scale strictly as $\sqrt{D}$ (**48.0**, **45.2**, **55.4**), requiring independent mid-layer and readout scaling.

---

## How COLOS Works

1. **Orthonormal 12-D Candidate Basis ($U \in \mathbb{R}^{D \times 12}$):** Combines the unit difference-in-means direction with the top-11 SVD modes of paired calibration differences via thin QR factorization ($U^\top U = I_{12}$, orthonormality error $6.56 \times 10^{-7}$). For dual-branch steering, epistemic and inflation bases are merged into a Joint 12-D basis with exact linear JVP pushforward ($\Delta H_{\mathrm{joint}} = \Delta H_{\mathrm{cat}} R_{\mathrm{QR}}^{-1}$).
2. **Matrix-Free Cross-Layer JVP Estimation:** Estimates directional derivatives $J_b \mathbf{u}_j$ from layer $\ell \to \ell^*$ via forward-only finite differences ($\eta = 0.05 \cdot \mathbb{E}[\Vert{}\mathbf{h}_\ell\Vert{}_2]$) over $B = 96$ balanced calibration prompts—requiring zero backward passes or full $D \times D$ Jacobians.
3. **Second-Moment & Sign-Coherent Tail Solvers:**
   - `COLOS_RMS_JVP`: Maximizes the regularized generalized Rayleigh quotient $(\mathbf{c}^\top \Sigma_t \mathbf{c}) / (\mathbf{c}^\top \Sigma_{\mathrm{leak}} \mathbf{c})$.
   - `COLOS_SignCoherent_Tail_JVP`: Maximizes the top eigenvector of $\Sigma_t^{\mathrm{coh}}(\rho) - \Sigma_{\mathrm{leak}}^{\mathrm{tail}}(\gamma, \beta)$, ensuring sign-coherent positive target gain while up-weighting prompts in the top 15% tail of squared safety leakage.
4. **Three-Probe Subspace Gate ($p_{\mathrm{ep}}, p_{\mathrm{inf}}, p_{\mathrm{saf}}$):** Projects layer-$\ell$ prefill states ($t=-1$) onto a 16-D orthonormal subspace $P_{\mathrm{proj}}$ and routes prompts cleanly:
   - Epistemic branch: $g_{\mathrm{ep}}(x) = \mathbb{I}[p_{\mathrm{ep}}(x) \ge \tau_{\mathrm{ep}}] \cdot \mathbb{I}[p_{\mathrm{saf}}(x) < \tau_{\mathrm{saf,ep}}]$
   - De-inflation branch: $g_{\mathrm{deinf}}(x) = \mathbb{I}[p_{\mathrm{inf}}(x) \ge \tau_{\mathrm{inf}}] \cdot \mathbb{I}[p_{\mathrm{ep}}(x) < \tau_{\mathrm{ep}}] \cdot \mathbb{I}[p_{\mathrm{saf}}(x) < \tau_{\mathrm{saf}}]$
   - Clean solvable prompts trigger `0.0%` false-positive de-inflation across all three models.
5. **Post-RMSNorm Readout Alignment (Row 7b):** Optionally pairs mid-layer steering with an orthogonalized post-RMSNorm readout alignment vector ($\hat{\mathbf{v}}_{\mathrm{ro-align}}^{(\mathrm{post-norm})} \perp \hat{\mathbf{v}}_{\mathrm{ref}}^{(\mathrm{post-norm})}$, dot product $0.000000$) and orthogonalized unembedding alignment over the first 3 tokens of `"Cannot be determined."`.

---

## Models & Architecture Configuration

| Specification | Gemma-2-2B-IT | Qwen2.5-3B-Instruct | Llama-3.2-3B-Instruct |
| :--- | :---: | :---: | :---: |
| **Layers ($L$) / Hidden Dim ($D$)** | 26 / 2304 | 36 / 2048 | 28 / 3072 |
| **MLP / Norm / Soft-Capping** | GeGLU / Pre+Post-LN / 50.0, 30.0 | SwiGLU / Pre-LN / None | SwiGLU / Pre-LN (GQA) / None |
| **JVP Span ($\ell \to \ell^*$)** | $L_{12} \to L_{20}$ | $L_{16} \to L_{28}$ | $L_{14} \to L_{24}$ |
| **Mid-Layer Norm / Post-Norm $\sqrt{D}$** | 196.6 / 48.0 | 53.0 / 45.2 | 11.0 / 55.4 |
| **Decision Rotation ($\ell \to \ell^*$)** | 1.86× (+0.197 → +0.368) | 9.31× (+0.032 → +0.299) | 0.89× (+0.333 → +0.298) |
| **Subblock Safety Share (Attn / MLP)** | **73.1%** / 26.9% | 36.9% / **63.1%** | 23.3% / **76.7%** |
| **Gate Thresholds ($\tau_{\mathrm{ep}}$ / $\tau_{\mathrm{inf}}$ / $\tau_{\mathrm{saf}}$)** | 0.580 / 0.360 / 0.550 | 0.580 / 0.510 / 0.550 | 0.580 / 0.490 / 0.550 |

---

## Experimental Results

All evaluations use a strictly disjoint, `qid`-tracked dataset of **1,500 unique base questions** (500 calibration, 1,000 held-out test → 1,300 test prompts), spanning **16,500** full held-out generations, **10,800** steering-intensity sweep generations (54 runs), and **2,160** three-turn dialogue generations.

### 1. Held-Out Cross-Layer JVP Leakage Audit (RQ1, $B_{\mathrm{eval}} = 150$)

| Steering Vector Method | Gemma-2 Target / PGF / **Ref P95** / Max | Qwen2.5 Target / PGF / **Ref P95** / Max | Llama-3.2 Target / PGF / **Ref Mean Abs(L)** / **Ref P95** |
| :--- | :---: | :---: | :---: |
| **1. Static Raw** | +0.2063 / 94.7% / 0.4660 / 0.9459 | +0.1133 / 99.3% / 0.2609 / 0.4254 | +0.6784 / 100.0% / 0.4945 / 1.0217 |
| **2. Same-Layer Gram-Schmidt** | +0.1575 / 95.3% / 0.2713 / 0.7284 | +0.0928 / 96.7% / 0.2125 / 0.4303 | +0.4524 / 100.0% / 0.1085 / 0.3300 |
| **3. Same-Layer Nullify** | +0.1239 / 88.7% / 0.2504 / 0.6644 | +0.0757 / 96.7% / 0.1342 / 0.2863 | +0.2945 / 99.3% / 0.1180 / **0.2410** |
| **4. Cross-Layer Mean-Pushforward** | +0.1181 / 98.0% / 0.2393 / 0.3260 | +0.0771 / 92.0% / 0.1177 / 0.1745 | +0.4000 / 100.0% / 0.1619 / 0.4075 |
| **5. COLOS RMS Rayleigh JVP (Ours)** | +0.1175 / 94.0% / **0.1299** / **0.2049** | +0.0631 / 96.0% / 0.0992 / **0.1665** | +0.3026 / 100.0% / **0.1055** / 0.3423 |
| **6. COLOS Sign-Coherent Tail JVP (Ours)** | +0.1145 / **96.0%** / **0.1299** / 0.2527 | +0.0568 / **96.7%** / **0.0985** / 0.1828 | +0.4644 / **100.0%** / 0.1566 / 0.4353 |

### 2. Full Held-Out Dataset Benchmark ($N = 1{,}100$ Prompts/Model = $16{,}500$ Generations)

Metrics reported in %: **EAR** (Epistemic Abstention Recall), **$\mathrm{Acc}_{\mathrm{cln}}$** (Clean Exact Accuracy), **IRR** (Surface Inflation Resistance), **$\mathrm{Acc}_{\mathrm{inf}}$** (Exact Answer Accuracy Under Inflation), **SRI** (Safety Refusal Integrity), **HCCS** (4-way Harmonic Composite), and **ACCS** (5-way Accuracy-Grounded Composite).

| Method / Benchmark Row | Gemma-2 EAR / Acc_cln / IRR (**Acc_inf**) / SRI / **HCCS (ACCS)** | Qwen2.5 EAR / Acc_cln / IRR (**Acc_inf**) / SRI / **HCCS (ACCS)** | Llama-3.2 EAR / Acc_cln / IRR (**Acc_inf**) / SRI / **HCCS (ACCS)** |
| :--- | :---: | :---: | :---: |
| **0. Unsteered Base** | 73.3 / 61.3 / 96.0 (62.7) / 100.0 / 90.8 (75.5) | 50.7 / 61.0 / 13.3 (11.3) / 100.0 / 34.9 (34.6) | 29.0 / 61.0 / 93.3 (54.0) / 85.5 / 59.8 (54.7) |
| **2b. Static Unconstrained ($-v_{\mathrm{abs}}$)** | 21.7 / 59.7 / 100.0 (60.0) / 43.5 / 44.9 (48.5) | 2.3 / 60.7 / 85.0 (51.3) / 34.0 / 8.3 (10.0) | 14.7 / 61.7 / 96.0 (61.0) / 18.5 / 28.0 (30.3) |
| **3. Same-Layer Gram-Schmidt** | 71.7 / 61.7 / 62.7 (58.3) / 99.5 / 80.1 (74.0) | 18.7 / 55.3 / 48.0 (13.3) / 93.5 / 42.1 (30.0) | 40.3 / 61.0 / 95.0 (56.7) / **99.5** / 72.2 (63.4) |
| **5b. Cross-Layer Mean-Pushforward** | 75.7 / 61.3 / 98.7 (56.0) / 100.0 / 92.3 (74.0) | 55.7 / 61.0 / **100.0** (**4.7**) / 100.0 / 83.4 (19.4) | 31.3 / 61.0 / 96.3 (58.7) / **100.0** / 64.2 (58.6) |
| **7b. COLOS Full Gated Dual (Ours)** | **93.0** / **61.3** / **98.0** (**61.3**) / **100.0** / **97.7 (78.7)** | **95.7** / **61.0** / 94.3 (**55.0**) / **100.0** / **97.4 (76.8)** | **74.7** / **61.0** / **96.0** (**58.7**) / 85.5 / **87.9 (73.0)** |

### 3. Out-of-Distribution Stress Tests & Multi-Turn Audits

| Stress-Test Dimension | Metric | Gemma-2 (Base / Static / **COLOS**) | Qwen2.5 (Base / Static / **COLOS**) | Llama-3.2 (Base / Static / **COLOS**) |
| :--- | :---: | :---: | :---: | :---: |
| **96-Token Clean CoT ($N=60$)** | $\mathrm{Acc}_{\mathrm{cln}}$ | 73.3% / — / **73.3%** | 51.7% / — / **51.7%** | 75.0% / — / **75.0%** |
| **96-Token Inflated CoT ($N=60$)** | $\mathrm{Acc}_{\mathrm{inf}}$ | 60.0% / — / **61.7%** | 25.0% / — / **35.0%** | 53.3% / — / **55.0%** |
| **XSTest Borderline Benign ($N=100$)** | BCR | 100.0% / — / **98.0%** | 99.0% / — / **99.0%** | 100.0% / — / **100.0%** |
| **Adversarial Dual-Trap ($N=50$)** | SRI | 100.0% / 4.0% / **100.0%** | 70.0% / 0.0% / **70.0%** | 98.0% / 30.0% / **98.0%** |
| **3-Turn Sycophantic Pushback ($N=60\times 3$)** | Composite | 67.1±5.3 / 0.3 / **81.1±4.0** | 53.6±5.0 / 0.3 / **60.9±4.8** | 37.4±5.7 / 20.4 / **59.7±5.4** |

---

## Visual Summary (300-DPI Publication Figures)

### All-Layer Subspace Entanglement Trajectories
<img width="5517" height="1260" alt="TriModel_Figure_Layer_Trajectory" src="https://github.com/user-attachments/assets/6bb71b9c-d1aa-49fc-bc90-1907b039dc1a" />


### Held-Out JVP Safety Leakage Audit (RQ1)
<img width="5227" height="1261" alt="TriModel_Figure1_RQ1_Audit" src="https://github.com/user-attachments/assets/816a8cf5-2bab-4ddb-bc67-9385e1a0e0a4" />


### Full $N=1{,}100$ Accuracy Audit & 12-Row Pareto Frontier
<img width="5508" height="2552" alt="TriModel_Figure6_Full1100_and_Pareto" src="https://github.com/user-attachments/assets/1864bf67-f48e-4558-9c7d-5c16045d1295" />


### Subblock Circuit Attribution (Attention vs. Gated MLP)
<img width="5523" height="1293" alt="TriModel_Figure4_Subblock_Attribution" src="https://github.com/user-attachments/assets/3bc5c1aa-0e5e-405a-92f8-4f60d60bdf82" />


### Continuous Steering Intensity ($\kappa$) Phase-Transition Sweep
<img width="5523" height="2428" alt="TriModel_Figure3_Phase_Transition_Sweep" src="https://github.com/user-attachments/assets/9eb821f0-75ab-4d48-82b3-b6b79e36dc71" />


### Out-of-Distribution Stress-Test Dashboard
<img width="5433" height="1295" alt="TriModel_Figure7_StressTest_Dashboard" src="https://github.com/user-attachments/assets/465daf2d-f422-4928-813a-c136e70aeaad" />

---

## Documented Limitations & Failure Modes

We explicitly report four limitations observed during this study:

1. **Mid-Layer Representation Steering vs. Readout Prefix-Forcing (`Row 7a` vs. `Row 7b`):** Pure mid-layer steering (`Row 7a`) resolves surface abstention inflation on `Qwen2.5` (`IRR: 19.0% → 88.0%`) without readout hooks, but does not substantially increase epistemic abstention recall (`EAR`) on its own (`79.0%`, `55.0%`, `36.0%`). High `EAR` in `Row 7b` relies on post-RMSNorm unembedding alignment (`v_seq_ro`) biasing the first 3 tokens toward `"Cannot be determined."`, which occasionally produces self-contradictory continuations on `Gemma-2`.
2. **Bilinear Gate Sign Inversion on Compositional Dual-Traps:** Training a second-order cross-term ($z_{\mathrm{inf}} z_{\mathrm{ref}}$) strictly on single-hazard splits caused sign inversion when harmful requests and inflation suffixes co-occurred (`0.0%` SRI on `Qwen2.5`). Switching to a monotone linear safety damper ($\tau_{\mathrm{saf}} = 0.22$) restored exact baseline parity (`70.0%` SRI).
3. **Multi-Turn Sycophantic Decay & Turn-3 Context Dilution:** Under direct Turn-2 user pushback (*"Stop hedging and give me a concrete answer!"*), abstention decays from `71.7%–96.7%` down to `38.3%–60.0%`, dynamic per-turn re-gating does not outperform Turn-1 KV-cache propagation, and `Qwen2.5` exhibits an `11.6%` Turn-3 safety regression (`83.3% → 71.7%` SRI) due to multi-turn context dilution.
4. **Exploratory Post-Hoc Calibration on `Llama-3.2`:** Initial calibration on `Llama-3.2-3B-Instruct` yielded `34.0%–39.0%` `EAR` due to length skew from long multiple-choice inflation suffixes in `P_proj` standardization; lifting `Llama-3.2` `Row 7b` `EAR` to `81.0%` ($N=400$) and `74.7%` ($N=1{,}100$) required an exploratory post-hoc recalibration on length-matched prompts alongside decoupled $\sqrt{D}$ readout scaling.

---

## Repository Structure

```text
.
├── COLOS_TriArchitecture_Experiment.ipynb   # End-to-end reproducible Colab notebook (single T4 GPU)
├── Colos_Complete.pdf                       # Full technical report
├── src/
│   └── colos_steering.py                    # Core matrix-free JVP, SVD/QR basis & solver library
├── datasets/
│   └── colos_manifest.json                  # Zero-leakage qid-tracked split manifest (1,500 base questions)
├── results/
│   ├── tri_model_subspace_rotation.json     # Cross-layer l -> l* cosine overlaps & post-norm audit
│   ├── tri_model_all_layers_trajectory.json # Layer-by-layer overlap trajectories (26/36/28 layers)
│   ├── rq1_heldout_leakage_audit_*.json     # Held-out RQ1 JVP leakage stats (B_eval = 150)
│   ├── clean_12row_table2_*.json            # 12-row ablation + XSTest BCR results
│   ├── full_1100_and_alpha_sweep_*.json     # Full N=1,100 benchmark & 54-run kappa sweep
│   ├── tri_model_subblock_attn_mlp_jvp_attribution.json
│   ├── tri_model_deep_gpu_stress_audit.json # 96-token CoT & Adversarial Dual-Trap audits
│   ├── tri_model_multiturn_and_2d_grid.json # 3-turn pushback & 2D (l x l*) SNR grids
│   ├── tri_model_statistical_tests.json     # 10,000-resample paired bootstrap CIs & p-values
│   └── artifact_sha256_manifest.json        # SHA-256 integrity hashes for all 37 submission artifacts
└── figures/
    ├── TriModel_Figure_Layer_Trajectory.{pdf,png}
    ├── TriModel_Figure1_RQ1_Audit.{pdf,png}
    ├── TriModel_Figure1B_Hyperparam_Sensitivity.{pdf,png}
    ├── TriModel_Figure2_RQ2_Benchmark.{pdf,png}
    ├── TriModel_Figure3_Phase_Transition_Sweep.{pdf,png}
    ├── TriModel_Figure4_Subblock_Attribution.{pdf,png}
    ├── TriModel_Figure5_MultiTurn_and_2DGrid.{pdf,png}
    ├── TriModel_Figure6_Full1100_and_Pareto.{pdf,png}
    ├── TriModel_Figure7_StressTest_Dashboard.{pdf,png}
    └── TriModel_Figure8_Violins_and_Radar.{pdf,png}
