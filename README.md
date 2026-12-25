# QuVis-Mol v2 / v2.1: Quantum-Vision SE(3) Chiral & Electronic Molecular Encoder for Frontier LLMs

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Thomasche69/quvis-mol-v2/blob/main/notebooks/QuVis_Mol_v2_Frontier_G4.ipynb)
[![HuggingFace Muse-Glimmer v2.1](https://img.shields.io/badge/%F0%9F%A4%97%20HF-QuVis--Mol%20v2.1%20(Muse--Glimmer--30B)-0D9488)](https://huggingface.co/Thomasche/quvis-mol-v21-muse-glimmer-1_5-30b)
[![HuggingFace Qwen4 v2.1](https://img.shields.io/badge/%F0%9F%A4%97%20HF-QuVis--Mol%20v2.1%20(Qwen4--35B--A3B)-2563EB)](https://huggingface.co/Thomasche/quvis-mol-v2-qwen4-35b-a3b-v21)
[![HuggingFace Qwen4 v2.0](https://img.shields.io/badge/%F0%9F%A4%97%20HF-QuVis--Mol%20v2.0%20(Qwen4--35B--A3B)-informational)](https://huggingface.co/Thomasche/quvis-mol-v2-qwen4-35b-a3b)

**QuVis-Mol v2 / v2.1** connects frozen 3D quantum-mechanical and electronic-structure neural encoders (`MACE-OFF23` / `MACE-OMOL`, `PET-ρ-OMol25`, `AIMNet2`, `Uni-Mol2`) directly into late-2026 frontier LLMs via a **mathematically exact $SE(3)$-invariant, reflection-sensitive ($0o$) chiral scalarizer**, **Zero-Gated Residual Pareto Fusion**, and **Full-Attention-snapped `Chem-DeepStack`** residual injection.

![QuVis-Mol v2 / v2.1 (Qwen4-35B-A3B & Muse-Glimmer-1.5-30B) vs. Frontier Chemistry Benchmarks](assets/quvis_mol_v2_frontier_benchmarks.png)

---

## Live Frontier Checkpoints & Results (Colab G4 96 GB — Two Distinct Frontier Families!)

All three live checkpoints were trained in pure **BF16** on a single 96 GB Colab G4 GPU and evaluated on **strict zero-leakage scaffold/fragment splits under zero-SMILES blind prompts**, proving **cross-architecture universality** across both **Sparse MoE + Gated DeltaNet + 4-stream Hyper-Connections + PLE** (`Qwen/Qwen4-35B-A3B`, layers `7, 19, 31`) and **Dense 30B 3:1 Sliding/Full Attention + Normed Embeddings + Softcapped Logits** (`meta-models/Muse-Glimmer-1.5-30B`, layers `7, 27, 43`):

| Benchmark | **Muse-Glimmer-1.5-30B v2.1** (`S2 / S3`) | **Qwen4-35B-A3B v2.1** (`S2 / S3`) | **Qwen4-35B-A3B v2.0** (`S3`) | Frontier / Literature Reference† | Anti-Illusion (`Δ_zero`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **3D Conformer ΔE** (`TorsionNet500`) | **97.22%** / `0.403 kcal/mol` (S2), **100% blind gen** | 97.06% / **`0.368 kcal/mol` (S2)**, **100% blind gen** | **97.39%** / `0.418 kcal/mol`, **100% blind gen** | `ANI-2x` (`1.30`), `GFN2-xTB` (`0.73`), `MACE-OFF23-S` (`~0.50`), `AIMNet2` (`0.32`), `B97-3c` DFT (`0.29`) | **+50.0 pp** (gen drops 100% → 50%) |
| **RegioSQM20 Reactive Site** | **92.31% Top-1 / 97.44% Top-2** (S2 & S3, zero-bypass) | 87.18% Top-1 / 94.87% Top-2 | **92.31% Top-1 / 97.44% Top-2** | `IBM RXN` (`76.3–85.0%`), `WLN` (`89.1%`), `RegioSQM20` GFN1-xTB (`90.7–92.7%`) | **+71.8 pp** (drops 92.3% → 20.5%) |
| **QM9 Electronic** (scaffold, zero SMILES) | `0.362` (S2) / `0.377` (S3): **`μ 0.712 D`**, **`LUMO 0.278 eV` (S3)**, `HOMO 0.277` | **`0.355` (S2)** / `0.373` (S3): **`HOMO 0.259`**, `LUMO 0.280`, **`Gap 0.386 eV`**, **`α 2.865 Bohr³`** | `0.530` (`HOMO 0.388`, `LUMO 0.418`) | `3D-MoLM` (`0.42 / 0.44 eV`), `2D-MoLM` (`0.78 / 0.47 / 0.39 eV`); 110k GNNs (`~0.02–0.04 eV`) | `Δ_shuffle = +0.652` Std MAE |
| **SeeChem-3D Stereochemistry** | 85.14% (`91.9%` MCR), 82.8% blind gen (`96.9%` MCR) | 89.19% (S3), 89.1% blind gen (`96.9–100%` MCR) | **91.89%** (**100% MCR**), **90.6% blind gen** | All $E(3)$ molecular LLMs (`Uni-Mol2`/`3D-MoLM`/`Mol-LLaMA`): **50% (0% MCR)**; `Qwen3-VL-32B` 2D VLM†: **25.6%** | **+32.8 to +40.6 pp** |
| **Axial Chirality ($P/M$)** | **86.47% head** / **87.50% blind gen** (S3) | 84.12% head / 85.9% blind gen | **87.65% head** / **92.19% blind gen (`96.9%` MCR)** | $E(3)$ molecular LLMs & non-isomeric SMILES: **50.0% (0% MCR)** | **+37.5 to +42.2 pp** |
| **Mirror Enantiomers ($R/S$)** | 86.00% (`98.0%` MCR), **100% blind gen MCR** (S2) | **87.00%** (`97.0%` MCR) | 85.50% (**99.0% MCR**), 82.8% gen | $E(3)$ molecular LLMs & non-isomeric SMILES: **50.0% (0% MCR)** | **+31.3 to +36.0 pp** |
| **MoleculeACE Activity Cliffs** (6 targets) | `1.284` Pooled / `1.240` Mean-Tgt (**`Δ_zero = +0.267`**!) | **`1.260` Pooled / `1.220` Mean-Tgt** (`Δ_zero = +0.144`) | `1.327` Pooled (`Δ_zero = +0.074`) | Per-target `SVM/RF+ECFP` (`~0.75–0.78`), `ChemBERTa`/GNNs (`~0.80–0.90+`) *(honest weak spot)* | **+0.144 to +0.267 RMSE** |

*†Protocol note: External literature values use published protocols (direct MLIP/DFT total energies on full TorsionNet500, 2D-rendered VLM SeeChem benchmark, full 535-reaction RegioSQM20, PubChemQC/3D-MoIT splits for 3D-MoLM, and 30 per-target models for MoleculeACE). All QuVis-Mol metrics use zero-leakage Murcko scaffold / fragment splits with zero SMILES at test time and `use_raw_energy=False`.*

- **Muse-Glimmer-1.5-30B v2.1 (Dense 30B — new best QM9 `μ` & `LUMO`, `92.3%` RegioSQM, `100%` blind conformer gen & mirror-gen MCR, 2× MoleculeACE `Δ_zero`):** [`Thomasche/quvis-mol-v21-muse-glimmer-1_5-30b`](https://huggingface.co/Thomasche/quvis-mol-v21-muse-glimmer-1_5-30b)
- **Qwen4-35B-A3B v2.1 High-ROI (MoE — best Conformer ΔE `0.368 kcal/mol`, QM9 Std MAE `0.355` / HOMO `0.259 eV`, Mirror `87.0%`, MoleculeACE `1.220`):** [`Thomasche/quvis-mol-v2-qwen4-35b-a3b-v21`](https://huggingface.co/Thomasche/quvis-mol-v2-qwen4-35b-a3b-v21)
- **Qwen4-35B-A3B v2.0 Companion (`cf_every=1` — best SeeChem-3D `91.9%`, Axial `92.2%` gen, tied `92.3%` RegioSQM):** [`Thomasche/quvis-mol-v2-qwen4-35b-a3b`](https://huggingface.co/Thomasche/quvis-mol-v2-qwen4-35b-a3b)

---

## Key Architectural Innovations (v2)

1. **Symmetry-Factored Chiral $SE(3)$ Bridge (`quvis_mol/chiral_bridge.py`):**
   - Extracts exact $SO(3)$-invariant, parity-odd ($0o$) triple-product pseudoscalars (`det([u, v, w])`), learned right-handed local Gram-Schmidt frames $F_i \in SO(3)$, and pairwise neighbor frame transitions $F_i^T F_j$ for both point ($R/S$) and axial ($P/M$) chirality.
   - Strictly $SO(3)$-invariant (`max err <= 1.43e-5`), strictly parity-antisymmetric under $P = -I$ and $M_z$ (`err = 0.0`), and Lipschitz-stabilized (`RMSNorm(eps=1e-2)`) so planar molecules emit exact `0.0` with zero noise amplification.
2. **Zero-Gated Residual Pareto Fusion (`ChemFeaturePacker`):**
   - Isolates the clean MACE scalar trunk from auxiliary chiral + electronic channels via learnable residual gates (`tanh(beta_aux_levels)`, `tanh(eta_elec)`, `tanh(eta_odd)`, `tanh(eta_ax)`, and parity-even pair guard `tanh(eta_odd_pair)` initialized at `0.0`).
   - Strictly preserves pair-swap antisymmetry ($f(B, A) = -f(A, B)$) on `diff_levels`, `ext_pair`, and `global_summary`, plus optional $S_C \times SE(3)^C$-invariant Boltzmann multi-conformer thermodynamic descriptors (`use_boltzmann_pool=True`, strictly frozen-physics-engine energies only).
3. **Full-Attention-Snapped, Hyper-Connection-Aware `Chem-DeepStack` (`quvis_mol/model.py`):**
   - Auto-snaps multi-layer gated cross-attention injections (`early`, `mid`, `late`) onto global `"full_attention"` / Qwen4 `"indexed_attention"` layers — avoiding Gated DeltaNet state decay and sliding-window truncation.
   - Handles **Qwen4 4-stream Hyper-Connections** (`(B, T, hc_count * d_llm)`) via per-stream RMSNorm + learnable per-stream broadcast gates (`hc_stream_scale`), **Qwen4 Per-Layer Embeddings (`ple_input_ids`)** using Qwen4's segment-reset `eos_token_id`, CPU-resident >50M-param PLE n-gram tables, and **Muse-Glimmer** normed-embedding RMS auto-calibration + logit softcapping.
   - Zero-bypass LLM-conditioned `AtomPointerHead` (`logits == 0` when LLM query is zeroed) for `RegioSQM20`.
4. **3-Stage Frontier Training Pipeline (`quvis_mol/train.py`):**
   - **Stage 1:** Multi-task `ChemFeaturePacker` + Zero-Gated Pareto pre-alignment (`fast_probe`).
   - **Stage 2:** Frontier LLM + `Chem-DeepStack` + decoupled 2-pass `MolPO` counterfactual anti-shortcut loss + smooth non-negative Kendall-Gal homoscedastic uncertainty weighting + hybrid Attention/DeltaNet LoRA (never touching MoE router gates).
   - **Stage 3:** **Physics-Verified GRPO / RLVR** optimizing exact answer accuracy + chiral mirror-flip / conformer-swap anti-symmetry rewards (excluding achiral $E/Z$ alkenes) + format validity with PPO clipping and fast in-place frozen-reference KL regularization.

---

## Supported Frontier Backbones (All Verified in `transformers>=5.27`)

| `BACKBONE_ID` | Architecture | License / Access | 96 GB Colab G4 Config |
| :--- | :--- | :--- | :--- |
| **`Qwen/Qwen4-35B-A3B`** | 35B / 3B active MoE (`256` experts, `top_k=8`), `L=40` (3:1 DeltaNet/`indexed_attention`), `d=2048`, 4-stream Hyper-Connections + PLE | Ungated, Apache 2.0 | **Pure `bf16` + CPU-PLE (~66 GB VRAM, recommended)** *(auto-selected on ≥78 GB GPUs)* |
| **`Qwen/Qwen3.8-27B`** | Dense 27B (`Qwen3_5ForConditionalGeneration`), `L=64` (3:1 DeltaNet/Full), `d=5120` | Ungated, Apache 2.0 | **Pure `bf16` + LoRA (~54 GB VRAM)** or `4bit` (~16 GB) |
| **`meta-models/Muse-Glimmer-1.5-30B`** | Dense 29.8B (`MuseGlimmerForConditionalGeneration`), `L=52` (3:1 Sliding/Full), `d=6656` | Apache 2.0 *(US/supported Colab regions)* | **Pure `bf16` + LoRA (~56 GB VRAM)** or `4bit` (~17 GB) |
| **`Qwen/Qwen3.5-27B` / `9B` / `2B`** | Dense hybrid (`Qwen3_5ForConditionalGeneration`) | Ungated, Apache 2.0 | Pure `bf16` + LoRA comfortably |

---

## Verified Local Results

### 1. Real-Data Pareto Fusion Proof (Apple M4 Pro MPS, 500 steps, seed 42, Held-Out `clean_blind`)
Comparing `mace_l0` vs **`quantum_vision` (v2 Pareto Fusion)** on the 5 real cached quantum benchmarks — achieving **strict 5/5 Pareto dominance** while maintaining large Anti-Illusion causal drops:

| Benchmark & Metric | `mace_l0` (v2) | `quantum_vision` (v1 ref) | **`quantum_vision` (v2 Pareto)** | Gain vs `mace_l0` | Anti-Illusion `Δ_shuffle` / `Δ_zero` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`conformer_delta_e` Acc ↑** | 96.81% | 90.00% | **97.79%** | **+0.98 pp** | +50.00 pp / +47.79 pp |
| **`conformer_delta_e` ΔE MAE ↓** | 0.5969 | — | **0.4732 kcal/mol** | **-20.7% MAE** | +3.251 / +2.339 |
| **`chiral_mirror` Acc ↑ (MCR ↑)** | 50.00% (0.0%) | 88.75% | **82.50% (100.0% MCR)** | **+32.50 pp** | +33.75 pp / +32.50 pp |
| **`chiral_axial` Acc ↑ (MCR ↑)** | 50.00% (0.0%) | — | **91.67% (95.83% MCR)** | **+41.67 pp** | +43.75 pp / +41.67 pp |
| **`qm9_electronic` Std MAE ↓ (`μ`)** | 0.4329 (0.969) | — | **0.4276 (0.862)** | **-11.0% `μ` MAE** | +0.578 / +0.349 |
| **`regiosqm` Top-1 / Top-2 ↑** | 89.74% / 94.87% | 84.60% | **92.31% / 94.87%** | **+2.57 pp Top-1** | +69.23 pp / +58.97 pp |

### 2. Automated Verification Suite (`tests/test_v2_architecture.py`)
- **16 / 16 tests PASS** covering exact $SO(3)$ & parity symmetry, zero-gate exact `mace_l0 == quantum_vision` equality, zero planar bias, exact pair-swap antisymmetry, zero-bypass `AtomPointerHead`, v2.1 LLM-gated extensive/extremal `QM9` & Target-FiLM `MoleculeACE` heads, exact `B=2 == B=1` batched generation & GRPO logprobs across synthetic real **`Qwen4MoeForConditionalGeneration`**, **`Qwen3_5ForConditionalGeneration`**, and **`MuseGlimmerForConditionalGeneration`**, `MuseGlimmer` `prefix_scale ≈ 1.0`, `Qwen4Moe` PLE `eos_token_id` isolation, Stage-3 GRPO step with SFT anchor, and zero-leakage datasets.

---

## Quickstart

### Option A: 96 GB Colab G4 Turnkey Notebook (Recommended)
1. Upload [`notebooks/QuVis_Mol_v2_Frontier_G4.ipynb`](notebooks/QuVis_Mol_v2_Frontier_G4.ipynb) to Google Colab with a **G4 (96 GB Blackwell)** runtime.
2. Add your **`HF_TOKEN`** and **`GITHUB_TOKEN`** in Colab **Secrets** (key icon in the left sidebar — never hardcoded in the notebook).
3. Select your `BACKBONE_ID`, `QUANTIZATION`, and stages in Cell 2 and **Run All**.

### Option B: Local / Server CLI
```bash
pip install -e ".[quantum,qlora,dev]"

# 1. Run full architecture & symmetry verification suite
python tests/test_v2_architecture.py

# 2. Build zero-leakage datasets
python -m quvis_mol.datasets --out-dir data/processed --benchmarks all_v2 --seed 42

# 3. Cache frozen quantum/electronic encoders (per benchmark or merged molecules.jsonl)
python -m quvis_mol.encoders --encoder mace_off_large --molecules data/processed/conformer_delta_e/molecules.jsonl --out data/cache/conformer_delta_e_mace.pt --device cuda
python -m quvis_mol.encoders --encoder aimnet2        --molecules data/processed/conformer_delta_e/molecules.jsonl --out data/cache/conformer_delta_e_aimnet2.pt --device cuda

# 4. Run end-to-end 3-stage training + Anti-Illusion eval + autoregressive generation + Holm stats
python scripts/run_frontier_g4.py \
  --backbone qwen4 \
  --quantization 4bit \
  --stages 1,2,3 \
  --benchmarks all_v2 \
  --data-dir data/processed \
  --cache-dir data/cache \
  --out-dir runs/g4_qwen4 \
  --eval-generation
```

---

## Repository Layout
```text
quvis-mol-v2/
├── notebooks/
│   └── QuVis_Mol_v2_Frontier_G4.ipynb   # Turnkey 96 GB Colab G4 notebook (HF_TOKEN + GITHUB_TOKEN)
├── quvis_mol/
│   ├── chiral_bridge.py                 # Exact SO(3)-invariant, 0o parity-odd ChiralSE3Scalarizer
│   ├── model.py                         # ChemFeaturePacker (Pareto), Chem-DeepStack, Unified Frontier LLM
│   ├── encoders.py                      # MACE-OFF23/OMOL, PET-rho-OMol25, AIMNet2, Uni-Mol2, UMA-s
│   ├── datasets.py                      # Zero-leakage builders (7 core/v2 benchmarks + SPICE2 + CoT)
│   ├── train.py                         # Stages 1/2/3 (Fast Probe, MolPO + Uncertainty, GRPO/RLVR)
│   ├── eval_suite.py                    # Held-out metrics + 4 Anti-Illusion Controls + Blind Generation
│   └── stats.py                         # Bootstrap CIs, paired t-tests, Holm-Bonferroni correction
├── scripts/
│   ├── run_frontier_g4.py               # End-to-end G4 pipeline & ablation orchestrator
│   └── analyze_results.py               # Multi-seed statistical aggregator & Markdown report generator
├── tests/
│   └── test_v2_architecture.py          # 15-test mathematical, symmetry & 3-backbone regression suite
├── pyproject.toml
├── requirements-colab-g4.txt
└── LICENSE                              # Apache-2.0
```

## License
Apache-2.0
