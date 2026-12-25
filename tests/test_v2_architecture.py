"""Comprehensive unit & integration test suite for QuVis-Mol v2 architecture.

Covers:
  1. ChiralSE3Scalarizer exact SO(3) rotation invariance (< 1e-4) and P=-I parity antisymmetry (< 1e-4)
  2. ChemFeaturePacker Zero-Gated Residual Pareto Fusion:
       - exact 0.0 mirror invariance for `unimol2` & `mace_l0`
       - strictly nonzero mirror sensitivity for `mace_chiral` & `quantum_vision`
       - exact pair-swap antisymmetry on `ext_pair`
       - Boltzmann multi-conformer S_C permutation invariance & nonzero sensitivity for C > 1
       - gradient flow to `beta_aux_levels`, `eta_elec`, `eta_odd`, `eta_ax`, `eta_boltz`
  3. MultiTaskUncertaintyLoss finite loss & gradients across all benchmarks (incl. seechem_3d & chem_instruct)
  4. All 3 Frontier Backbones using real synthetic tiny configs from `transformers==5.27.1`:
       - Qwen3_5ForConditionalGeneration (8L, 3:1 linear/full attention, d=64, dense)
       - Qwen4MoeForConditionalGeneration (8L, 3:1 linear/indexed attention, d=64, hc_count=4, PLE, MoE 8x2)
       - MuseGlimmerForConditionalGeneration (8L, sliding/full attention, d=64, softcap=20.0)
     Testing vision tower drop, hybrid LoRA auto-detection (no MoE router gate!),
     Chem-DeepStack full-attention auto-snapping, forward+backward gradients, MolPO
     2-pass counterfactual backward, generate_text, and trainable checkpoint save/reload.
  5. Stage-3 GRPO verifiable reward (accuracy + mirror anti-symmetry + format bonus) + 1 live GRPO step.
  6. `quvis_mol.datasets` self-test & offline `seechem_3d` build verification.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

try:
    import pytest
except ImportError:  # Allow direct execution when pytest is not installed in venv
    class _DummyMark:
        @staticmethod
        def parametrize(*_args: Any, **_kwargs: Any):
            return lambda fn: fn

    class _DummyPytest:
        mark = _DummyMark()

    pytest = _DummyPytest()  # type: ignore[assignment]

import torch
from transformers import (
    MuseGlimmerConfig,
    MuseGlimmerForConditionalGeneration,
    MuseGlimmerTextConfig,
    MuseGlimmerVisionConfig,
    Qwen3_5Config,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5TextConfig,
    Qwen3_5VisionConfig,
    Qwen4MoeConfig,
    Qwen4MoeForConditionalGeneration,
    Qwen4MoeTextConfig,
    Qwen4MoeVisionConfig,
)

from quvis_mol.chiral_bridge import ChiralSE3Scalarizer, _random_so3_matrix as random_so3_matrix
from quvis_mol.datasets import (
    build_chem_instruct,
    build_seechem_3d,
    build_spice2_conformers,
    load_benchmark,
    run_self_test,
)
from quvis_mol.model import (
    AtomPointerHead,
    ChemFeaturePacker,
    DeepStackGatedInjector,
    FeatureDims,
    ModelConfig,
    MultiTaskUncertaintyLoss,
    QuantumVisionLLM,
    compute_counterfactual_margin_weights,
)
from quvis_mol.train import (
    FeatureCacheStore,
    _choose_counterfactual_kwargs,
    compute_verifiable_reward,
    grpo_step,
    load_task_records,
    parse_benchmark_list,
    parse_generated_answer,
)


# ---------------------------------------------------------------------------
# Synthetic Fixtures & Helpers
# ---------------------------------------------------------------------------

class TinyTokenizer:
    """Minimal deterministic tokenizer compatible with `generate_text` and GRPO."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        ids = [3 + (ord(ch) % (self.vocab_size - 4)) for ch in text[:64]]
        return ids or [3]

    def batch_decode(self, sequences: torch.Tensor, skip_special_tokens: bool = True) -> List[str]:
        out: List[str] = []
        for row in sequences.detach().cpu().tolist():
            toks = [t for t in row if (not skip_special_tokens or t not in (0, 1, 2))]
            # Map first token parity to deterministic R/S answer so GRPO rewards exercise cleanly
            if not toks:
                out.append("")
            elif toks[0] % 2 == 0:
                out.append("<answer>R</answer>")
            else:
                out.append("<answer>S</answer>")
        return out


def _tiny_fdims() -> FeatureDims:
    return FeatureDims(
        unimol_atom=16,
        unimol_mol=16,
        mace_l0=16,
        mace_l1=8,
        mace_l2=4,
        mace_l0_final=16,
        rho_l0=8,
        rho_l1=6,
        rho_l2=4,
        aimnet_aim=16,
        aimnet_charge_dim=1,
    )


def _make_chiral_mol(seed: int = 7, n_atoms: int = 6, conformer_energies: List[float] | None = None) -> Dict[str, Any]:
    g = torch.Generator().manual_seed(seed)
    pos = torch.randn((n_atoms, 3), generator=g) * 1.4
    # Break any accidental planarity
    pos[0] = torch.tensor([0.0, 0.0, 0.0])
    pos[1] = torch.tensor([1.4, 0.1, 0.0])
    pos[2] = torch.tensor([-0.5, 1.3, 0.2])
    pos[3] = torch.tensor([-0.3, -0.6, 1.35])
    md: Dict[str, Any] = {
        "mol_id": f"mol_{seed}",
        "z": torch.tensor([6, 7, 8, 9, 1, 1][:n_atoms], dtype=torch.long),
        "pos": pos,
        "unimol_atom": torch.randn((n_atoms, 16), generator=g),
        "unimol_mol": torch.randn((16,), generator=g),
        "mace_l0": torch.randn((n_atoms, 16), generator=g),
        "mace_l1": torch.randn((n_atoms, 8, 3), generator=g),
        "mace_l2": torch.randn((n_atoms, 4, 5), generator=g),
        "mace_l0_final": torch.randn((n_atoms, 16), generator=g),
        "rho_l0": torch.randn((n_atoms, 8), generator=g),
        "rho_l1": torch.randn((n_atoms, 6, 3), generator=g),
        "rho_l2": torch.randn((n_atoms, 4, 5), generator=g),
        "aim": torch.randn((n_atoms, 16), generator=g),
        "charges": torch.randn((n_atoms, 1), generator=g) * 0.2,
        "dipole": torch.randn((3,), generator=g),
        "mace_forces_norm": torch.rand((n_atoms,), generator=g),
    }
    if conformer_energies is not None:
        md["encoder_conformer_energies_kcal"] = conformer_energies
    return md


def _make_llm_batch(batch_size: int = 2, benchmark: str = "chiral_mirror", is_pair: bool = False) -> Dict[str, Any]:
    mol_a = [_make_chiral_mol(seed=10 + i) for i in range(batch_size)]
    mol_b = [_make_chiral_mol(seed=50 + i) for i in range(batch_size)] if is_pair else [None] * batch_size
    prompt_ids = torch.randint(3, 120, (batch_size, 6), dtype=torch.long)
    target_ids = torch.randint(3, 120, (batch_size, 3), dtype=torch.long)
    input_ids = torch.cat([prompt_ids, target_ids], dim=1)
    attention_mask = torch.ones_like(input_ids)
    labels = torch.cat([torch.full_like(prompt_ids, -100), target_ids], dim=1)
    y_cls = torch.tensor([float(i % 2) for i in range(batch_size)], dtype=torch.float32)
    y_reg = torch.tensor([0.75 * (i + 1) for i in range(batch_size)], dtype=torch.float32)
    return {
        "task_ids": [f"t_{i}" for i in range(batch_size)],
        "benchmarks": [benchmark] * batch_size,
        "mol_ids": [[f"mol_{10 + i}"] + ([f"mol_{50 + i}"] if is_pair else []) for i in range(batch_size)],
        "mol_a": mol_a,
        "mol_b": mol_b,
        "smiles": ["CC(O)F"] * batch_size,
        "prompt_texts": ["Determine R or S."] * batch_size,
        "target_texts": ["R" if i % 2 == 0 else "S" for i in range(batch_size)],
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "prompt_last_idx": torch.full((batch_size,), 5, dtype=torch.long),
        "prompt_input_ids": prompt_ids,
        "prompt_attention_mask": torch.ones_like(prompt_ids),
        "targets": {
            "y_cls": y_cls,
            "y_cls_mask": torch.ones(batch_size, dtype=torch.bool),
            "y_reg": y_reg,
            "y_reg_mask": torch.ones(batch_size, dtype=torch.bool),
        },
    }


def _build_tiny_frontier_backbone(family: str) -> Tuple[torch.nn.Module, str, bool]:
    """Instantiate real synthetic tiny frontier backbones from `transformers==5.27.1`.

    Returns `(model, expected_full_layer_type, is_moe)`.
    """
    torch.manual_seed(123)
    if family == "qwen3_5":
        cfg = Qwen3_5Config(
            text_config=Qwen3_5TextConfig(
                vocab_size=256,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=8,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
                linear_num_key_heads=2,
                linear_num_value_heads=4,
                linear_key_head_dim=16,
                linear_value_head_dim=16,
                linear_conv_kernel_dim=4,
                full_attention_interval=4,
                eos_token_id=2,
                pad_token_id=0,
                bos_token_id=1,
            ),
            vision_config=Qwen3_5VisionConfig(
                depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64
            ),
        )
        return Qwen3_5ForConditionalGeneration(cfg), "full_attention", False

    if family == "qwen4_moe":
        cfg = Qwen4MoeConfig(
            text_config=Qwen4MoeTextConfig(
                vocab_size=256,
                hidden_size=64,
                intermediate_size=128,
                moe_intermediate_size=64,
                shared_expert_intermediate_size=64,
                num_hidden_layers=8,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
                linear_num_key_heads=2,
                linear_num_value_heads=4,
                linear_key_head_dim=16,
                linear_value_head_dim=16,
                linear_conv_kernel_dim=4,
                full_attention_interval=4,
                num_experts=8,
                num_experts_per_tok=2,
                hc_count=4,
                hc_lowrank=16,
                ple_layer_ids=[1],
                ple_embed_dim=32,
                ple_conv_kernel_size=4,
                eos_token_id=2,
                pad_token_id=0,
                bos_token_id=1,
                num_mtp_layers=0,
            ),
            vision_config=Qwen4MoeVisionConfig(
                depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64
            ),
        )
        return Qwen4MoeForConditionalGeneration(cfg), "indexed_attention", True

    if family == "muse_glimmer":
        cfg = MuseGlimmerConfig(
            text_config=MuseGlimmerTextConfig(
                vocab_size=256,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=8,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
                sliding_window=32,
                final_logit_softcapping=20.0,
                eos_token_id=2,
                pad_token_id=0,
                bos_token_id=1,
                layer_types=[
                    "sliding_attention",
                    "sliding_attention",
                    "sliding_attention",
                    "full_attention",
                    "sliding_attention",
                    "sliding_attention",
                    "sliding_attention",
                    "full_attention",
                ],
            ),
            vision_config=MuseGlimmerVisionConfig(
                num_hidden_layers=1, hidden_size=32, intermediate_size=64, num_attention_heads=2
            ),
            projector_hidden_size=32,
        )
        return MuseGlimmerForConditionalGeneration(cfg), "full_attention", False

    raise ValueError(f"Unknown family: {family}")


# ---------------------------------------------------------------------------
# Test 1: ChiralSE3Scalarizer Exact SO(3) Invariance & P=-I Parity Antisymmetry
# ---------------------------------------------------------------------------

def test_chiral_se3_scalarizer_so3_and_parity() -> None:
    torch.manual_seed(42)
    scal = ChiralSE3Scalarizer(c0=16, c1=12, c2=0, out_dim=64, knn=4, cutoff=5.0)
    scal.eval()

    n = 8
    h0 = torch.randn(n, 16)
    h1 = torch.randn(n, 12, 3)
    coords = torch.randn(n, 3) * 1.5
    batch = torch.zeros(n, dtype=torch.long)

    with torch.no_grad():
        base = scal(h0, h1, coords=coords, batch=batch, return_components=True)

        # Proper rotation R in SO(3) (det = +1)
        R = random_so3_matrix(torch.Generator().manual_seed(99), h0.device)
        h1_rot = torch.einsum("ncj,kj->nck", h1, R)
        coords_rot = coords @ R.T
        rot = scal(h0, h1_rot, coords=coords_rot, batch=batch, return_components=True)

        assert (rot["out"] - base["out"]).abs().max().item() < 1e-4
        assert (rot["pseudoscalars_0o"] - base["pseudoscalars_0o"]).abs().max().item() < 1e-4

        # Spatial inversion P = -I (det = -1)
        inv = scal(h0, -h1, coords=-coords, batch=batch, return_components=True)
        # Parity-even block strictly invariant; parity-odd block strictly flips sign!
        assert (inv["even_0e"] - base["even_0e"]).abs().max().item() < 1e-4
        assert (inv["pseudoscalars_0o"] + base["pseudoscalars_0o"]).abs().max().item() < 1e-4
        assert base["pseudoscalars_0o"].abs().max().item() > 1e-2


# ---------------------------------------------------------------------------
# Test 2: ChemFeaturePacker Zero-Gated Pareto Fusion + Boltzmann + Gradients
# ---------------------------------------------------------------------------

def test_chem_feature_packer_pareto_mirror_pair_boltzmann_and_grads() -> None:
    torch.manual_seed(7)
    fdims = _tiny_fdims()
    mol_a = _make_chiral_mol(seed=101, conformer_energies=[0.0, 0.6, 1.4, 2.2])
    mol_b = _make_chiral_mol(seed=202, conformer_energies=[0.0, 0.9, 1.8])

    # (a) Exact 0.0 mirror invariance on unimol2 & mace_l0
    for arm in ("unimol2", "mace_l0"):
        packer = ChemFeaturePacker(arm=arm, feature_dims=fdims, d_level=64, chiral_out_dim=32, dropout=0.0)
        packer.eval()
        with torch.no_grad():
            p_orig = packer([mol_a], mirror_flip=False)
            p_mir = packer([mol_a], mirror_flip=True)
        assert (p_orig.level_0 - p_mir.level_0).abs().max().item() == 0.0
        assert (p_orig.global_summary - p_mir.global_summary).abs().max().item() == 0.0

    # (b) Strictly nonzero mirror sensitivity on mace_chiral & quantum_vision
    for arm in ("mace_chiral", "quantum_vision"):
        packer = ChemFeaturePacker(arm=arm, feature_dims=fdims, d_level=64, chiral_out_dim=32, dropout=0.0)
        packer.eval()
        with torch.no_grad():
            p_orig = packer([mol_a], mirror_flip=False)
            p_mir = packer([mol_a], mirror_flip=True)
        assert (p_orig.global_summary - p_mir.global_summary).abs().max().item() > 1e-3

    # (c) Exact pair-swap antisymmetry on ext_pair
    qv_packer = ChemFeaturePacker(
        arm="quantum_vision",
        feature_dims=fdims,
        d_level=64,
        chiral_out_dim=32,
        dropout=0.0,
        use_boltzmann_pool=True,
    )
    qv_packer.eval()
    with torch.no_grad():
        p_ab = qv_packer([mol_a], [mol_b], swap_pairs=False)
        p_ba = qv_packer([mol_a], [mol_b], swap_pairs=True)
    assert p_ab.ext_pair is not None and p_ba.ext_pair is not None
    assert p_ab.ext_pair.abs().max().item() > 1e-3
    assert (p_ab.ext_pair + p_ba.ext_pair).abs().max().item() < 1e-5

    # (d) Boltzmann multi-conformer S_C permutation invariance & nonzero sensitivity for C > 1
    mol_e_perm = copy.deepcopy(mol_a)
    mol_e_perm["encoder_conformer_energies_kcal"] = [2.2, 0.0, 1.4, 0.6]  # permuted order
    mol_single_c = copy.deepcopy(mol_a)
    mol_single_c.pop("encoder_conformer_energies_kcal")
    with torch.no_grad():
        p_e1 = qv_packer([mol_a])
        p_e_perm = qv_packer([mol_e_perm])
        p_c1 = qv_packer([mol_single_c])
    assert (p_e1.global_summary - p_e_perm.global_summary).abs().max().item() < 1e-6
    assert (p_e1.global_summary - p_c1.global_summary).abs().max().item() > 1e-4

    # Default packer (use_boltzmann_pool=False) has zero dead Boltzmann params and ignores legacy key
    qv_default = ChemFeaturePacker(arm="quantum_vision", feature_dims=fdims, d_level=64, chiral_out_dim=32, dropout=0.0)
    assert qv_default.boltzmann_proj is None and qv_default.eta_boltz is None
    mol_legacy = copy.deepcopy(mol_single_c)
    mol_legacy["conformer_energies_kcal"] = [0.0, 1.0, 2.0]
    qv_default.eval()
    with torch.no_grad():
        assert (qv_default([mol_legacy]).global_summary - qv_default([mol_single_c]).global_summary).abs().max().item() == 0.0

    # (e) Gradient flow to all 6 Pareto & Boltzmann gates: beta_aux_levels, eta_elec, eta_odd, eta_odd_pair, eta_ax, eta_boltz
    qv_packer.train()
    qv_packer.zero_grad()
    pkt = qv_packer([mol_a], [mol_b])
    loss = (
        pkt.level_0.pow(2).mean()
        + pkt.level_1.pow(2).mean()
        + pkt.level_2.pow(2).mean()
        + pkt.global_summary.pow(2).mean()
    )
    loss.backward()
    for gate_name in ("beta_aux_levels", "eta_elec", "eta_odd", "eta_odd_pair", "eta_ax", "eta_boltz"):
        param = getattr(qv_packer, gate_name)
        assert param is not None, f"Missing Pareto gate {gate_name}"
        assert param.grad is not None, f"No gradient on {gate_name}"
        assert torch.isfinite(param.grad).all() and param.grad.abs().max().item() > 0.0


# ---------------------------------------------------------------------------
# Test 3: MultiTaskUncertaintyLoss across all benchmarks incl. seechem_3d & chem_instruct
# ---------------------------------------------------------------------------

def test_multitask_uncertainty_loss_and_v2_benchmarks() -> None:
    uw = MultiTaskUncertaintyLoss()
    losses = {
        "conformer_delta_e": torch.tensor(0.65, requires_grad=True),
        "chiral_mirror": torch.tensor(0.50, requires_grad=True),
        "chiral_axial": torch.tensor(0.45, requires_grad=True),
        "qm9_electronic": torch.tensor(0.30, requires_grad=True),
        "regiosqm": torch.tensor(1.10, requires_grad=True),
        "moleculeace": torch.tensor(0.40, requires_grad=True),
        "seechem_3d": torch.tensor(0.55, requires_grad=True),
        "lm": torch.tensor(1.80, requires_grad=True),
    }
    total, weights = uw(losses)
    assert torch.isfinite(total)
    total.backward()
    for k, l_t in losses.items():
        assert k in weights and weights[k] > 0.0
        assert l_t.grad is not None and torch.isfinite(l_t.grad)
        assert uw.log_vars[k].grad is not None and uw.log_vars[k].grad.abs().item() > 0.0

    # End-to-end fast_probe check on seechem_3d and chem_instruct
    cfg = ModelConfig(
        mode="fast_probe",
        arm="quantum_vision",
        d_level=64,
        probe_dim=64,
        probe_layers=1,
        probe_heads=4,
        chiral_out_dim=32,
        feature_dims=_tiny_fdims(),
        use_uncertainty_weighting=True,
    )
    probe_model = QuantumVisionLLM(cfg)
    for bm in ("seechem_3d", "chem_instruct"):
        batch = _make_llm_batch(batch_size=2, benchmark=bm)
        out = probe_model(batch)
        assert out["loss"] is not None and torch.isfinite(out["loss"])
        if bm == "seechem_3d":
            assert "logits" in out["preds_by_benchmark"]["seechem_3d"]
            out["loss"].backward()
            probe_model.zero_grad()


# ---------------------------------------------------------------------------
# Test 4: All 3 Frontier Backbones (Qwen3.5, Qwen4Moe, MuseGlimmer)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("family", ["qwen3_5", "qwen4_moe", "muse_glimmer"])
def test_frontier_backbone_end_to_end(family: str) -> None:
    tiny_backbone, expected_full_type, is_moe = _build_tiny_frontier_backbone(family)
    tok = TinyTokenizer(vocab_size=256)
    cfg = ModelConfig(
        mode="llm_full",
        arm="quantum_vision",
        bridge="chem_deepstack",
        llm_name=f"synthetic/{family}",
        d_level=64,
        num_bridge_tokens=4,
        deepstack_attn_dim=64,
        deepstack_heads=4,
        chiral_out_dim=32,
        dropout=0.0,
        lora_r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        auto_hybrid_lora=True,
        drop_vision_tower=True,
        gradient_checkpointing=False,
        dtype="fp32",
        use_pareto_fusion=True,
        use_uncertainty_weighting=True,
        feature_dims=_tiny_fdims(),
    )

    model = QuantumVisionLLM(cfg, llm_override=tiny_backbone, tokenizer_override=tok)

    # 1. Vision tower dropped cleanly
    base_inner = model.llm.base_model.model.model
    assert not hasattr(base_inner, "visual")
    assert not hasattr(base_inner, "vision_tower")
    assert not hasattr(base_inner, "vision_adapter")

    # 2. Hybrid LoRA auto-detection: attention + DeltaNet where present, dense MLP ONLY if non-MoE, NEVER MoE gate!
    assert "q_proj" in model.lora_target_modules and "o_proj" in model.lora_target_modules
    assert "gate" not in model.lora_target_modules
    assert "shared_expert_gate" not in model.lora_target_modules
    if family in ("qwen3_5", "qwen4_moe"):
        assert "in_proj_qkv" in model.lora_target_modules
        assert "out_proj" in model.lora_target_modules
    if is_moe:
        assert "gate_proj" not in model.lora_target_modules
        # Verify no LoRA module wraps router gate
        for n, _ in model.llm.named_modules():
            assert "mlp.gate.lora_" not in n
    else:
        assert "gate_proj" in model.lora_target_modules and "down_proj" in model.lora_target_modules

    # 3. Chem-DeepStack Full-Attention auto-snapping (NEVER linear_attention or sliding_attention!)
    assert model.bridge is not None
    assert len(model.bridge.injection_layers) == 3
    assert len(model.bridge.injection_layer_types) == 3
    for lt in model.bridge.injection_layer_types:
        assert lt == expected_full_type, f"{family}: expected {expected_full_type}, got {lt}"
        assert lt not in ("linear_attention", "sliding_attention")

    # 4. Forward + Backward pass: finite loss & nonzero grads on packer, bridge, DeepStack gates, LoRA, heads
    batch = _make_llm_batch(batch_size=2, benchmark="seechem_3d")
    model.train()
    model.zero_grad()
    out = model(batch)
    assert out["loss"] is not None and torch.isfinite(out["loss"])
    out["loss"].backward()
    model.clear_bridge_context()

    has_grad = {"packer": False, "bridge": False, "gate": False, "lora": False, "heads": False}
    for name, p in model.named_parameters():
        if not p.requires_grad or p.grad is None:
            continue
        assert torch.isfinite(p.grad).all(), f"Non-finite grad in {family}:{name}"
        if p.grad.abs().max().item() > 0.0:
            if name.startswith("packer."):
                has_grad["packer"] = True
            if name.startswith("bridge."):
                has_grad["bridge"] = True
            if "gamma_attn" in name:
                has_grad["gate"] = True
            if "lora_" in name:
                has_grad["lora"] = True
            if name.startswith("heads."):
                has_grad["heads"] = True
    assert all(has_grad.values()), f"{family} missing grads: {has_grad}"

    # 5. MolPO counterfactual 2-pass forward + backward
    model.zero_grad()
    with torch.no_grad():
        out_cf0 = model(batch, mirror_flip=True)
        s_cf_det = out_cf0["score_per_sample"].detach().float()
        model.clear_bridge_context()
    out_clean = model(batch, perturb_mode="none")
    cf_loss, g_vec = compute_counterfactual_margin_weights(out_clean["score_per_sample"], s_cf_det)
    assert torch.isfinite(cf_loss)
    (out_clean["loss"] - (g_vec * out_clean["score_per_sample"]).sum()).backward()
    model.clear_bridge_context()
    if bool((g_vec > 1e-6).any().item()):
        out_cf2 = model(batch, mirror_flip=True)
        (g_vec * out_cf2["score_per_sample"]).sum().backward()
        model.clear_bridge_context()

    # 6. Autoregressive generate_text end-to-end
    model.eval()
    gen_texts = model.generate_text(batch, max_new_tokens=4, do_sample=False)
    assert isinstance(gen_texts, list) and len(gen_texts) == 2

    # 7. Trainable checkpoint save & exact reload parity
    with torch.no_grad():
        logits_before = model(batch)["preds_by_benchmark"]["seechem_3d"]["logits"].clone()
        model.clear_bridge_context()
    saved_state = model.trainable_state_dict()
    assert len(saved_state) > 0
    # Perturb weights, then reload saved_state and assert exact recovery
    with torch.no_grad():
        for p in model.heads.parameters():
            p.add_(1.5)
    missing, unexpected = model.load_trainable_state_dict(saved_state, strict=False)
    assert not missing and not unexpected
    with torch.no_grad():
        logits_after = model(batch)["preds_by_benchmark"]["seechem_3d"]["logits"].clone()
        model.clear_bridge_context()
    assert (logits_before - logits_after).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# Test 5: Stage-3 Physics-Verified GRPO Smoke Test
# ---------------------------------------------------------------------------

def test_stage3_grpo_verifiable_reward_and_step() -> None:
    # Verifiable reward components: accuracy + format + mirror anti-symmetry consistency
    r_perfect = compute_verifiable_reward(
        generated_text="<think>3D frame...</think><answer>R</answer>",
        target_text="R",
        benchmark="chiral_mirror",
        mirror_generated_text="<answer>S</answer>",
    )
    assert math.isclose(r_perfect["accuracy"], 1.0)
    assert math.isclose(r_perfect["format"], 0.2)
    assert math.isclose(r_perfect["consistency"], 0.5)
    assert math.isclose(r_perfect["total"], 1.7)

    r_blind = compute_verifiable_reward(
        generated_text="<answer>R</answer>",
        target_text="R",
        benchmark="chiral_mirror",
        mirror_generated_text="<answer>R</answer>",
    )
    assert math.isclose(r_blind["consistency"], -0.25)

    # 1 live GRPO optimization step on tiny Qwen3.5 backbone
    tiny_q35, _, _ = _build_tiny_frontier_backbone("qwen3_5")
    tok = TinyTokenizer(vocab_size=256)
    cfg = ModelConfig(
        mode="llm_full",
        arm="quantum_vision",
        bridge="chem_deepstack",
        llm_name="synthetic/qwen3_5",
        d_level=64,
        num_bridge_tokens=4,
        deepstack_attn_dim=64,
        deepstack_heads=4,
        chiral_out_dim=32,
        dropout=0.0,
        lora_r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        gradient_checkpointing=False,
        dtype="fp32",
        feature_dims=_tiny_fdims(),
    )
    model = QuantumVisionLLM(cfg, llm_override=tiny_q35, tokenizer_override=tok)
    ref_state = {k: v.detach().cpu().clone() for k, v in model.trainable_state_dict().items()}
    # Slightly perturb model so KL term is nonzero even if sampled group rewards tie
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.requires_grad and "lora_B" in name:
                p.add_(0.05)

    before_snap = {
        n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad and "lora_" in n
    }
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    batch = _make_llm_batch(batch_size=2, benchmark="chiral_mirror")

    stats = grpo_step(
        model=model,
        ref_trainable_state=ref_state,
        batch=batch,
        optimizer=opt,
        group_size=4,
        max_new_tokens=4,
        temperature=1.0,
        kl_beta=0.1,
    )
    assert math.isfinite(stats["grpo_loss"])
    assert math.isfinite(stats["mean_reward"])
    assert math.isfinite(stats["mean_kl"])
    # Verify trainable LoRA parameters updated
    max_delta = max(
        (p.detach() - before_snap[n]).abs().max().item()
        for n, p in model.named_parameters()
        if n in before_snap
    )
    assert max_delta > 0.0, "Expected GRPO step to update trainable LoRA weights"


# ---------------------------------------------------------------------------
# Test 6: datasets.py --self-test + offline seechem_3d build verification
# ---------------------------------------------------------------------------

def test_datasets_self_test_and_seechem_3d(tmp_path: Path) -> None:
    report = run_self_test(seed=42)
    assert report["status"] == "ALL_PASSED"

    summary = build_seechem_3d(
        out_dir=tmp_path / "processed",
        cache_dir=tmp_path / "cache",
        seed=42,
        max_pairs=30,
        use_qm9=False,
    )
    assert summary["overlap_checks"]["passed"] is True
    assert summary["num_molecules"] >= 20
    assert summary["total_tasks"] == summary["num_molecules"]

    mols, tasks_by_split = load_benchmark(tmp_path / "processed", "seechem_3d")
    assert len(mols) == summary["num_molecules"]
    for sp, tasks in tasks_by_split.items():
        for t in tasks:
            # Strictly non-isomeric SMILES in prompt_with_smiles (zero @ / \ leakage)
            assert "@" not in t["prompt_with_smiles"]
            non_iso = t["metadata"]["non_isomeric_smiles"]
            assert "@" not in non_iso and "/" not in non_iso and "\\" not in non_iso
            assert t["metadata"]["mirror_partner_id"] in mols


# ---------------------------------------------------------------------------
# Audit Regression Tests (Fixes 1–16)
# ---------------------------------------------------------------------------

def test_zero_gate_exact_mace_l0_equals_quantum_vision() -> None:
    """Fix 1: Zeroing all Pareto gates makes quantum_vision BIT-EXACT equal to mace_l0 across all 5 tensors."""
    torch.manual_seed(17)
    fdims = _tiny_fdims()
    mace_p = ChemFeaturePacker(arm="mace_l0", feature_dims=fdims, d_level=64, chiral_out_dim=32, dropout=0.0)
    qv_p = ChemFeaturePacker(arm="quantum_vision", feature_dims=fdims, d_level=64, chiral_out_dim=32, dropout=0.0)

    # Copy all shared primary weights from mace_l0 -> quantum_vision and zero all Pareto gates
    mace_sd = mace_p.state_dict()
    qv_sd = qv_p.state_dict()
    for k, v in mace_sd.items():
        assert k in qv_sd and qv_sd[k].shape == v.shape, f"Primary trunk mismatch on {k}"
        qv_sd[k] = v.clone()
    qv_p.load_state_dict(qv_sd)
    with torch.no_grad():
        qv_p.beta_aux_levels.zero_()
        qv_p.eta_elec.zero_()
        qv_p.eta_odd.zero_()
        qv_p.eta_odd_pair.zero_()
        qv_p.eta_ax.zero_()

    mace_p.eval()
    qv_p.eval()
    mol_a = _make_chiral_mol(seed=31)
    mol_b = _make_chiral_mol(seed=32)
    # Give huge dipole & charges to ensure global_vec[:, 0:4] cannot leak into primary l2
    mol_a["dipole"] = torch.tensor([12.0, -8.5, 5.0])
    mol_b["dipole"] = torch.tensor([-9.0, 4.0, 11.0])

    with torch.no_grad():
        # Single-molecule check
        pm_s = mace_p([mol_a])
        pq_s = qv_p([mol_a])
        for name in ("level_0", "level_1", "level_2", "global_summary", "mol_a_atom_states"):
            diff = (getattr(pm_s, name) - getattr(pq_s, name)).abs().max().item()
            assert diff < 1e-6, f"Zero-gate single mismatch on {name}: {diff}"

        # Pair check
        pm_p = mace_p([mol_a], [mol_b])
        pq_p = qv_p([mol_a], [mol_b])
        for name in ("level_0", "level_1", "level_2", "global_summary", "mol_a_atom_states", "ext_pair"):
            diff = (getattr(pm_p, name) - getattr(pq_p, name)).abs().max().item()
            assert diff < 1e-6, f"Zero-gate pair mismatch on {name}: {diff}"
        for idx in range(3):
            diff = (pm_p.diff_levels[idx] - pq_p.diff_levels[idx]).abs().max().item()
            assert diff < 1e-6, f"Zero-gate diff_levels[{idx}] mismatch: {diff}"


def test_mace_chiral_zero_planar_bias_and_bounded_jitter() -> None:
    """Fix 3: Pure-0o aux_proj_l0 on mace_chiral emits exact 0.0 on planar molecules with bounded jitter gain."""
    torch.manual_seed(23)
    fdims = _tiny_fdims()
    packer = ChemFeaturePacker(arm="mace_chiral", feature_dims=fdims, d_level=64, chiral_out_dim=32, dropout=0.0)
    packer.eval()

    # Exact planar molecule (all z=0 for coords and mace_l1)
    mol_planar = _make_chiral_mol(seed=44)
    mol_planar["pos"] = mol_planar["pos"].clone()
    mol_planar["pos"][:, 2] = 0.0
    mol_planar["mace_l1"] = mol_planar["mace_l1"].clone()
    mol_planar["mace_l1"][..., 2] = 0.0

    # Tiny 1e-4 z-jitter
    mol_jitter = copy.deepcopy(mol_planar)
    mol_jitter["pos"][:, 2] = torch.linspace(-1e-4, 1e-4, mol_jitter["pos"].shape[0])
    mol_jitter["mace_l1"][..., 2] = 1e-4

    with torch.no_grad():
        # Compare level_0 with beta_aux_levels[0]=1.0 vs 0.0 on exact planar input -> diff must be exact 0.0!
        packer.beta_aux_levels.fill_(1.0)
        p_plan_on = packer([mol_planar])
        p_jit_on = packer([mol_jitter])
        packer.beta_aux_levels.zero_()
        p_plan_off = packer([mol_planar])

    planar_aux_leak = (p_plan_on.level_0[:, :-1, :] - p_plan_off.level_0[:, :-1, :]).abs().max().item()
    assert planar_aux_leak < 1e-6, f"Planar aux_proj_l0 bias leak detected: {planar_aux_leak}"
    jitter_delta = (p_jit_on.level_0[:, :-1, :] - p_plan_on.level_0[:, :-1, :]).abs().max().item()
    assert jitter_delta < 0.05, f"Excessive planar jitter amplification: {jitter_delta}"


def test_pair_swap_antisymmetry_and_0e_purity() -> None:
    """Fix 2: Exact pair-swap antisymmetry on diff_levels/global_summary/ext_pair, 0e purity of ext_pair, slot embeds."""
    torch.manual_seed(29)
    fdims = _tiny_fdims()
    packer = ChemFeaturePacker(arm="quantum_vision", feature_dims=fdims, d_level=64, chiral_out_dim=32, dropout=0.0)
    packer.eval()
    mol_a = _make_chiral_mol(seed=61)
    mol_b = _make_chiral_mol(seed=62)

    with torch.no_grad():
        p_ab = packer([mol_a], [mol_b], swap_pairs=False)
        p_ba = packer([mol_a], [mol_b], swap_pairs=True)
        p_ab_mir = packer([mol_a], [mol_b], mirror_flip=True)

    # Exact pair-swap antisymmetry f(B, A) == -f(A, B)
    assert (p_ab.ext_pair + p_ba.ext_pair).abs().max().item() < 1e-5
    assert (p_ab.global_summary + p_ba.global_summary).abs().max().item() < 1e-5
    for idx in range(3):
        assert (p_ab.diff_levels[idx] + p_ba.diff_levels[idx]).abs().max().item() < 1e-5

    # Strict 0e purity of ext_pair at init (eta_odd_pair == 0.0)
    assert (p_ab.ext_pair - p_ab_mir.ext_pair).abs().max().item() < 1e-5

    # Appended ext_tok_a and ext_tok_b carry distinct slot embeddings even when mol_a == mol_b
    with torch.no_grad():
        p_same = packer([mol_a], [mol_a])
    na = mol_a["pos"].shape[0]
    ext_a_lvl0 = p_same.level_0[0, na]
    ext_b_lvl0 = p_same.level_0[0, 2 * na + 1]
    assert (ext_a_lvl0 - ext_b_lvl0).abs().max().item() > 1e-4


def test_atom_pointer_head_zero_query_and_deepstack_zero_perturb() -> None:
    """Fix 5 & Fix 6: Exact 0.0 AtomPointerHead logits on zero query; exact 0.0 DeepStack residual on zero chem."""
    torch.manual_seed(37)
    ptr = AtomPointerHead(d_query=64, d_atom=64, d_proj=64, num_heads=4)
    ptr.eval()
    atoms = torch.randn(2, 5, 64)
    mask = torch.tensor([[True, True, True, True, False], [True, True, True, True, True]])

    with torch.no_grad():
        logits_zero = ptr(torch.zeros(2, 64), atoms, mask)
        logits_real = ptr(torch.randn(2, 64), atoms, mask)

    assert logits_zero[mask].abs().max().item() == 0.0, "AtomPointerHead bypassed zero query!"
    assert (logits_zero[~mask] <= -1e3).all()
    assert logits_real[mask].abs().max().item() > 1e-3

    # DeepStackGatedInjector under perturb_mode="zero" even with nonzero trained gates!
    inj = DeepStackGatedInjector(d_llm=64, d_chem=32, d_attn=64, num_heads=4, use_ffn=True, dropout=0.0)
    with torch.no_grad():
        inj.gamma_attn.fill_(0.8)
        inj.gamma_ffn.fill_(0.8)
    inj.eval()
    chem_zero = torch.zeros(2, 4, 32)
    chem_mask = torch.ones(2, 4, dtype=torch.bool)
    with torch.no_grad():
        h_3d = torch.randn(2, 6, 64)
        out_3d = inj(h_3d, chem_zero, chem_mask)
        assert (out_3d - h_3d).abs().max().item() == 0.0

        h_hc = torch.randn(2, 6, 4, 64)
        out_hc = inj(h_hc, chem_zero, chem_mask)
        assert (out_hc - h_hc).abs().max().item() == 0.0


def test_batched_b2_vs_b1_generate_and_logprobs_and_backbone_fixes() -> None:
    """Fix 7, 8, 9, 10: Variable-length B=2 == B=1 on generate_text & compute_completion_logprobs across all 3 backbones,
    MuseGlimmer prefix_scale ~ 1.0, and Qwen4Moe PLE eos_token_id isolation."""
    for family in ("qwen3_5", "qwen4_moe", "muse_glimmer"):
        tiny_backbone, _, _ = _build_tiny_frontier_backbone(family)
        tok = TinyTokenizer(vocab_size=256)
        cfg = ModelConfig(
            mode="llm_full",
            arm="quantum_vision",
            bridge="chem_deepstack",
            llm_name=f"synthetic/{family}",
            d_level=64,
            num_bridge_tokens=4,
            deepstack_attn_dim=64,
            deepstack_heads=4,
            chiral_out_dim=32,
            dropout=0.0,
            lora_r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            gradient_checkpointing=False,
            dtype="fp32",
            feature_dims=_tiny_fdims(),
        )
        model = QuantumVisionLLM(cfg, llm_override=tiny_backbone, tokenizer_override=tok)
        model.eval()

        # Fix 8: MuseGlimmer post-embedding RMS calibration
        ps = float(model.bridge.prefix_scale.item())
        if family == "muse_glimmer":
            assert 0.5 <= ps <= 1.5, f"MuseGlimmer prefix_scale expected ~1.0, got {ps}"
        else:
            assert 0.01 <= ps <= 0.25, f"{family} prefix_scale unexpected: {ps}"

        # Fix 9: PLE pad token ID equals eos_token_id (2), never 0
        assert model._get_ple_pad_token_id() == 2

        # Fix 7: Variable-length right-padded B=2 batch vs B=1 single-item batches
        mol0 = _make_chiral_mol(seed=81)
        mol1 = _make_chiral_mol(seed=82)
        p0 = torch.tensor([11, 22, 33, 44], dtype=torch.long)  # length 4
        p1 = torch.tensor([15, 25, 35, 45, 55, 65, 75], dtype=torch.long)  # length 7

        p_ids_b2 = torch.zeros((2, 7), dtype=torch.long)
        p_ids_b2[0, :4] = p0
        p_ids_b2[1, :7] = p1
        p_mask_b2 = torch.tensor([[1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1]], dtype=torch.long)

        batch_b2 = {
            "benchmarks": ["chiral_mirror", "chiral_mirror"],
            "mol_a": [mol0, mol1],
            "mol_b": [None, None],
            "prompt_input_ids": p_ids_b2,
            "prompt_attention_mask": p_mask_b2,
        }
        batch_b1_0 = {
            "benchmarks": ["chiral_mirror"],
            "mol_a": [mol0],
            "mol_b": [None],
            "prompt_input_ids": p0.unsqueeze(0),
            "prompt_attention_mask": torch.ones((1, 4), dtype=torch.long),
        }
        batch_b1_1 = {
            "benchmarks": ["chiral_mirror"],
            "mol_a": [mol1],
            "mol_b": [None],
            "prompt_input_ids": p1.unsqueeze(0),
            "prompt_attention_mask": torch.ones((1, 7), dtype=torch.long),
        }

        _, ids_b2 = model.generate_text(batch_b2, max_new_tokens=4, do_sample=False, return_ids=True)
        _, ids_0 = model.generate_text(batch_b1_0, max_new_tokens=4, do_sample=False, return_ids=True)
        _, ids_1 = model.generate_text(batch_b1_1, max_new_tokens=4, do_sample=False, return_ids=True)
        assert torch.equal(ids_b2[0], ids_0[0]), f"{family}: B=2 row 0 generate mismatch {ids_b2[0]} vs {ids_0[0]}"
        assert torch.equal(ids_b2[1], ids_1[0]), f"{family}: B=2 row 1 generate mismatch {ids_b2[1]} vs {ids_1[0]}"

        # compute_completion_logprobs exact B=2 vs B=1 parity (variable prompt & completion lengths!)
        c0 = torch.tensor([19, 29, 0], dtype=torch.long)
        cm0 = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float32)
        c1 = torch.tensor([31, 41, 51], dtype=torch.long)
        cm1 = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)
        with torch.no_grad():
            lp_b2 = model.compute_completion_logprobs(
                [mol0, mol1], [None, None], p_ids_b2, p_mask_b2, torch.stack([c0, c1]), torch.stack([cm0, cm1])
            )
            model.clear_bridge_context()
            lp_0 = model.compute_completion_logprobs(
                [mol0], [None], p0.unsqueeze(0), torch.ones((1, 4), dtype=torch.long), c0.unsqueeze(0), cm0.unsqueeze(0)
            )
            model.clear_bridge_context()
            lp_1 = model.compute_completion_logprobs(
                [mol1], [None], p1.unsqueeze(0), torch.ones((1, 7), dtype=torch.long), c1.unsqueeze(0), cm1.unsqueeze(0)
            )
            model.clear_bridge_context()
        assert (lp_b2[0] - lp_0[0]).abs().max().item() < 1e-4, f"{family}: logprobs B=2 vs B=1 row 0 mismatch"
        assert (lp_b2[1] - lp_1[0]).abs().max().item() < 1e-4, f"{family}: logprobs B=2 vs B=1 row 1 mismatch"


def test_parse_generated_answer_adversarial_and_alkene_ez_guard() -> None:
    """Fix 12 & Fix 13: Adversarial regex parsing and alkene_ez exclusion from mirror_flip."""
    # Conformer Delta-E adversarial strings
    assert parse_generated_answer("This is a lower energy molecule: Conformer B", "conformer_delta_e")[0] == "B"
    assert parse_generated_answer("Conformer A has steric clash, so Conformer B wins.", "conformer_delta_e")[0] == "B"
    assert parse_generated_answer("It is a stable conformer.", "conformer_delta_e")[0] is None
    assert parse_generated_answer("Answer: A", "conformer_delta_e")[0] == "A"

    # Chiral axial adversarial strings (hyphen in right-handed/left-handed must NOT trigger minus!)
    assert parse_generated_answer("It is a right-handed helix, so P.", "chiral_axial")[0] == "P"
    assert parse_generated_answer("It is left-handed (-).", "chiral_axial")[0] == "M"
    assert parse_generated_answer("Not minus, it is positive (+).", "chiral_axial")[0] == "P"
    assert parse_generated_answer("Not plus, it is negative.", "chiral_axial")[0] == "M"

    # Chiral mirror / SeeChem-3D adversarial strings (possessive 's must NOT trigger S!)
    assert parse_generated_answer("The molecule's stereocenter is (R).", "chiral_mirror")[0] == "R"
    assert parse_generated_answer("R's mirror image is S.", "chiral_mirror")[0] == "S"
    assert parse_generated_answer("It's not pro-S, it is pro-R.", "seechem_3d")[0] == "pro-R"
    assert parse_generated_answer("The alkene's geometry is (E).", "seechem_3d")[0] == "E"

    # Fix 12: alkene_ez MUST NEVER get mirror_flip=True!
    ez_batch = {"benchmarks": ["seechem_3d", "seechem_3d"], "mol_b": [None, None], "subsets": ["alkene_ez", "alkene_ez"]}
    for cf_mode in ("auto", "mirror_or_swap"):
        kw = _choose_counterfactual_kwargs(ez_batch, cf_mode)
        assert kw["mirror_flip"] is False and kw["perturb_mode"] == "shuffle"

    rs_batch = {"benchmarks": ["seechem_3d", "seechem_3d"], "mol_b": [None, None], "subsets": ["cip_rs", "cip_rs"]}
    kw_rs = _choose_counterfactual_kwargs(rs_batch, "auto")
    assert kw_rs["mirror_flip"] is True


def test_uncertainty_loss_nonneg_smooth_and_datasets_leakage_spice2(tmp_path: Path) -> None:
    """Fix 11 & Fix 15: Non-negative smooth uncertainty loss, chem_instruct backward, zero leakage, spice2 loading."""
    uw = MultiTaskUncertaintyLoss()
    with torch.no_grad():
        uw.log_vars["chiral_mirror"].fill_(-12.0)
        uw.log_vars["conformer_delta_e"].fill_(12.0)
    tot, _ = uw({"chiral_mirror": torch.tensor(0.01), "conformer_delta_e": torch.tensor(0.5)})
    assert tot.item() >= 0.0, f"MultiTaskUncertaintyLoss went negative: {tot.item()}"
    tot.backward()
    assert uw.log_vars["chiral_mirror"].grad.abs().item() > 0.0, "Dead clamp gradient at -12!"
    assert uw.log_vars["conformer_delta_e"].grad.abs().item() > 0.0, "Dead clamp gradient at +12!"

    # chem_instruct backward on fast_probe must NOT crash!
    cfg = ModelConfig(
        mode="fast_probe", arm="quantum_vision", d_level=64, probe_dim=64,
        probe_layers=1, probe_heads=4, chiral_out_dim=32, feature_dims=_tiny_fdims(),
    )
    pm = QuantumVisionLLM(cfg)
    ci_out = pm(_make_llm_batch(batch_size=2, benchmark="chem_instruct"))
    assert ci_out["loss"] is not None and torch.isfinite(ci_out["loss"])
    ci_out["loss"].backward()

    # SeeChem-3D zero non_isomeric_smiles duplicates & zero scaffold split leakage
    build_seechem_3d(out_dir=tmp_path / "processed", cache_dir=tmp_path / "cache", seed=42, max_pairs=50, use_qm9=False)
    _, sc_splits = load_benchmark(tmp_path / "processed", "seechem_3d")
    seen_non_iso: Dict[str, str] = {}
    scafs_by_split: Dict[str, set] = {"train": set(), "val": set(), "test": set()}
    for sp, tasks in sc_splits.items():
        for t in tasks:
            scafs_by_split[sp].add(t["metadata"]["scaffold"])
            ni = t["metadata"]["non_isomeric_smiles"]
            if ni in seen_non_iso:
                assert seen_non_iso[ni] == t["metadata"]["subset"], f"Duplicate non_iso across subsets: {ni}"
            else:
                seen_non_iso[ni] = t["metadata"]["subset"]
    assert not (scafs_by_split["train"] & scafs_by_split["val"])
    assert not (scafs_by_split["train"] & scafs_by_split["test"])
    assert not (scafs_by_split["val"] & scafs_by_split["test"])

    # chem_instruct enantiomers (C[C@H](O)F and C[C@@H](O)F) MUST land in the same split
    build_chem_instruct(out_dir=tmp_path / "processed", cache_dir=tmp_path / "cache", seed=42, max_samples=10, try_hf_download=False)
    _, ci_splits = load_benchmark(tmp_path / "processed", "chem_instruct")
    enantiomer_splits = []
    for sp, tasks in ci_splits.items():
        for t in tasks:
            if t["task_id"] in ("task__chem_instruct__cot_phys_0000", "task__chem_instruct__cot_phys_0001"):
                enantiomer_splits.append((sp, t["group_id"]))
    assert len(enantiomer_splits) == 2
    assert enantiomer_splits[0] == enantiomer_splits[1], f"Enantiomers split apart: {enantiomer_splits}"

    # spice2_conformers build & load via all_v2 / raw directory name
    assert "spice2_conformers" in parse_benchmark_list(["all_v2"])
    build_spice2_conformers(out_dir=tmp_path / "processed", cache_dir=tmp_path / "cache", seed=42, num_conformers=4)
    recs = load_task_records(tmp_path / "processed", ["spice2_conformers"], split="train")
    assert len(recs) > 0 and all(r["benchmark"] == "conformer_delta_e" for r in recs)
    fcache = FeatureCacheStore()
    fcache.load_molecules_jsonl(tmp_path / "processed", ["spice2_conformers"])
    sample_mol = fcache.get(recs[0]["mol_ids"][0])
    assert "encoder_conformer_energies_kcal" in sample_mol


def test_v21_qm9_moleculeace_atom_heads_and_grpo_sft_anchor() -> None:
    """Verify v2.1 LLM-gated atom readout heads for QM9/MoleculeACE (zero bypass when h=0!)
    and continuous SFT anchor inside Stage-3 grpo_step."""
    from quvis_mol.model import TaskReadoutHeads

    torch.manual_seed(21)
    heads = TaskReadoutHeads(d_hidden=64, d_atom=32, num_moleculeace_targets=16)
    h_real = torch.randn(2, 64)
    h_zero = torch.zeros(2, 64)
    atom_states = torch.randn(2, 6, 32)
    atom_mask = torch.tensor([[True, True, True, True, False, False], [True, True, True, True, True, True]])
    tids = torch.tensor([1, 3], dtype=torch.long)

    # 1. Zero-bypass check (eval mode so Dropout on t_emb is deterministic): when h == 0, atom_states MUST contribute exact 0.0!
    heads.eval()
    qm9_z_with = heads.predict_benchmark("qm9_electronic", h_zero, atom_states=atom_states, atom_mask=atom_mask)["preds"]
    qm9_z_no = heads.predict_benchmark("qm9_electronic", h_zero)["preds"]
    assert torch.allclose(qm9_z_with, qm9_z_no, atol=1e-6), f"QM9 atom bypass leaked: {(qm9_z_with - qm9_z_no).abs().max()}"

    ace_z_with = heads.predict_benchmark("moleculeace", h_zero, atom_states=atom_states, atom_mask=atom_mask, target_ids=tids)["pred"]
    ace_z_no = heads.predict_benchmark("moleculeace", h_zero, target_ids=tids)["pred"]
    assert torch.allclose(ace_z_with, ace_z_no, atol=1e-6), f"MoleculeACE atom bypass leaked: {(ace_z_with - ace_z_no).abs().max()}"
    # v2.2 per-target standardized z-bias initialized near 0.0!
    assert abs(float(ace_z_with.mean().item()) - 0.0) < 1.0, f"Unexpected MoleculeACE init center: {ace_z_with}"

    # 2. With nonzero h, atom_states actively refine both QM9 & MoleculeACE with finite grads
    heads.train()
    qm9_out = heads.predict_benchmark("qm9_electronic", h_real, atom_states=atom_states, atom_mask=atom_mask)["preds"]
    ace_out = heads.predict_benchmark("moleculeace", h_real, atom_states=atom_states, atom_mask=atom_mask, target_ids=tids)["pred"]
    loss_h = qm9_out.pow(2).mean() + (ace_out - 7.5).pow(2).mean()
    loss_h.backward()
    assert heads.qm9_atom_gamma.grad is not None and heads.qm9_atom_gamma.grad.abs().item() > 0
    assert heads.moleculeace_atom_gamma.grad is not None and heads.moleculeace_atom_gamma.grad.abs().item() > 0
    assert heads.moleculeace_target_bias.weight.grad is not None and heads.moleculeace_target_bias.weight.grad.abs().sum().item() > 0

    # 3. Stage-3 GRPO continuous SFT anchor test on tiny Qwen3_5
    fdims = _tiny_fdims()
    cfg = ModelConfig(
        mode="llm_full",
        arm="quantum_vision",
        bridge="chem_deepstack",
        d_level=32,
        num_bridge_tokens=4,
        deepstack_attn_dim=32,
        deepstack_heads=4,
        chiral_out_dim=16,
        lora_r=4,
        lora_alpha=8,
        gradient_checkpointing=False,
        dtype="fp32",
        feature_dims=fdims,
    )
    llm, _, _ = _build_tiny_frontier_backbone("qwen3_5")
    tok = TinyTokenizer()
    model = QuantumVisionLLM(cfg, llm_override=llm, tokenizer_override=tok)
    ref_state = model.trainable_state_dict()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)

    grpo_batch = _make_llm_batch(batch_size=2, benchmark="chiral_mirror", is_pair=False)
    anchor_batch = _make_llm_batch(batch_size=2, benchmark="moleculeace", is_pair=False)
    anchor_batch["targets"]["y_reg"] = torch.tensor([7.2, 6.4], dtype=torch.float32)
    anchor_batch["targets"]["target_ids"] = torch.tensor([1, 2], dtype=torch.long)

    ace_before = model.heads.moleculeace_target_bias.weight.detach().clone()
    stats = grpo_step(
        model=model,
        ref_trainable_state=ref_state,
        batch=grpo_batch,
        optimizer=opt,
        group_size=2,
        max_new_tokens=4,
        anchor_batch=anchor_batch,
        sft_anchor_weight=0.30,
    )
    assert math.isfinite(stats["grpo_loss"]) and math.isfinite(stats["anchor_loss"]) and stats["anchor_loss"] > 0.0
    assert not torch.allclose(ace_before, model.heads.moleculeace_target_bias.weight), "SFT anchor did not update MoleculeACE head!"


def test_v22_moleculeace_cliff_architecture_and_zero_perturbation_fix() -> None:
    """Verify all v2.2 MoleculeACE & zero-perturbation architectural guarantees:
    1) Zero-perturbation OOD DC-offset bug fix: ChemDeepStackBridge/QFormer/Layer0MLP emit exact 0.0
       prefix & injection_kv under perturb_mode='zero', leaving DeepStackGatedInjector bit-exact identity!
    2) MoleculeACE v2.2 head: heavy-atom-only (H-invariant), uncapped AIMNet2, 2D ECFP4 + signed
       Target-FiLM (can reverse sign across targets), exact zero delta when is_zeroed=True, finite grads.
    3) MoleculeACEStats standardization round-trip, compute_fp2d_vector shape (2231,), pairwise cliff loss,
       and matched same-target pair batching in BalancedBenchmarkBatchSampler.
    """
    import numpy as np
    from quvis_mol.model import (
        FP2D_DIM,
        ChemDeepStackBridge,
        ChemFeaturePacker,
        Layer0MLPBridge,
        QFormerBridge,
        TaskReadoutHeads,
        compute_task_loss_per_sample,
    )
    from quvis_mol.train import BalancedBenchmarkBatchSampler, MoleculeACEStats, compute_fp2d_vector

    torch.manual_seed(22)
    fdims = _tiny_fdims()
    packer = ChemFeaturePacker(arm="quantum_vision", d_level=32, chiral_out_dim=16, feature_dims=fdims)
    m0 = _make_chiral_mol(seed=101, n_atoms=8)
    m1 = _make_chiral_mol(seed=202, n_atoms=10)
    fp0 = compute_fp2d_vector("Cc1ccc(C(=O)Nc2ccccc2)cc1")
    fp1 = compute_fp2d_vector("Clc1ccc(C(=O)Nc2ccccc2)cc1")
    assert fp0 is not None and fp0.shape == (FP2D_DIM,)
    assert fp1 is not None and fp1.shape == (FP2D_DIM,)
    assert float(np.abs(fp0 - fp1).sum()) > 1.0, "ECFP4+MedChem must sharply separate -CH3 vs -Cl cliff!"
    m0["fp_2d"] = torch.from_numpy(fp0)
    m1["fp_2d"] = torch.from_numpy(fp1)

    # 1. Zero-perturbation OOD bias bug fix across ALL 3 bridges
    pkt_zero = packer([m0, m1], perturb_mode="zero")
    assert pkt_zero.is_zeroed is True
    assert pkt_zero.mol_a_fp2d is not None and pkt_zero.mol_a_fp2d.abs().max().item() == 0.0
    assert pkt_zero.mol_a_aim_direct is not None and pkt_zero.mol_a_aim_direct.abs().max().item() == 0.0

    for br in (
        ChemDeepStackBridge(d_level=32, d_llm=64, num_tokens=4, d_attn=32, num_heads=4),
        QFormerBridge(d_level=32, d_llm=64, num_tokens=4, d_qformer=32, num_heads=4, num_layers=1),
        Layer0MLPBridge(d_level=32, d_llm=64, num_tokens=4),
    ):
        br.eval()
        # Even with non-zero DeepStack gates & large Muse-like prefix_scale=1.0, zeroed packet MUST emit exact 0!
        with torch.no_grad():
            br.prefix_scale.fill_(1.0)
            if isinstance(br, ChemDeepStackBridge):
                for inj in br.injectors:
                    inj.gamma_attn.fill_(0.5)
                    if inj.gamma_ffn is not None:
                        inj.gamma_ffn.fill_(0.5)
        bout = br(pkt_zero)
        assert bout.is_zeroed is True
        assert bout.prefix_embeds.abs().max().item() == 0.0, f"{type(br).__name__} leaked non-zero prefix under zero!"
        assert bout.pooled_state.abs().max().item() == 0.0, f"{type(br).__name__} leaked non-zero pooled under zero!"
        if isinstance(br, ChemDeepStackBridge) and bout.injection_kv is not None:
            h_in = torch.randn(2, 6, 64)
            for lvl, (ckv, cmask) in bout.injection_kv.items():
                assert ckv.abs().max().item() == 0.0, f"DeepStack level {lvl} leaked non-zero resampler(0)!"
                h_out = br.injectors[lvl](h_in, ckv, cmask)
                assert torch.equal(h_out, h_in), f"DeepStack injector {lvl} modified h_in under zero perturbation!"

    # 2. Shuffle perturbation must permute fp_2d & aim_direct cleanly
    pkt_clean = packer([m0, m1], perturb_mode="none")
    pkt_shuf = packer([m0, m1], perturb_mode="shuffle")
    assert pkt_shuf.is_zeroed is False
    assert torch.allclose(pkt_shuf.mol_a_fp2d[0], pkt_clean.mol_a_fp2d[1], atol=1e-6)
    assert torch.allclose(pkt_shuf.mol_a_fp2d[1], pkt_clean.mol_a_fp2d[0], atol=1e-6)

    # 3. MoleculeACE v2.2 head: H-atom invariance, exact zero when is_zeroed=True, pairwise cliff loss & grads
    heads = TaskReadoutHeads(d_hidden=64, d_atom=32, num_moleculeace_targets=16, d_aim_direct=fdims.aimnet_aim + 1)
    heads.eval()
    h_real = torch.randn(2, 64)
    tids = torch.tensor([1, 1], dtype=torch.long)
    # Perturbing ONLY H-atom features (where heavy_mask == False) must NOT change prediction!
    a_st = pkt_clean.mol_a_atom_states.detach().clone()
    a_st_h_pert = a_st.clone()
    h_only = pkt_clean.mol_a_valid_mask & (~pkt_clean.mol_a_heavy_mask)
    if h_only.any():
        a_st_h_pert[h_only] = a_st_h_pert[h_only] + 10.0
    p1 = heads.predict_benchmark(
        "moleculeace", h_real, atom_states=a_st, atom_mask=pkt_clean.mol_a_valid_mask,
        target_ids=tids, heavy_mask=pkt_clean.mol_a_heavy_mask, aim_direct=pkt_clean.mol_a_aim_direct,
        coords=pkt_clean.mol_a_coords, fp_2d=pkt_clean.mol_a_fp2d, is_zeroed=False,
    )["pred"]
    p1_h = heads.predict_benchmark(
        "moleculeace", h_real, atom_states=a_st_h_pert, atom_mask=pkt_clean.mol_a_valid_mask,
        target_ids=tids, heavy_mask=pkt_clean.mol_a_heavy_mask, aim_direct=pkt_clean.mol_a_aim_direct,
        coords=pkt_clean.mol_a_coords, fp_2d=pkt_clean.mol_a_fp2d, is_zeroed=False,
    )["pred"]
    assert torch.allclose(p1, p1_h, atol=1e-5), f"H-atom features leaked into heavy-atom MoleculeACE head: {(p1 - p1_h).abs().max()}"

    # is_zeroed=True matches no-molecule base prediction bit-for-bit
    p_zero = heads.predict_benchmark(
        "moleculeace", h_real, atom_states=a_st, atom_mask=pkt_clean.mol_a_valid_mask,
        target_ids=tids, heavy_mask=pkt_clean.mol_a_heavy_mask, aim_direct=pkt_clean.mol_a_aim_direct,
        coords=pkt_clean.mol_a_coords, fp_2d=pkt_clean.mol_a_fp2d, is_zeroed=True,
    )["pred"]
    p_base = heads.predict_benchmark("moleculeace", h_real, target_ids=tids, is_zeroed=True)["pred"]
    assert torch.allclose(p_zero, p_base, atol=1e-6), "is_zeroed=True did not zero MoleculeACE molecular branches!"

    # Pairwise cliff loss + gradient flow through 3D RBF, AIMNet2, and 2D ECFP branches
    heads.train()
    pred_tr = heads.predict_benchmark(
        "moleculeace", h_real, atom_states=a_st, atom_mask=pkt_clean.mol_a_valid_mask,
        target_ids=tids, heavy_mask=pkt_clean.mol_a_heavy_mask, aim_direct=pkt_clean.mol_a_aim_direct,
        coords=pkt_clean.mol_a_coords, fp_2d=pkt_clean.mol_a_fp2d, is_zeroed=False,
    )
    loss_vec = compute_task_loss_per_sample(
        "moleculeace",
        pred_tr,
        {
            "y_reg": torch.tensor([1.5, -1.2], dtype=torch.float32),
            "target_ids": tids,
            "cliff_mols": torch.tensor([1, 1], dtype=torch.long),
        },
    )
    assert loss_vec.shape == (2,) and torch.isfinite(loss_vec).all() and (loss_vec > 0).all()
    loss_vec.mean().backward()
    assert heads.moleculeace_fp_gamma.grad is not None and heads.moleculeace_fp_gamma.grad.abs().item() > 0
    assert heads.moleculeace_atom_gamma.grad is not None and heads.moleculeace_atom_gamma.grad.abs().item() > 0
    assert heads.moleculeace_t_gate.weight.grad is not None and heads.moleculeace_t_gate.weight.grad.abs().sum().item() > 0

    # 4. MoleculeACEStats standardization round-trip & matched same-target pair sampling
    dummy_recs = [
        {"benchmark": "moleculeace", "target_value": 6.0, "metadata": {"target_name": "CHEMBL204_Ki", "smiles": "Cc1ccccc1", "cliff_mol": 1}},
        {"benchmark": "moleculeace", "target_value": 8.0, "metadata": {"target_name": "CHEMBL204_Ki", "smiles": "Clc1ccccc1", "cliff_mol": 1}},
        {"benchmark": "moleculeace", "target_value": 5.0, "metadata": {"target_name": "CHEMBL234_Ki", "smiles": "CCOc1ccccc1", "cliff_mol": 0}},
        {"benchmark": "moleculeace", "target_value": 9.0, "metadata": {"target_name": "CHEMBL234_Ki", "smiles": "CC(C)Oc1ccccc1", "cliff_mol": 1}},
    ]
    mstats = MoleculeACEStats.fit(dummy_recs)
    assert mstats.active and abs(mstats.means["CHEMBL204_Ki"] - 7.0) < 1e-6 and abs(mstats.stds["CHEMBL204_Ki"] - 1.0) < 1e-6
    z_v = mstats.normalize(8.5, "CHEMBL204_Ki")
    assert abs(mstats.denormalize(z_v, "CHEMBL204_Ki") - 8.5) < 1e-6
    sampler = BalancedBenchmarkBatchSampler(dummy_recs, batch_size=4, seed=42)
    b0 = next(iter(sampler))
    assert len(b0) == 4
    # First pair (b0[0], b0[1]) MUST share the same receptor target!
    assert dummy_recs[b0[0]]["metadata"]["target_name"] == dummy_recs[b0[1]]["metadata"]["target_name"]


if __name__ == "__main__":
    import tempfile

    _tests = [
        ("test_chiral_se3_scalarizer_so3_and_parity", test_chiral_se3_scalarizer_so3_and_parity),
        (
            "test_chem_feature_packer_pareto_mirror_pair_boltzmann_and_grads",
            test_chem_feature_packer_pareto_mirror_pair_boltzmann_and_grads,
        ),
        ("test_multitask_uncertainty_loss_and_v2_benchmarks", test_multitask_uncertainty_loss_and_v2_benchmarks),
        ("test_frontier_backbone_end_to_end[qwen3_5]", lambda: test_frontier_backbone_end_to_end("qwen3_5")),
        ("test_frontier_backbone_end_to_end[qwen4_moe]", lambda: test_frontier_backbone_end_to_end("qwen4_moe")),
        ("test_frontier_backbone_end_to_end[muse_glimmer]", lambda: test_frontier_backbone_end_to_end("muse_glimmer")),
        ("test_stage3_grpo_verifiable_reward_and_step", test_stage3_grpo_verifiable_reward_and_step),
        (
            "test_datasets_self_test_and_seechem_3d",
            lambda: test_datasets_self_test_and_seechem_3d(Path(tempfile.mkdtemp(prefix="quvis_v2_test_"))),
        ),
        ("test_zero_gate_exact_mace_l0_equals_quantum_vision", test_zero_gate_exact_mace_l0_equals_quantum_vision),
        ("test_mace_chiral_zero_planar_bias_and_bounded_jitter", test_mace_chiral_zero_planar_bias_and_bounded_jitter),
        ("test_pair_swap_antisymmetry_and_0e_purity", test_pair_swap_antisymmetry_and_0e_purity),
        (
            "test_atom_pointer_head_zero_query_and_deepstack_zero_perturb",
            test_atom_pointer_head_zero_query_and_deepstack_zero_perturb,
        ),
        (
            "test_batched_b2_vs_b1_generate_and_logprobs_and_backbone_fixes",
            test_batched_b2_vs_b1_generate_and_logprobs_and_backbone_fixes,
        ),
        (
            "test_parse_generated_answer_adversarial_and_alkene_ez_guard",
            test_parse_generated_answer_adversarial_and_alkene_ez_guard,
        ),
        (
            "test_uncertainty_loss_nonneg_smooth_and_datasets_leakage_spice2",
            lambda: test_uncertainty_loss_nonneg_smooth_and_datasets_leakage_spice2(
                Path(tempfile.mkdtemp(prefix="quvis_v2_audit_"))
            ),
        ),
        (
            "test_v21_qm9_moleculeace_atom_heads_and_grpo_sft_anchor",
            test_v21_qm9_moleculeace_atom_heads_and_grpo_sft_anchor,
        ),
        (
            "test_v22_moleculeace_cliff_architecture_and_zero_perturbation_fix",
            test_v22_moleculeace_cliff_architecture_and_zero_perturbation_fix,
        ),
    ]
    for _name, _fn in _tests:
        print(f"RUNNING {_name} ...", flush=True)
        _fn()
        print(f"PASSED  {_name}", flush=True)
    print(f"\nALL {len(_tests)}/{len(_tests)} V2 ARCHITECTURE TESTS PASSED!")
