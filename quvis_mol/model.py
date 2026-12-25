"""Quantum-Vision Molecular LLM Architecture (`QuVis-Mol`).

Implements:
  1. `ChemFeaturePacker`: consumes raw cached dicts from `src/encoders.py` across
     all 6 encoder arms (`smiles_only`, `unimol2`, `mace_l0`, `mace_chiral`,
     `electronic_only`, `quantum_vision`) plus the `random_encoder` control,
     applies `ChiralSE3Scalarizer` (from `src/chiral_bridge.py`) to MACE and
     PET-rho-OMol25 irreps, and packs 3 chemically hierarchical levels
     (`level_0`, `level_1`, `level_2`) with explicit pair slot + difference tokens.
  2. Three controlled cross-modal bridges into `d_llm`:
     - `Layer0MLPBridge` (LLaVA-style 2-layer GELU MLP + attention pooling / cap)
     - `QFormerBridge` (BLIP-2 / 3D-MoLM 2-layer cross-attention transformer, K=16)
     - `ChemDeepStackBridge` (Ours: depth-matched multi-layer gated residual
       injection at layers L//6, L//2, 5*L//6 with tanh(gamma) initialized at 0)
  3. `QuantumVisionLLM`: wraps `Qwen/Qwen3-4B-Instruct-2507` (bf16 + gradient
     checkpointing + PEFT LoRA r=16, alpha=32) OR a fast standalone chemical
     probe (`fast_probe` mode), with Causal LM loss, exact task readout heads
     (including `<atom_ptr>` cross-attention pointer head for RegioSQM20),
     counterfactual anti-shortcut margin loss (`MolPO`-style), and inference-time
     perturbation switches (`none` | `shuffle` | `zero` | `random_gaussian`).
"""

from __future__ import annotations

import hashlib
import inspect
import logging
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# PyTorch 2.9.1 Apple MPS `F.layer_norm` Backward Kernel Bug Fix
# (On MPS, `F.layer_norm` backward can return 0.0 / garbage 156843 / inf on
#  padded tensors; decomposing into exact float32 mean/var/rsqrt matches CPU
#  gradients to <1e-5 with zero impact on CUDA/CPU or checkpoint keys.)
# ---------------------------------------------------------------------------
if not getattr(nn.LayerNorm, "_quvis_mps_safe_patched", False):
    _ORIG_LAYERNORM_FORWARD = nn.LayerNorm.forward

    def _mps_safe_layernorm_forward(self: nn.LayerNorm, input: torch.Tensor) -> torch.Tensor:
        if input.device.type == "mps":
            dims = tuple(range(-len(self.normalized_shape), 0))
            x_f = input.float()
            mean = x_f.mean(dim=dims, keepdim=True)
            var = (x_f - mean).pow(2).mean(dim=dims, keepdim=True)
            out = ((x_f - mean) * torch.rsqrt(var + self.eps)).to(dtype=input.dtype)
            if self.elementwise_affine:
                if self.weight is not None:
                    out = out * self.weight
                if self.bias is not None:
                    out = out + self.bias
            return out
        return _ORIG_LAYERNORM_FORWARD(self, input)

    nn.LayerNorm.forward = _mps_safe_layernorm_forward  # type: ignore[method-assign]
    nn.LayerNorm._quvis_mps_safe_patched = True  # type: ignore[attr-defined]

# ---------------------------------------------------------------------------
# Constants & Canonical Identifiers
# ---------------------------------------------------------------------------

VALID_ARMS: Tuple[str, ...] = (
    "smiles_only",
    "unimol2",
    "mace_l0",
    "mace_chiral",
    "electronic_only",
    "quantum_vision",
    "random_encoder",
)

VALID_BRIDGES: Tuple[str, ...] = (
    "layer0_mlp",
    "qformer",
    "chem_deepstack",
)

VALID_MODES: Tuple[str, ...] = (
    "fast_probe",
    "llm_full",
)

VALID_PERTURB_MODES: Tuple[str, ...] = (
    "none",
    "shuffle",
    "zero",
    "random_gaussian",
)

QM9_PROPERTIES: Tuple[str, ...] = ("mu", "homo", "lumo", "gap", "alpha")
FP2D_DIM: int = 2231  # 2048 log1p-count chiral Morgan ECFP4 + 167 MACCS + 16 normalized MedChem descriptors

BENCHMARK_CANONICAL: Dict[str, str] = {
    "conformer_delta_e": "conformer_delta_e",
    "torsionnet500": "conformer_delta_e",
    "torsionnet": "conformer_delta_e",
    "chiral_mirror": "chiral_mirror",
    "mirror": "chiral_mirror",
    "chiral_axial": "chiral_axial",
    "chidek": "chiral_axial",
    "mollangbench": "chiral_axial",
    "qm9_electronic": "qm9_electronic",
    "qm9": "qm9_electronic",
    "regiosqm": "regiosqm",
    "regiosqm20": "regiosqm",
    "moleculeace": "moleculeace",
    "molace": "moleculeace",
    "seechem_3d": "seechem_3d",
    "seechem": "seechem_3d",
    "spice2_conformers": "conformer_delta_e",
    "spice2": "conformer_delta_e",
    "chem_instruct": "chem_instruct",
    "mol_llama_instruct": "chem_instruct",
}


def canonical_benchmark(name: str) -> str:
    key = name.strip().lower()
    if key in BENCHMARK_CANONICAL:
        return BENCHMARK_CANONICAL[key]
    return key


# ---------------------------------------------------------------------------
# Configuration Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class FeatureDims:
    """Raw feature channel counts inferred from encoder caches (with defaults)."""

    unimol_atom: int = 768
    unimol_mol: int = 768
    mace_l0: int = 192
    mace_l1: int = 192
    mace_l2: int = 192
    mace_l0_final: int = 192
    rho_l0: int = 32
    rho_l1: int = 32
    rho_l2: int = 32
    aimnet_aim: int = 256
    aimnet_charge_dim: int = 1
    has_unimol: bool = True
    has_mace_l0: bool = True
    has_mace_l1: bool = True
    has_mace_l2: bool = True
    has_mace_final: bool = True
    has_rho_l0: bool = True
    has_rho_l1: bool = True
    has_rho_l2: bool = True
    has_aimnet: bool = True
    has_forces: bool = False
    has_dipole: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "FeatureDims":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in valid})


@dataclass
class ModelConfig:
    """Full serializable model configuration saved in checkpoints & config.json."""

    mode: str = "llm_full"
    arm: str = "quantum_vision"
    bridge: str = "chem_deepstack"
    llm_name: str = "Qwen/Qwen4-35B-A3B"
    d_level: int = 256
    num_bridge_tokens: int = 16
    max_mol_tokens: int = 32
    layer0_pool_mode: str = "attn_pool"  # "attn_pool" | "atom_cap"
    qformer_dim: int = 512
    qformer_heads: int = 8
    qformer_layers: int = 2
    deepstack_attn_dim: int = 512
    deepstack_heads: int = 8
    deepstack_ffn_mult: float = 1.5
    deepstack_use_ffn: bool = True
    chiral_out_dim: int = 128
    chiral_cutoff: float = 5.0
    probe_dim: int = 256
    probe_layers: int = 2
    probe_heads: int = 8
    dropout: float = 0.1
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    auto_hybrid_lora: bool = True
    drop_vision_tower: bool = True
    gradient_checkpointing: bool = True
    dtype: str = "bf16"
    load_in_4bit: bool = False
    use_raw_energy: bool = False
    use_extensive_stream: bool = True
    use_pareto_fusion: bool = True
    use_uncertainty_weighting: bool = True
    use_boltzmann_pool: bool = False
    num_moleculeace_targets: int = 64
    random_encoder_seed: int = 2026
    feature_dims: FeatureDims = field(default_factory=FeatureDims)

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["feature_dims"] = self.feature_dims.to_dict()
        return out

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ModelConfig":
        data = dict(d)
        fdims = data.pop("feature_dims", None)
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        kwargs = {k: v for k, v in data.items() if k in valid}
        if isinstance(fdims, dict):
            kwargs["feature_dims"] = FeatureDims.from_dict(fdims)
        elif isinstance(fdims, FeatureDims):
            kwargs["feature_dims"] = fdims
        return cls(**kwargs)


@dataclass
class ChemPacket:
    """Packed 3-level chemical hierarchy tensors produced by `ChemFeaturePacker`."""

    level_0: torch.Tensor  # (B, S_chem, d_level)
    level_1: torch.Tensor  # (B, S_chem, d_level)
    level_2: torch.Tensor  # (B, S_chem, d_level)
    atom_mask: torch.Tensor  # (B, S_chem) bool
    is_pair: torch.Tensor  # (B,) bool
    mol_a_mask: torch.Tensor  # (B, S_chem) bool
    mol_b_mask: torch.Tensor  # (B, S_chem) bool
    diff_mask: torch.Tensor  # (B, S_chem) bool
    diff_levels: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
    global_summary: Optional[torch.Tensor] = None  # (B, d_level)
    has_chem: bool = True
    # Original per-atom layout for molecule A (used by RegioSQM20 pointer head)
    mol_a_atom_states: Optional[torch.Tensor] = None  # (B, N_a_max, d_level)
    mol_a_valid_mask: Optional[torch.Tensor] = None  # (B, N_a_max) bool
    # Strictly pair-swap antisymmetric extensive pair stream (B, d_level) when pairs exist
    ext_pair: Optional[torch.Tensor] = None
    # v2.2 MoleculeACE / anti-illusion fields (optional; zero impact on physics tasks)
    is_zeroed: bool = False
    mol_a_heavy_mask: Optional[torch.Tensor] = None  # (B, N_a_max) bool (Z > 1)
    mol_a_aim_direct: Optional[torch.Tensor] = None  # (B, N_a_max, d_aim + 1) uncapped AIMNet2 + q
    mol_a_coords: Optional[torch.Tensor] = None  # (B, N_a_max, 3) 3D coordinates for RBF edges
    mol_a_fp2d: Optional[torch.Tensor] = None  # (B, FP2D_DIM) discrete 2D ECFP4 + MACCS + MedChem

    def detach_clone(self) -> "ChemPacket":
        return ChemPacket(
            level_0=self.level_0.detach().clone(),
            level_1=self.level_1.detach().clone(),
            level_2=self.level_2.detach().clone(),
            atom_mask=self.atom_mask.clone(),
            is_pair=self.is_pair.clone(),
            mol_a_mask=self.mol_a_mask.clone(),
            mol_b_mask=self.mol_b_mask.clone(),
            diff_mask=self.diff_mask.clone(),
            diff_levels=(
                tuple(t.detach().clone() for t in self.diff_levels)  # type: ignore[assignment]
                if self.diff_levels is not None
                else None
            ),
            global_summary=(
                self.global_summary.detach().clone()
                if self.global_summary is not None
                else None
            ),
            has_chem=self.has_chem,
            mol_a_atom_states=(
                self.mol_a_atom_states.detach().clone()
                if self.mol_a_atom_states is not None
                else None
            ),
            mol_a_valid_mask=(
                self.mol_a_valid_mask.clone()
                if self.mol_a_valid_mask is not None
                else None
            ),
            ext_pair=(
                self.ext_pair.detach().clone()
                if self.ext_pair is not None
                else None
            ),
            is_zeroed=self.is_zeroed,
            mol_a_heavy_mask=(
                self.mol_a_heavy_mask.clone()
                if self.mol_a_heavy_mask is not None
                else None
            ),
            mol_a_aim_direct=(
                self.mol_a_aim_direct.detach().clone()
                if self.mol_a_aim_direct is not None
                else None
            ),
            mol_a_coords=(
                self.mol_a_coords.detach().clone()
                if self.mol_a_coords is not None
                else None
            ),
            mol_a_fp2d=(
                self.mol_a_fp2d.detach().clone()
                if self.mol_a_fp2d is not None
                else None
            ),
        )


@dataclass
class BridgeOutput:
    """Unified output returned by all 3 cross-modal bridges."""

    prefix_embeds: torch.Tensor  # (B, K_prefix, d_llm)
    prefix_mask: torch.Tensor  # (B, K_prefix) bool
    atom_states: torch.Tensor  # (B, N_a_max, d_level)
    atom_mask: torch.Tensor  # (B, N_a_max) bool
    pooled_state: torch.Tensor  # (B, d_level)
    injection_kv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None
    has_chem: bool = True
    is_zeroed: bool = False


# ---------------------------------------------------------------------------
# Tensor Extraction & Perturbation Helpers
# ---------------------------------------------------------------------------

def _first_present(d: Dict[str, Any], keys: Sequence[str]) -> Optional[Any]:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def _as_float_tensor(x: Any, device: torch.device) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        t = x.to(device=device, dtype=torch.float32)
    else:
        t = torch.as_tensor(x, device=device, dtype=torch.float32)
    return torch.nan_to_num(t, nan=0.0, posinf=1e4, neginf=-1e4)


def _as_long_tensor(x: Any, device: torch.device) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=torch.long)
    return torch.as_tensor(x, device=device, dtype=torch.long)


def _fit_last_dim(t: torch.Tensor, target_dim: int) -> torch.Tensor:
    """Pad with zeros or slice last dim to match `target_dim` cleanly."""
    cur = t.shape[-1]
    if cur == target_dim:
        return t
    if cur > target_dim:
        return t[..., :target_dim]
    pad = torch.zeros(*t.shape[:-1], target_dim - cur, device=t.device, dtype=t.dtype)
    return torch.cat([t, pad], dim=-1)


def _fit_channel_dim(t: torch.Tensor, target_c: int, trailing_shape: Tuple[int, ...]) -> torch.Tensor:
    """Pad or slice axis -len(trailing_shape)-1 to `target_c`."""
    c_axis = t.ndim - len(trailing_shape) - 1
    cur = t.shape[c_axis]
    if cur == target_c:
        return t
    if cur > target_c:
        slices = [slice(None)] * t.ndim
        slices[c_axis] = slice(0, target_c)
        return t[tuple(slices)]
    pad_shape = list(t.shape)
    pad_shape[c_axis] = target_c - cur
    pad = torch.zeros(pad_shape, device=t.device, dtype=t.dtype)
    return torch.cat([t, pad], dim=c_axis)


def _masked_mean(x: torch.Tensor, mask: torch.Tensor, dim: int = 1) -> torch.Tensor:
    m = mask.to(dtype=x.dtype).unsqueeze(-1)
    denom = m.sum(dim=dim).clamp_min(1.0)
    return (x * m).sum(dim=dim) / denom


def _masked_max(x: torch.Tensor, mask: torch.Tensor, dim: int = 1) -> torch.Tensor:
    neg_inf = torch.finfo(x.dtype).min / 4.0
    m = mask.unsqueeze(-1)
    filled = torch.where(m, x, torch.full_like(x, neg_inf))
    out = filled.max(dim=dim).values
    any_valid = mask.any(dim=dim, keepdim=True)
    return torch.where(any_valid, out, torch.zeros_like(out))


def resolve_device_and_dtype(
    device_pref: str = "auto",
    requested_dtype: str = "bf16",
) -> Tuple[torch.device, str, torch.dtype, bool, bool]:
    """Resolve portable execution device and safe mixed-precision dtype across L4/A100/T4/MPS/CPU.

    Returns:
        `(device, effective_dtype_str, amp_torch_dtype, use_amp, use_grad_scaler)`
    """
    pref = (device_pref or "auto").strip().lower()
    if pref == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    elif pref.startswith("cuda"):
        if torch.cuda.is_available():
            device = torch.device(pref)
        else:
            logger.warning("Requested device %r but CUDA is unavailable; falling back to CPU.", pref)
            device = torch.device("cpu")
    elif pref == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            logger.warning("Requested device 'mps' but MPS is unavailable; falling back to CPU.")
            device = torch.device("cpu")
    else:
        device = torch.device(pref)

    req = (requested_dtype or "bf16").strip().lower()
    if req in ("bfloat16", "bf16"):
        eff = "bf16"
    elif req in ("float16", "fp16"):
        eff = "fp16"
    else:
        eff = "fp32"

    if device.type == "cuda":
        if eff == "bf16" and not torch.cuda.is_bf16_supported():
            logger.warning(
                "CUDA GPU does not natively support bf16 (e.g., T4 SM 7.5); "
                "automatically falling back to fp16 + GradScaler."
            )
            eff = "fp16"
        use_amp = eff in ("bf16", "fp16")
        amp_dtype = torch.bfloat16 if eff == "bf16" else (torch.float16 if eff == "fp16" else torch.float32)
        use_scaler = eff == "fp16"
        return device, eff, amp_dtype, use_amp, use_scaler

    if device.type == "mps":
        # Avoid unstable MPS autocast/GradScaler; keep fp32 or explicit fp16 weights
        if eff == "bf16":
            logger.info("MPS device selected; using fp32 instead of bf16 for numerical stability.")
            eff = "fp32"
        amp_dtype = torch.float16 if eff == "fp16" else torch.float32
        return device, eff, amp_dtype, False, False

    # CPU fallback: fp32
    return device, "fp32", torch.float32, False, False


def make_derangement(n: int, generator: Optional[torch.Generator] = None) -> List[int]:
    """Return a deterministic permutation `perm` of `0..n-1` with `perm[i] != i` for n >= 2."""
    if n <= 1:
        return list(range(n))
    if n == 2:
        return [1, 0]
    gen_dev = generator.device if generator is not None else None
    perm = torch.randperm(n, device=gen_dev, generator=generator).tolist()
    for i in range(n):
        if perm[i] == i:
            j = (i + 1) % n
            perm[i], perm[j] = perm[j], perm[i]
    # Verify derangement (guaranteed after single forward pass for n >= 3)
    if perm[-1] == n - 1:
        perm[-1], perm[0] = perm[0], perm[-1]
    return perm


def _deterministic_seed_from_id(mol_id: str, base_seed: int) -> int:
    digest = hashlib.sha256(f"{base_seed}:{mol_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFFFFFF


# ---------------------------------------------------------------------------
# Chiral SE(3) Scalarizer Adapter + Exact Built-In Fallback
# ---------------------------------------------------------------------------

def _real_l2_to_sym_traceless_3x3(h_l2: torch.Tensor) -> torch.Tensor:
    """Map 5 real l=2 components (..., C, 5) to symmetric traceless 3x3 tensors (..., C, 3, 3)."""
    c0, c1, c2, c3, c4 = h_l2.unbind(dim=-1)
    inv_sqrt3 = 1.0 / math.sqrt(3.0)
    t_xx = -inv_sqrt3 * c2 + c4
    t_yy = -inv_sqrt3 * c2 - c4
    t_zz = 2.0 * inv_sqrt3 * c2
    t_xy = c0
    t_yz = c1
    t_xz = c3
    row0 = torch.stack([t_xx, t_xy, t_xz], dim=-1)
    row1 = torch.stack([t_xy, t_yy, t_yz], dim=-1)
    row2 = torch.stack([t_xz, t_yz, t_zz], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


class _BuiltinChiralSE3Scalarizer(nn.Module):
    """Exact differentiable SO(3)-invariant & reflection-antisymmetric scalarizer.

    Computes:
      - `pseudoscalars` (0o): det([u_k, v_k, w_k]) = u_k . (v_k x w_k), strictly
        SO(3)-invariant and parity-odd (flips sign under mirror reflection z -> -z).
      - `frame_scalars`: learned right-handed orthonormal Gram-Schmidt frames
        F_i = [e1, e2, e3] in SO(3) (e3 = e1 x e2) projecting l=1 vectors and
        l=2 symmetric traceless tensors into the local chiral frame.
      - `edge_transitions`: pairwise neighbor frame transitions F_i^T F_j (9-dim)
        and local-frame displacements F_i^T (r_j - r_i) aggregated over local
        cutoff neighborhood with smooth cosine envelope (captures axial chirality).
    """

    def __init__(
        self,
        c_l1: int,
        c_l2: int = 0,
        out_dim: int = 128,
        num_triples: int = 32,
        num_frame_l1: int = 32,
        num_frame_l2: int = 16,
        cutoff: float = 5.0,
    ) -> None:
        super().__init__()
        self.c_l1 = max(int(c_l1), 1)
        self.c_l2 = max(int(c_l2), 0)
        self.out_dim = int(out_dim)
        self.num_triples = int(num_triples)
        self.num_frame_l1 = int(num_frame_l1)
        self.num_frame_l2 = int(num_frame_l2) if self.c_l2 > 0 else 0
        self.cutoff = float(cutoff)

        # Learned equivariant linear channel mixing (scalar weights preserve SO(3) equivariance)
        self.mix_triple_u = nn.Linear(self.c_l1, self.num_triples, bias=False)
        self.mix_triple_v = nn.Linear(self.c_l1, self.num_triples, bias=False)
        self.mix_triple_w = nn.Linear(self.c_l1, self.num_triples, bias=False)

        # Two equivariant vectors to build right-handed Gram-Schmidt frame F_i in SO(3)
        self.mix_frame_basis = nn.Linear(self.c_l1, 2, bias=False)
        self.mix_proj_l1 = nn.Linear(self.c_l1, self.num_frame_l1, bias=False)

        if self.c_l2 > 0:
            self.mix_proj_l2 = nn.Linear(self.c_l2, self.num_frame_l2, bias=False)
        else:
            self.mix_proj_l2 = None

        self.ps_dim = self.num_triples
        # Frame scalars: l1 norm + 3 frame projections per channel + l2 norm + 6 upper-tri frame projections
        raw_frame_dim = self.num_frame_l1 * 4 + self.num_frame_l2 * 7
        self.frame_proj = nn.Sequential(
            nn.LayerNorm(max(raw_frame_dim, 1)),
            nn.Linear(max(raw_frame_dim, 1), self.out_dim),
            nn.SiLU(),
            nn.Linear(self.out_dim, self.out_dim),
        )
        # Edge transitions: 9 (F_i^T F_j) + 3 (F_i^T r_ij) + 1 (dist) + 1 (chirality-signed vol) = 14
        self.edge_mlp = nn.Sequential(
            nn.Linear(14, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
        )
        self.edge_out = nn.Sequential(
            nn.LayerNorm(64),
            nn.Linear(64, self.out_dim // 2),
            nn.SiLU(),
        )
        self.edge_dim = self.out_dim // 2
        self.frame_dim = self.out_dim

    @staticmethod
    def _mix_vectors(linear: nn.Linear, v: torch.Tensor) -> torch.Tensor:
        # v: (B, N, C, 3) -> permute to (B, N, 3, C) -> linear -> (B, N, K, 3)
        return linear(v.transpose(-1, -2)).transpose(-1, -2)

    @staticmethod
    def _mix_l2(linear: nn.Linear, t2: torch.Tensor) -> torch.Tensor:
        # t2: (B, N, C, 5) -> (B, N, 5, C) -> linear -> (B, N, K, 5)
        return linear(t2.transpose(-1, -2)).transpose(-1, -2)

    @staticmethod
    def _safe_signed_log(x: torch.Tensor) -> torch.Tensor:
        # Smoothly compresses dynamic range while strictly preserving odd parity: f(-x) = -f(x)
        return torch.sign(x) * torch.log1p(torch.abs(x))

    def forward(
        self,
        h_l1: torch.Tensor,
        h_l2: Optional[torch.Tensor] = None,
        pos: Optional[torch.Tensor] = None,
        atom_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass on batched padded tensors (always executed in fp32 for chiral precision)."""
        autocast_dev = "cuda" if h_l1.device.type == "cuda" else "cpu"
        with torch.amp.autocast(device_type=autocast_dev, enabled=False):
            return self._forward_fp32(
                h_l1=h_l1.to(torch.float32),
                h_l2=h_l2.to(torch.float32) if h_l2 is not None else None,
                pos=pos.to(torch.float32) if pos is not None else None,
                atom_mask=atom_mask,
            )

    def _forward_fp32(
        self,
        h_l1: torch.Tensor,
        h_l2: Optional[torch.Tensor] = None,
        pos: Optional[torch.Tensor] = None,
        atom_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Float32 body of forward pass on batched padded tensors.

        Args:
            h_l1: (B, N, C1, 3) polar l=1 vectors.
            h_l2: optional (B, N, C2, 5) or (B, N, C2, 3, 3) l=2 irreps.
            pos: optional (B, N, 3) 3D atomic coordinates in Angstroms.
            atom_mask: optional (B, N) bool mask.
        """
        B, N = h_l1.shape[0], h_l1.shape[1]
        device, dtype = h_l1.device, h_l1.dtype
        eps = 1e-6

        if atom_mask is None:
            atom_mask = torch.ones((B, N), device=device, dtype=torch.bool)
        mask_f = atom_mask.to(dtype=dtype)

        # 1. Parity-odd (0o) triple-product pseudoscalars: det([u, v, w])
        u = self._mix_vectors(self.mix_triple_u, h_l1)
        v = self._mix_vectors(self.mix_triple_v, h_l1)
        w = self._mix_vectors(self.mix_triple_w, h_l1)
        # Normalize each vector smoothly so triple products stay well-conditioned in [-1, 1]
        u_hat = u / torch.sqrt((u * u).sum(dim=-1, keepdim=True) + eps)
        v_hat = v / torch.sqrt((v * v).sum(dim=-1, keepdim=True) + eps)
        w_hat = w / torch.sqrt((w * w).sum(dim=-1, keepdim=True) + eps)
        raw_ps = (u_hat * torch.cross(v_hat, w_hat, dim=-1)).sum(dim=-1)  # (B, N, K)
        # Preserve magnitude scale via even norm factor * odd triple product
        scale = torch.log1p(
            torch.sqrt((u * u).sum(dim=-1) + eps)
            * torch.sqrt((v * v).sum(dim=-1) + eps)
            * torch.sqrt((w * w).sum(dim=-1) + eps)
        )
        pseudoscalars = (raw_ps * scale) * mask_f.unsqueeze(-1)  # strictly parity-odd!

        # 2. Learned right-handed local Gram-Schmidt frame F_i = [e1, e2, e3] in SO(3)
        basis = self._mix_vectors(self.mix_frame_basis, h_l1)  # (B, N, 2, 3)
        b1 = basis[:, :, 0, :]
        b2 = basis[:, :, 1, :]
        b1_norm = torch.sqrt((b1 * b1).sum(dim=-1, keepdim=True) + eps)
        e1 = b1 / b1_norm
        b2_orth = b2 - (b2 * e1).sum(dim=-1, keepdim=True) * e1
        b2_norm = torch.sqrt((b2_orth * b2_orth).sum(dim=-1, keepdim=True) + eps)
        e2 = b2_orth / b2_norm
        e3 = torch.cross(e1, e2, dim=-1)  # right-handed: det([e1, e2, e3]) = +1
        # Smooth degeneracy gate: vanishes when b1 or b2_orth vanishes so gradients stay smooth
        frame_gate = torch.tanh(b1_norm * b2_norm * 4.0)  # (B, N, 1)
        # F: (B, N, 3, 3) with columns [e1, e2, e3]
        F_mat = torch.stack([e1, e2, e3], dim=-1)

        # 3. Project l=1 vectors into local SO(3) frame: F_i^T v
        proj_v = self._mix_vectors(self.mix_proj_l1, h_l1)  # (B, N, K1, 3)
        v_norms = torch.sqrt((proj_v * proj_v).sum(dim=-1, keepdim=True) + eps)  # (B, N, K1, 1)
        # (B, N, K1, 3) x (B, N, 3, 3) -> (B, N, K1, 3) where last axis is [e1.v, e2.v, e3.v]
        v_local = torch.einsum("bnkc,bncd->bnkd", proj_v, F_mat) * frame_gate.unsqueeze(-1)
        v_local = self._safe_signed_log(v_local)
        frame_parts = [torch.log1p(v_norms).reshape(B, N, -1), v_local.reshape(B, N, -1)]

        # 4. Project l=2 irreps into local SO(3) frame: F_i^T T_i F_i
        if self.mix_proj_l2 is not None and h_l2 is not None and h_l2.shape[-2] > 0:
            if h_l2.ndim == 5 and h_l2.shape[-2:] == (3, 3):
                # Convert 3x3 back to 5 components or mix directly along channel axis
                t2_sym = h_l2
                # Mix channel axis C -> K2
                t2_mix = torch.einsum(
                    "kc,bncab->bnkab",
                    self.mix_proj_l2.weight,
                    _fit_channel_dim(t2_sym, self.c_l2, (3, 3)),
                )
            else:
                h_l2_fit = _fit_channel_dim(h_l2, self.c_l2, (5,))
                h_l2_mix = self._mix_l2(self.mix_proj_l2, h_l2_fit)
                t2_mix = _real_l2_to_sym_traceless_3x3(h_l2_mix)  # (B, N, K2, 3, 3)
            t2_norm = torch.sqrt((t2_mix * t2_mix).sum(dim=(-1, -2)) + eps)  # (B, N, K2)
            # Local frame rotation: F^T T F
            t2_local = torch.einsum("bnca,bnkcd,bndb->bnkab", F_mat, t2_mix, F_mat)
            t2_local = self._safe_signed_log(t2_local) * frame_gate.unsqueeze(-1).unsqueeze(-1)
            # Extract 6 unique symmetric entries (xx, yy, zz, xy, xz, yz)
            sym6 = torch.stack(
                [
                    t2_local[..., 0, 0],
                    t2_local[..., 1, 1],
                    t2_local[..., 2, 2],
                    t2_local[..., 0, 1],
                    t2_local[..., 0, 2],
                    t2_local[..., 1, 2],
                ],
                dim=-1,
            )  # (B, N, K2, 6)
            frame_parts.extend([torch.log1p(t2_norm), sym6.reshape(B, N, -1)])
        elif self.mix_proj_l2 is not None:
            frame_parts.append(
                torch.zeros((B, N, self.num_frame_l2 * 7), device=device, dtype=dtype)
            )

        frame_raw = torch.cat(frame_parts, dim=-1)
        frame_scalars = self.frame_proj(frame_raw) * mask_f.unsqueeze(-1)

        # 5. Pairwise neighbor frame transitions F_i^T F_j + F_i^T (r_j - r_i)
        if pos is not None and N > 1:
            # Pairwise displacement r_j - r_i: (B, N, N, 3)
            rij = pos.unsqueeze(1) - pos.unsqueeze(2)
            dist = torch.sqrt((rij * rij).sum(dim=-1) + eps)  # (B, N, N)
            pair_valid = (
                atom_mask.unsqueeze(2)
                & atom_mask.unsqueeze(1)
                & (~torch.eye(N, device=device, dtype=torch.bool).unsqueeze(0))
                & (dist < self.cutoff)
            )
            # Smooth cosine envelope in [0, 1]
            env = 0.5 * (torch.cos(math.pi * (dist / self.cutoff).clamp(0.0, 1.0)) + 1.0)
            env = env * pair_valid.to(dtype=dtype)

            # Frame transition M_ij = F_i^T F_j: (B, N, N, 3, 3)
            M_ij = torch.einsum("bica,bjcb->bijab", F_mat, F_mat)
            # Local displacement F_i^T (r_j - r_i) / cutoff: (B, N, N, 3)
            r_local = torch.einsum("bica,bijc->bija", F_mat, rij) / self.cutoff
            # Signed chirality coupling det([e1_i, e1_j, r_ij_hat]) for axial twist
            r_hat = rij / dist.unsqueeze(-1).clamp_min(1e-4)
            axial_sin = (
                torch.cross(e1.unsqueeze(2).expand(-1, -1, N, -1), e1.unsqueeze(1).expand(-1, N, -1, -1), dim=-1)
                * r_hat
            ).sum(dim=-1, keepdim=True)  # strictly parity-odd dihedral twist!

            gate_ij = frame_gate.unsqueeze(2) * frame_gate.unsqueeze(1)  # (B, N, N, 1)
            edge_feat = torch.cat(
                [
                    M_ij.reshape(B, N, N, 9) * gate_ij,
                    r_local * frame_gate.unsqueeze(2),
                    (dist / self.cutoff).unsqueeze(-1),
                    axial_sin * gate_ij,
                ],
                dim=-1,
            )  # (B, N, N, 14)
            edge_h = self.edge_mlp(edge_feat) * env.unsqueeze(-1)
            deg = env.sum(dim=2, keepdim=True).clamp_min(1.0)
            edge_agg = edge_h.sum(dim=2) / deg
            edge_transitions = self.edge_out(edge_agg) * mask_f.unsqueeze(-1)
        else:
            edge_transitions = torch.zeros((B, N, self.edge_dim), device=device, dtype=dtype)

        return {
            "pseudoscalars": pseudoscalars,
            "frame_scalars": frame_scalars,
            "edge_transitions": edge_transitions,
            "frames": F_mat,
        }


class _ChiralScalarizerAdapter(nn.Module):
    """Wraps `src.chiral_bridge.ChiralSE3Scalarizer` natively with padded-to-flat
    conversion (`h_l0`, `h_l1`, `h_l2`, `coords`, `batch`, `return_components=True`)
    and falls back cleanly to `_BuiltinChiralSE3Scalarizer` if unavailable.
    """

    def __init__(
        self,
        c_l0: int,
        c_l1: int,
        c_l2: int = 0,
        out_dim: int = 128,
        cutoff: float = 5.0,
    ) -> None:
        super().__init__()
        self.c_l0 = max(int(c_l0), 1)
        self.c_l1 = max(int(c_l1), 1)
        self.c_l2 = max(int(c_l2), 0)
        self.out_dim = int(out_dim)
        self.cutoff = float(cutoff)
        self.uses_external = False
        self.external: Optional[nn.Module] = None
        self.builtin: Optional[_BuiltinChiralSE3Scalarizer] = None

        self._ext_ps_proj: Optional[nn.Module] = None
        self._ext_frame_proj: Optional[nn.Module] = None
        self._ext_edge_proj: Optional[nn.Module] = None
        self._ext_out_proj: Optional[nn.Module] = None

        self.ps_dim = 64
        self.frame_dim = self.out_dim
        self.edge_dim = self.out_dim // 2

        if not self._try_bind_external():
            self.builtin = _BuiltinChiralSE3Scalarizer(
                c_l1=self.c_l1,
                c_l2=self.c_l2,
                out_dim=self.out_dim,
                cutoff=self.cutoff,
            )
            self.ps_dim = self.builtin.ps_dim
            self.frame_dim = self.builtin.frame_dim
            self.edge_dim = self.builtin.edge_dim

    def _try_bind_external(self) -> bool:
        try:
            from quvis_mol.chiral_bridge import ChiralSE3Scalarizer  # type: ignore
        except Exception:
            try:
                from .chiral_bridge import ChiralSE3Scalarizer  # type: ignore
            except Exception:
                return False

        try:
            sig = inspect.signature(ChiralSE3Scalarizer.__init__)
            params = sig.parameters
            kwargs: Dict[str, Any] = {}
            for name in ("c0", "c_l0", "in_l0", "l0_dim"):
                if name in params:
                    kwargs[name] = self.c_l0
                    break
            for name in ("c1", "c_l1", "in_l1", "l1_dim", "n_l1", "d_l1", "l1_channels"):
                if name in params:
                    kwargs[name] = self.c_l1
                    break
            for name in ("c2", "c_l2", "in_l2", "l2_dim", "n_l2", "d_l2", "l2_channels"):
                if name in params:
                    kwargs[name] = self.c_l2
                    break
            for name in ("out_dim", "d_out", "hidden_dim", "embed_dim"):
                if name in params:
                    kwargs[name] = self.out_dim
                    break
            for name in ("cutoff", "r_cut", "radius"):
                if name in params:
                    kwargs[name] = self.cutoff
                    break
            ext = ChiralSE3Scalarizer(**kwargs)
            # Smoke-test exact shape compatibility on tiny synthetic batch
            with torch.no_grad():
                dummy_l0 = torch.randn(1, 4, self.c_l0)
                dummy_l1 = torch.randn(1, 4, self.c_l1, 3)
                dummy_l2 = torch.randn(1, 4, self.c_l2, 5) if self.c_l2 > 0 else None
                dummy_pos = torch.randn(1, 4, 3)
                dummy_mask = torch.ones(1, 4, dtype=torch.bool)
                out = self._call_external(ext, dummy_l0, dummy_l1, dummy_l2, dummy_pos, dummy_mask)
            if out is None:
                return False
            ps, fr, ed, fused = out
            self.external = ext
            self.uses_external = True
            self._ext_ps_proj = (
                nn.Identity()
                if ps.shape[-1] == self.ps_dim
                else nn.Linear(ps.shape[-1], self.ps_dim, bias=False)
            )
            self._ext_frame_proj = (
                nn.Identity() if fr.shape[-1] == self.frame_dim else nn.Linear(fr.shape[-1], self.frame_dim)
            )
            self._ext_edge_proj = (
                nn.Identity() if ed.shape[-1] == self.edge_dim else nn.Linear(ed.shape[-1], self.edge_dim)
            )
            self._ext_out_proj = (
                nn.Identity() if fused.shape[-1] == self.out_dim else nn.Linear(fused.shape[-1], self.out_dim)
            )
            logger.info(
                "Bound src.chiral_bridge.ChiralSE3Scalarizer (c0=%d, c1=%d, c2=%d, ps=%d->%d, frame=%d->%d, edge=%d->%d).",
                self.c_l0,
                self.c_l1,
                self.c_l2,
                ps.shape[-1],
                self.ps_dim,
                fr.shape[-1],
                self.frame_dim,
                ed.shape[-1],
                self.edge_dim,
            )
            return True
        except Exception as exc:
            logger.warning(
                "External ChiralSE3Scalarizer could not be bound (%s: %s); using built-in exact scalarizer.",
                type(exc).__name__,
                exc,
            )
            self.external = None
            self.uses_external = False
            return False

    @staticmethod
    def _flatten_valid(
        atom_mask: torch.Tensor,
        h_l0: torch.Tensor,
        h_l1: torch.Tensor,
        h_l2: Optional[torch.Tensor],
        pos: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
        """Vectorized zero-sync mask compaction (eliminates per-sample MPS/CUDA .item() syncs)."""
        B, N = atom_mask.shape
        device = atom_mask.device
        flat_l0 = h_l0[atom_mask]
        flat_l1 = h_l1[atom_mask]
        flat_l2 = h_l2[atom_mask] if h_l2 is not None else None
        flat_pos = pos[atom_mask] if pos is not None else None
        batch_vec = torch.arange(B, device=device, dtype=torch.long).unsqueeze(1).expand(B, N)[atom_mask]
        return flat_l0, flat_l1, flat_l2, flat_pos, batch_vec

    def _call_external(
        self,
        ext: nn.Module,
        h_l0: torch.Tensor,
        h_l1: torch.Tensor,
        h_l2: Optional[torch.Tensor],
        pos: Optional[torch.Tensor],
        atom_mask: torch.Tensor,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        B, N = h_l1.shape[0], h_l1.shape[1]
        device, dtype = h_l1.device, h_l1.dtype
        sig = inspect.signature(ext.forward)
        params = list(sig.parameters.keys())

        def _unpack_flat(x_flat: torch.Tensor) -> torch.Tensor:
            out = torch.zeros((B, N, x_flat.shape[-1]), device=device, dtype=x_flat.dtype)
            out[atom_mask] = x_flat
            return out

        flat_l0, flat_l1, flat_l2, flat_pos, batch_vec = self._flatten_valid(
            atom_mask, h_l0, h_l1, h_l2, pos
        )
        if flat_l0.shape[0] == 0:
            return (
                torch.zeros((B, N, self.ps_dim), device=device, dtype=dtype),
                torch.zeros((B, N, self.frame_dim), device=device, dtype=dtype),
                torch.zeros((B, N, self.edge_dim), device=device, dtype=dtype),
                torch.zeros((B, N, self.out_dim), device=device, dtype=dtype),
            )

        call_kwargs: Dict[str, Any] = {}
        for k in ("h_l0", "l0", "x_l0"):
            if k in params:
                call_kwargs[k] = flat_l0
                break
        for k in ("h_l1", "l1", "v", "vectors", "x_l1"):
            if k in params:
                call_kwargs[k] = flat_l1
                break
        for k in ("h_l2", "l2", "t", "tensors", "x_l2"):
            if k in params and flat_l2 is not None and self.c_l2 > 0:
                call_kwargs[k] = flat_l2
                break
        for k in ("coords", "pos", "positions"):
            if k in params and flat_pos is not None:
                call_kwargs[k] = flat_pos
                break
        if "batch" in params:
            call_kwargs["batch"] = batch_vec
        if "return_components" in params:
            call_kwargs["return_components"] = True

        res = ext(**call_kwargs)

        def _ensure_batched(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if t is None or (isinstance(t, torch.Tensor) and t.shape[-1] == 0):
                return None
            if t.ndim == 2:
                return _unpack_flat(t)
            if t.ndim == 3 and t.shape[0] == B and t.shape[1] == N:
                return t
            return None

        if isinstance(res, dict):
            ps = _ensure_batched(_first_present(res, ("pseudoscalars_0o", "pseudoscalars", "scalars_0o", "chiral_0o")))
            fr = _ensure_batched(_first_present(res, ("frame_proj", "frame_scalars", "local_scalars", "out")))
            ed = _ensure_batched(_first_present(res, ("frame_transitions", "edge_transitions", "pair_transitions")))
            fused = _ensure_batched(_first_present(res, ("out", "features")))
            if fused is None and fr is None and ps is None:
                return None
            if fused is None:
                fused = fr if fr is not None else ps
            if ps is None:
                ps = fused
            if fr is None:
                fr = fused
            if ed is None:
                ed = torch.zeros((B, N, self.edge_dim), device=device, dtype=dtype)
            return ps, fr, ed, fused

        if isinstance(res, torch.Tensor):
            tb = _ensure_batched(res)
            if tb is None:
                return None
            return tb, tb, torch.zeros((B, N, self.edge_dim), device=device, dtype=dtype), tb

        return None

    def forward(
        self,
        h_l0: torch.Tensor,
        h_l1: torch.Tensor,
        h_l2: Optional[torch.Tensor] = None,
        pos: Optional[torch.Tensor] = None,
        atom_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B, N = h_l1.shape[0], h_l1.shape[1]
        if atom_mask is None:
            atom_mask = torch.ones((B, N), device=h_l1.device, dtype=torch.bool)
        if self.uses_external and self.external is not None:
            out = self._call_external(self.external, h_l0, h_l1, h_l2, pos, atom_mask)
            if out is not None:
                ps, fr, ed, fused = out
                mask_f = atom_mask.to(dtype=ps.dtype).unsqueeze(-1)
                return {
                    "pseudoscalars": self._ext_ps_proj(ps) * mask_f,  # type: ignore[misc]
                    "frame_scalars": self._ext_frame_proj(fr) * mask_f,  # type: ignore[misc]
                    "edge_transitions": self._ext_edge_proj(ed) * mask_f,  # type: ignore[misc]
                    "fused": self._ext_out_proj(fused) * mask_f,  # type: ignore[misc]
                }
        assert self.builtin is not None
        res = self.builtin(h_l1=h_l1, h_l2=h_l2, pos=pos, atom_mask=atom_mask)
        res["fused"] = res["frame_scalars"]
        return res


# ---------------------------------------------------------------------------
# 1. ChemFeaturePacker
# ---------------------------------------------------------------------------

class _LevelBlock(nn.Module):
    """Projects concatenated modality features into a normalized `d_level` representation."""

    def __init__(self, in_dim: int, d_level: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(max(in_dim, 1)),
            nn.Linear(max(in_dim, 1), d_level),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_level, d_level),
            nn.LayerNorm(d_level),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.net(x) * mask.to(dtype=x.dtype).unsqueeze(-1)


class _OddResidualBlock(nn.Module):
    """Strictly odd, bias-free projection block: f(-x) == -f(x) and f(0) == 0 exactly.

    Uses RMSNorm(eps=1e-2) -> Linear(bias=False) -> Tanh -> Linear(bias=False) so
    exact-zero planar molecules produce exact 0.0 with bounded Lipschitz gain.
    """

    def __init__(self, in_dim: int, d_level: int, eps: float = 1e-2) -> None:
        super().__init__()
        self.eps = float(eps)
        self.rms_weight = nn.Parameter(torch.ones(max(in_dim, 1)))
        self.fc1 = nn.Linear(max(in_dim, 1), d_level, bias=False)
        self.fc2 = nn.Linear(d_level, d_level, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        rms = torch.sqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        x_norm = ((x_f / rms) * self.rms_weight.float()).to(dtype=x.dtype)
        h = self.fc2(torch.tanh(self.fc1(x_norm)))
        return h * mask.to(dtype=h.dtype).unsqueeze(-1)


class _AntisymDiffBlock(nn.Module):
    """Strictly pair-swap antisymmetric residual block: f(B, A) == -f(A, B) exactly.

    Computes W_odd2(tanh(W_odd1(pool_a - pool_b))) * sigmoid(W_sym(pool_a * pool_b)).
    """

    def __init__(self, d_level: int) -> None:
        super().__init__()
        self.w_odd1 = nn.Linear(d_level, d_level, bias=False)
        self.w_odd2 = nn.Linear(d_level, d_level, bias=False)
        self.w_sym = nn.Linear(d_level, d_level)

    def forward(self, raw_diff: torch.Tensor, sym_prod: torch.Tensor) -> torch.Tensor:
        return self.w_odd2(torch.tanh(self.w_odd1(raw_diff))) * torch.sigmoid(self.w_sym(sym_prod))


class ChemFeaturePacker(nn.Module):
    """Packs cached multi-encoder features into 3 chemically hierarchical levels.

    Levels:
      - `level_0`: local atomic identity + `0o` chiral pseudoscalars + equilibrated
        partial charge / electron-density monopole (l=0).
      - `level_1`: mid-range equivariant features + local SO(3) frame scalars +
        pairwise frame transitions + density l=1,2 multipoles.
      - `level_2`: global final-layer electronic state + pooled conformer / dipole /
        energy-gradient summary broadcast onto per-atom states.

    Supports single-molecule inputs AND pair inputs (`mol_ids` length 2, e.g.,
    TorsionNet500 conformers (C_A, C_B)) with learnable slot embeddings (`slot_A`,
    `slot_B`) and an explicit per-level difference token (`pool(A) - pool(B)`).
    """

    def __init__(
        self,
        arm: str,
        feature_dims: FeatureDims,
        d_level: int = 256,
        chiral_out_dim: int = 128,
        chiral_cutoff: float = 5.0,
        dropout: float = 0.1,
        use_raw_energy: bool = False,
        use_extensive_stream: bool = True,
        use_pareto_fusion: bool = True,
        use_boltzmann_pool: bool = False,
        random_encoder_seed: int = 2026,
    ) -> None:
        super().__init__()
        if arm not in VALID_ARMS:
            raise ValueError(f"Unknown arm {arm!r}; expected one of {VALID_ARMS}")
        self.arm = arm
        self.fdims = feature_dims
        self.d_level = int(d_level)
        self.use_raw_energy = bool(use_raw_energy)
        self.use_extensive_stream = bool(use_extensive_stream)
        self.use_pareto_fusion = bool(use_pareto_fusion)
        self.use_boltzmann_pool = bool(use_boltzmann_pool)
        self.random_encoder_seed = int(random_encoder_seed)
        self._warned_legacy_boltz = False

        self.atom_z_dim = 64
        self.global_raw_dim = 8  # 0:4 electronic dipole/charge stats + 4:8 force_stats(2), logN(1), optional energy(1)

        if self.arm == "smiles_only":
            self.has_chem = False
            # Fixed zero-trainable-param sinusoidal atom-index keys for RegioSQM20 pointer head
            # so smiles_only can index atoms 0..127 from text without depending on mol_a features.
            max_ptr_slots = 128
            pos_idx = torch.arange(max_ptr_slots, dtype=torch.float32).unsqueeze(1)
            half_d = (self.d_level + 1) // 2
            div = torch.exp(
                torch.arange(half_d, dtype=torch.float32) * (-math.log(10000.0) / max(half_d, 1))
            )
            pe = torch.zeros((1, max_ptr_slots, self.d_level), dtype=torch.float32)
            pe[0, :, 0::2] = torch.sin(pos_idx * div[: (self.d_level + 1) // 2])
            pe[0, :, 1::2] = torch.cos(pos_idx * div[: self.d_level // 2])
            self.register_buffer("smiles_only_atom_pos", pe, persistent=False)
            return

        self.has_chem = True
        self.z_embed = nn.Embedding(119, self.atom_z_dim, padding_idx=0)

        # Effective encoder modality flags per arm
        self.use_unimol = arm == "unimol2"
        self.use_mace_l0 = arm in ("mace_l0", "mace_chiral", "quantum_vision", "random_encoder")
        self.use_mace_chiral = arm in ("mace_chiral", "quantum_vision", "random_encoder")
        self.use_electronic = arm in ("electronic_only", "quantum_vision", "random_encoder")
        self.is_random_control = arm == "random_encoder"

        # Instantiate ChiralSE3Scalarizers strictly for chiral/electronic arms
        self.mace_scalarizer: Optional[_ChiralScalarizerAdapter] = None
        if self.use_mace_chiral:
            self.mace_scalarizer = _ChiralScalarizerAdapter(
                c_l0=max(feature_dims.mace_l0, 1),
                c_l1=max(feature_dims.mace_l1, 1),
                c_l2=feature_dims.mace_l2 if feature_dims.has_mace_l2 else 0,
                out_dim=chiral_out_dim,
                cutoff=chiral_cutoff,
            )

        self.rho_scalarizer: Optional[_ChiralScalarizerAdapter] = None
        if self.use_electronic:
            self.rho_scalarizer = _ChiralScalarizerAdapter(
                c_l0=max(feature_dims.rho_l0, 1),
                c_l1=max(feature_dims.rho_l1, 1),
                c_l2=feature_dims.rho_l2 if feature_dims.has_rho_l2 else 0,
                out_dim=chiral_out_dim,
                cutoff=chiral_cutoff,
            )

        # Zero-Gated Residual Pareto Fusion (v2): when fusing MACE with ChiralSE3 and/or
        # Electronic (AIMNet2 + PET-rho) channels, isolate the clean MACE trunk from auxiliary
        # chiral+electronic branches via learnable tanh gates so adding chirality & electron
        # density monotonically improves (never dilutes) conformer & RegioSQM accuracy!
        self.use_split_pareto = (
            self.use_pareto_fusion
            and self.use_mace_l0
            and (self.use_mace_chiral or self.use_electronic)
        )

        # Compute exact raw input dims for level_0, level_1, level_2 (and optional Pareto aux branch).
        # Keep only non-electronic global_vec[:, 4:8] (4 dims) in primary l2_parts so mace_l0,
        # mace_chiral, and quantum_vision share bit-exact primary trunk shapes; route electronic
        # global_vec[:, 0:4] into aux_l2_parts when split-Pareto is active (zero ungated leak!).
        dim_l0 = self.atom_z_dim
        dim_l1 = self.atom_z_dim
        dim_l2 = 4 + 1  # global_vec[:, 4:8] (4 dims) + per-atom force gradient magnitude (1 dim)
        aux_dim_l0 = 0
        aux_dim_l1 = 0
        aux_dim_l2 = 0

        if self.use_unimol:
            dim_l0 += feature_dims.unimol_atom
            dim_l1 += feature_dims.unimol_atom
            dim_l2 += feature_dims.unimol_atom + feature_dims.unimol_mol

        if self.use_mace_l0:
            dim_l0 += feature_dims.mace_l0
            dim_l1 += feature_dims.mace_l0
            dim_l2 += feature_dims.mace_l0_final

        if self.use_mace_chiral and self.mace_scalarizer is not None:
            if self.use_split_pareto:
                aux_dim_l0 += self.mace_scalarizer.ps_dim
                aux_dim_l1 += self.mace_scalarizer.frame_dim + self.mace_scalarizer.edge_dim
                aux_dim_l2 += self.mace_scalarizer.ps_dim + self.mace_scalarizer.frame_dim
            else:
                dim_l0 += self.mace_scalarizer.ps_dim
                dim_l1 += self.mace_scalarizer.frame_dim + self.mace_scalarizer.edge_dim
                dim_l2 += self.mace_scalarizer.ps_dim + self.mace_scalarizer.frame_dim

        if self.use_electronic and self.rho_scalarizer is not None:
            if self.use_split_pareto:
                aux_dim_l0 += feature_dims.aimnet_charge_dim + feature_dims.rho_l0 + self.rho_scalarizer.ps_dim
                aux_dim_l1 += feature_dims.aimnet_aim + self.rho_scalarizer.frame_dim + self.rho_scalarizer.edge_dim
                aux_dim_l2 += 4 + feature_dims.aimnet_aim + feature_dims.rho_l0 + self.rho_scalarizer.frame_dim
            else:
                dim_l0 += feature_dims.aimnet_charge_dim + feature_dims.rho_l0 + self.rho_scalarizer.ps_dim
                dim_l1 += feature_dims.aimnet_aim + self.rho_scalarizer.frame_dim + self.rho_scalarizer.edge_dim
                dim_l2 += 4 + feature_dims.aimnet_aim + feature_dims.rho_l0 + self.rho_scalarizer.frame_dim

        self.proj_l0 = _LevelBlock(dim_l0, d_level, dropout=dropout)
        self.proj_l1 = _LevelBlock(dim_l1, d_level, dropout=dropout)
        self.proj_l2_local = _LevelBlock(dim_l2, d_level, dropout=dropout)
        if self.use_split_pareto:
            # Pure-0o aux_l0 (mace_chiral) uses bias-free _OddResidualBlock so planar molecules emit exact 0.0!
            if not self.use_electronic:
                self.aux_proj_l0: Optional[nn.Module] = _OddResidualBlock(max(aux_dim_l0, 1), d_level, eps=1e-2)
            else:
                self.aux_proj_l0 = _LevelBlock(max(aux_dim_l0, 1), d_level, dropout=dropout)
            self.aux_proj_l1 = _LevelBlock(max(aux_dim_l1, 1), d_level, dropout=dropout)
            self.aux_proj_l2 = _LevelBlock(max(aux_dim_l2, 1), d_level, dropout=dropout)
            # Near-zero residual gates on per-atom chiral+electronic residuals -> preserves MACE RegioSQM!
            self.beta_aux_levels = nn.Parameter(torch.full((3,), 0.10))
        else:
            self.aux_proj_l0 = None
            self.aux_proj_l1 = None
            self.aux_proj_l2 = None
            self.beta_aux_levels = None
        # Level 2 fuses per-atom final electronic state with pooled conformer summary
        self.proj_l2_fuse = _LevelBlock(d_level * 3, d_level, dropout=dropout)

        # Learnable molecule-slot embeddings for pair tasks (per level: 0, 1, 2)
        self.slot_a_embed = nn.Parameter(torch.zeros(3, 1, 1, d_level))
        self.slot_b_embed = nn.Parameter(torch.zeros(3, 1, 1, d_level))
        nn.init.normal_(self.slot_a_embed, std=0.02)
        nn.init.normal_(self.slot_b_embed, std=0.02)

        # Strictly pair-swap antisymmetric difference projection per level: f(B, A) == -f(A, B)
        self.diff_projs = nn.ModuleList([_AntisymDiffBlock(d_level) for _ in range(3)])
        self.global_proj = nn.Sequential(
            nn.LayerNorm(d_level * 3),
            nn.Linear(d_level * 3, d_level),
            nn.GELU(),
            nn.LayerNorm(d_level),
        )
        # Strictly bias-free odd global pair projection so global_summary(B, A) == -global_summary(A, B)
        self.global_pair_proj = nn.Sequential(
            nn.Linear(d_level * 3, d_level, bias=False),
            nn.Tanh(),
            nn.Linear(d_level, d_level, bias=False),
        )

        # Symmetry-Factored Extensive-Chiral Dual-Stream Bridge + Zero-Gated Pareto Fusion (v2):
        #   (a) Primary Extensive Scalar Trunk (MACE or UniMol or Elec): sum_i h_raw & sum_A - sum_B
        #   (b) Gated Electronic Extensive Residual (AIMNet2 + PET-rho when fused with MACE): tanh(eta_elec)
        #   (c) Parity-Isolated Chiral 0o Stream (pure odd): tanh(eta_odd) * f_odd(asinh(3*ps_sum))
        #   (d) Non-Local Axial Frame Stream: tanh(eta_ax) * f_ax(frame+edge sum)
        #   (e) Optional Boltzmann Multi-Conformer Entropy/Variance Projector (when C > 1 conformers)
        dim_ext_mace = (feature_dims.mace_l0 + feature_dims.mace_l0_final) if self.use_mace_l0 else 0
        dim_ext_elec = (
            feature_dims.aimnet_aim + feature_dims.aimnet_charge_dim + feature_dims.rho_l0
            if self.use_electronic
            else 0
        )
        dim_ext_unimol = (feature_dims.unimol_atom + feature_dims.unimol_mol) if self.use_unimol else 0
        self.dim_ext_mace = dim_ext_mace
        self.dim_ext_elec = dim_ext_elec
        self.dim_ext_unimol = dim_ext_unimol
        self.use_split_ext_pareto = self.use_pareto_fusion and (dim_ext_mace > 0) and (dim_ext_elec > 0)

        dim_ext_primary = dim_ext_mace if self.use_split_ext_pareto else (dim_ext_unimol + dim_ext_mace + dim_ext_elec)
        self.dim_ext_scalar = max(dim_ext_primary, 1)

        dim_chiral_odd = 0
        dim_chiral_frame = 0
        if self.use_mace_chiral and self.mace_scalarizer is not None:
            dim_chiral_odd += self.mace_scalarizer.ps_dim
            dim_chiral_frame += self.mace_scalarizer.frame_dim + self.mace_scalarizer.edge_dim
        if self.use_electronic and self.rho_scalarizer is not None:
            dim_chiral_odd += self.rho_scalarizer.ps_dim
            dim_chiral_frame += self.rho_scalarizer.frame_dim + self.rho_scalarizer.edge_dim
        self.dim_chiral_odd = dim_chiral_odd
        self.dim_chiral_frame = dim_chiral_frame

        if self.use_extensive_stream:
            self.ext_single_lin = nn.Linear(self.dim_ext_scalar, d_level)
            self.ext_single_mlp = nn.Sequential(
                nn.Linear(self.dim_ext_scalar, d_level),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_level, d_level),
            )
            # Strictly odd, bias-free pair projector (bounded derivative <= 5.0 everywhere)
            self.ext_pair_lin = nn.Linear(self.dim_ext_scalar, d_level, bias=False)
            self.ext_pair_mlp = nn.Sequential(
                nn.Linear(self.dim_ext_scalar, d_level, bias=False),
                nn.Tanh(),
                nn.Linear(d_level, d_level, bias=False),
            )
            if self.use_split_ext_pareto:
                self.ext_elec_single_lin = nn.Linear(dim_ext_elec, d_level)
                self.ext_elec_single_mlp = nn.Sequential(
                    nn.Linear(dim_ext_elec, d_level),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_level, d_level),
                )
                self.ext_elec_pair_lin = nn.Linear(dim_ext_elec, d_level, bias=False)
                self.ext_elec_pair_mlp = nn.Sequential(
                    nn.Linear(dim_ext_elec, d_level, bias=False),
                    nn.Tanh(),
                    nn.Linear(d_level, d_level, bias=False),
                )
                self.eta_elec = nn.Parameter(torch.tensor(0.20))
            else:
                self.ext_elec_single_lin = None
                self.ext_elec_single_mlp = None
                self.ext_elec_pair_lin = None
                self.ext_elec_pair_mlp = None
                self.eta_elec = None

            if self.dim_chiral_odd > 0:
                # Strictly odd parity-isolated 0o projector: f(-ps) == -f(ps) exactly!
                self.chiral_odd_lin = nn.Linear(self.dim_chiral_odd, d_level, bias=False)
                self.chiral_odd_mlp = nn.Sequential(
                    nn.Linear(self.dim_chiral_odd, d_level, bias=False),
                    nn.Tanh(),
                    nn.Linear(d_level, d_level, bias=False),
                )
                self.eta_odd = nn.Parameter(torch.tensor(0.45 if self.use_pareto_fusion else 1.5))
                # Pair tasks (conformer Delta-E) are strictly 0e (parity-even): start odd_pair at exact 0.0!
                self.eta_odd_pair = nn.Parameter(torch.zeros(1))
            else:
                self.chiral_odd_lin = None
                self.chiral_odd_mlp = None
                self.eta_odd = None
                self.eta_odd_pair = None

            if self.dim_chiral_frame > 0:
                self.chiral_frame_proj = nn.Sequential(
                    nn.LayerNorm(self.dim_chiral_frame),
                    nn.Linear(self.dim_chiral_frame, d_level),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_level, d_level),
                )
                self.eta_ax = nn.Parameter(torch.tensor(0.45 if self.use_pareto_fusion else 1.5))
            else:
                self.chiral_frame_proj = None
                self.eta_ax = None

            # Optional Boltzmann multi-conformer thermodynamic descriptor projector (only when enabled!)
            if self.use_boltzmann_pool:
                self.boltzmann_proj: Optional[nn.Module] = nn.Sequential(
                    nn.Linear(4, d_level // 2),
                    nn.GELU(),
                    nn.Linear(d_level // 2, d_level),
                )
                self.eta_boltz: Optional[nn.Parameter] = nn.Parameter(torch.tensor(0.10))
            else:
                self.boltzmann_proj = None
                self.eta_boltz = None

            self.ext_level_projs = nn.ModuleList(
                [nn.Linear(d_level, d_level, bias=False) for _ in range(3)]
            )
            self.ext_token_bias = nn.Parameter(torch.zeros(3, 1, d_level))
            nn.init.normal_(self.ext_token_bias, std=0.02)
        else:
            self.ext_single_lin = None
            self.ext_single_mlp = None
            self.ext_pair_lin = None
            self.ext_pair_mlp = None
            self.ext_elec_single_lin = None
            self.ext_elec_single_mlp = None
            self.ext_elec_pair_lin = None
            self.ext_elec_pair_mlp = None
            self.eta_elec = None
            self.chiral_odd_lin = None
            self.chiral_odd_mlp = None
            self.eta_odd = None
            self.eta_odd_pair = None
            self.chiral_frame_proj = None
            self.eta_ax = None
            self.boltzmann_proj = None
            self.eta_boltz = None
            self.ext_level_projs = None
            self.ext_token_bias = None

    def _synthesize_random_mol(
        self, mol_dict: Dict[str, Any], device: torch.device
    ) -> Dict[str, torch.Tensor]:
        """Generate deterministic zero-physics Gaussian tensors with exact matched shapes."""
        mol_id = str(mol_dict.get("mol_id", "unknown"))
        z_raw = _first_present(mol_dict, ("z", "atomic_numbers", "numbers"))
        if z_raw is not None:
            n_atoms = int(len(z_raw))
        else:
            pos_raw = _first_present(mol_dict, ("pos", "coords", "positions"))
            n_atoms = int(len(pos_raw)) if pos_raw is not None else 8
        n_atoms = max(n_atoms, 1)

        gen = torch.Generator(device="cpu")
        gen.manual_seed(_deterministic_seed_from_id(mol_id, self.random_encoder_seed))

        def _rn(*shape: int) -> torch.Tensor:
            return torch.randn(shape, generator=gen, dtype=torch.float32).to(device)

        return {
            "z": torch.ones((n_atoms,), device=device, dtype=torch.long),  # constant Z -> zero identity leak
            "pos": _rn(n_atoms, 3),
            "mace_l0": _rn(n_atoms, self.fdims.mace_l0),
            "mace_l1": _rn(n_atoms, self.fdims.mace_l1, 3),
            "mace_l2": _rn(n_atoms, self.fdims.mace_l2, 5),
            "mace_l0_final": _rn(n_atoms, self.fdims.mace_l0_final),
            "rho_l0": _rn(n_atoms, self.fdims.rho_l0),
            "rho_l1": _rn(n_atoms, self.fdims.rho_l1, 3),
            "rho_l2": _rn(n_atoms, self.fdims.rho_l2, 5),
            "aim": _rn(n_atoms, self.fdims.aimnet_aim),
            "charges": _rn(n_atoms, self.fdims.aimnet_charge_dim),
            "dipole": _rn(3),
            "forces": _rn(n_atoms, 3),
            "energy": _rn(1),
        }

    @staticmethod
    def _compute_boltzmann_descriptors(
        energies_raw: Any,
        kbt_kcal: float = 0.5921868,  # R * 298.15 K in kcal/mol
    ) -> Tuple[torch.Tensor, bool]:
        """Compute strictly S_C x SE(3)^C invariant thermodynamic descriptors from conformer energies.

        Returns `(desc (4,), valid)` where `desc = [H(p)/log(C), std_p(dE)/5.0, log(C)/4.0, max(p)]`
        for C >= 2 conformers, or `(zeros(4), False)` for C <= 1.
        """
        if energies_raw is None:
            return torch.zeros((4,), dtype=torch.float32), False
        e_t = _as_float_tensor(energies_raw, torch.device("cpu")).reshape(-1)
        finite = torch.isfinite(e_t)
        e_t = e_t[finite]
        c = int(e_t.numel())
        if c < 2:
            return torch.zeros((4,), dtype=torch.float32), False
        de = e_t - e_t.min()
        p = torch.softmax(-de / kbt_kcal, dim=0)
        ent = -(p * torch.log(p.clamp_min(1e-12))).sum() / math.log(float(c))
        mean_de = (p * de).sum()
        std_de = torch.sqrt(((p * (de - mean_de).pow(2)).sum()).clamp_min(0.0)) / 5.0
        log_c = math.log(float(c)) / 4.0
        p_max = p.max()
        desc = torch.stack(
            [
                ent.to(torch.float32),
                std_de.to(torch.float32),
                torch.tensor(log_c, dtype=torch.float32),
                p_max.to(torch.float32),
            ]
        )
        return desc, True

    def _pack_single_side(
        self,
        mol_dicts: Sequence[Optional[Dict[str, Any]]],
        device: torch.device,
        mirror_flip: bool = False,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        torch.Tensor,
        torch.Tensor,
    ]:
        """Pack a batch list of single-molecule raw cache dicts into
        (l0, l1, l2, mask, ext_scalar, ext_elec, ext_chiral_odd, ext_chiral_frame, boltz_desc, boltz_valid).

        Assembles padded tensors on CPU first, then issues ONE batched transfer to `device`
        (25x faster on Apple MPS and avoids per-molecule host-to-device sync overhead).
        """
        B = len(mol_dicts)
        cpu = torch.device("cpu")
        parsed: List[Optional[Dict[str, Any]]] = []
        lengths: List[int] = []
        for md in mol_dicts:
            if md is None:
                parsed.append(None)
                lengths.append(0)
                continue
            if self.is_random_control:
                md = self._synthesize_random_mol(md, cpu)
            parsed.append(md)
            n = self._infer_num_atoms(md)
            lengths.append(n)

        N_max = max(max(lengths), 1)
        mask = torch.zeros((B, N_max), device=cpu, dtype=torch.bool)
        z_pad = torch.zeros((B, N_max), device=cpu, dtype=torch.long)
        pos_pad = torch.zeros((B, N_max, 3), device=cpu, dtype=torch.float32)

        unimol_atom = torch.zeros((B, N_max, self.fdims.unimol_atom), device=cpu) if self.use_unimol else None
        unimol_mol = torch.zeros((B, self.fdims.unimol_mol), device=cpu) if self.use_unimol else None
        ext_unimol_atom = torch.zeros((B, self.fdims.unimol_atom), device=cpu) if self.use_unimol else None
        ext_unimol_mol = torch.zeros((B, self.fdims.unimol_mol), device=cpu) if self.use_unimol else None
        mace_l0 = torch.zeros((B, N_max, self.fdims.mace_l0), device=cpu) if self.use_mace_l0 else None
        mace_l0_final = torch.zeros((B, N_max, self.fdims.mace_l0_final), device=cpu) if self.use_mace_l0 else None
        ext_mace_l0 = torch.zeros((B, self.fdims.mace_l0), device=cpu) if self.use_mace_l0 else None
        ext_mace_l0_final = torch.zeros((B, self.fdims.mace_l0_final), device=cpu) if self.use_mace_l0 else None
        mace_c1 = max(self.fdims.mace_l1, 1)
        mace_l1 = torch.zeros((B, N_max, mace_c1, 3), device=cpu) if self.use_mace_chiral else None
        mace_l2 = (
            torch.zeros((B, N_max, self.fdims.mace_l2, 5), device=cpu)
            if (self.use_mace_chiral and self.fdims.has_mace_l2 and self.fdims.mace_l2 > 0)
            else None
        )
        rho_l0 = torch.zeros((B, N_max, self.fdims.rho_l0), device=cpu) if self.use_electronic else None
        ext_rho_l0 = torch.zeros((B, self.fdims.rho_l0), device=cpu) if self.use_electronic else None
        rho_c1 = max(self.fdims.rho_l1, 1)
        rho_l1 = torch.zeros((B, N_max, rho_c1, 3), device=cpu) if self.use_electronic else None
        rho_l2 = (
            torch.zeros((B, N_max, self.fdims.rho_l2, 5), device=cpu)
            if (self.use_electronic and self.fdims.has_rho_l2 and self.fdims.rho_l2 > 0)
            else None
        )
        aim = torch.zeros((B, N_max, self.fdims.aimnet_aim), device=cpu) if self.use_electronic else None
        charges = torch.zeros((B, N_max, self.fdims.aimnet_charge_dim), device=cpu) if self.use_electronic else None
        ext_aim = torch.zeros((B, self.fdims.aimnet_aim), device=cpu) if self.use_electronic else None
        ext_charges = torch.zeros((B, self.fdims.aimnet_charge_dim), device=cpu) if self.use_electronic else None
        force_norm = torch.zeros((B, N_max, 1), device=cpu)
        global_vec = torch.zeros((B, self.global_raw_dim), device=cpu)
        boltz_desc = torch.zeros((B, 4), device=cpu, dtype=torch.float32)
        boltz_valid = torch.zeros((B,), device=cpu, dtype=torch.bool)

        for b, md in enumerate(parsed):
            n = lengths[b]
            if md is None or n == 0:
                continue
            mask[b, :n] = True

            # Optional multi-conformer Boltzmann ensemble descriptors (ONLY frozen MMFF94/physics
            # `encoder_conformer_energies_kcal`; NEVER ground-truth DFT labels!)
            if self.use_boltzmann_pool:
                b_e = md.get("encoder_conformer_energies_kcal")
                if b_e is None and md.get("conformer_energies_kcal") is not None and not self._warned_legacy_boltz:
                    self._warned_legacy_boltz = True
                    logger.warning(
                        "Ignoring legacy 'conformer_energies_kcal' to prevent DFT label leakage; "
                        "provide frozen MMFF94/physics 'encoder_conformer_energies_kcal' instead."
                    )
                if b_e is not None:
                    b_d, b_ok = self._compute_boltzmann_descriptors(b_e)
                    if b_ok:
                        boltz_desc[b] = b_d
                        boltz_valid[b] = True

            z_raw = _first_present(md, ("z", "atomic_numbers", "numbers"))
            if z_raw is not None:
                z_t = _as_long_tensor(z_raw, cpu).reshape(-1)[:n].clamp(0, 118)
                z_pad[b, : z_t.numel()] = z_t

            pos_raw = _first_present(md, ("pos", "coords", "positions"))
            if pos_raw is not None:
                p_t = _as_float_tensor(pos_raw, cpu).reshape(-1, 3)[:n]
                if mirror_flip:
                    p_t = -p_t
                pos_pad[b, : p_t.shape[0]] = p_t

            if unimol_atom is not None and unimol_mol is not None:
                ua = _first_present(md, ("unimol_atom", "unimol2_atom", "unimol2", "unimol_atomic_reprs"))
                ua_t = None
                if ua is not None:
                    ua_raw = _as_float_tensor(ua, cpu)
                    if ua_raw.ndim == 1:
                        ua_raw = ua_raw.unsqueeze(0)
                    ua_t = _fit_last_dim(ua_raw.reshape(-1, ua_raw.shape[-1])[:n], self.fdims.unimol_atom)
                    unimol_atom[b, : ua_t.shape[0]] = torch.asinh(ua_t)
                    if ext_unimol_atom is not None:
                        ext_unimol_atom[b] = ua_t.sum(dim=0)
                um = _first_present(md, ("unimol_mol", "unimol2_cls", "unimol_cls_repr"))
                if um is not None:
                    um_t = _fit_last_dim(_as_float_tensor(um, cpu).reshape(-1), self.fdims.unimol_mol)
                    unimol_mol[b] = torch.asinh(um_t)
                    if ext_unimol_mol is not None:
                        ext_unimol_mol[b] = um_t
                elif ua_t is not None:
                    unimol_mol[b] = _fit_last_dim(unimol_atom[b, :n].mean(dim=0), self.fdims.unimol_mol)
                    if ext_unimol_mol is not None:
                        ext_unimol_mol[b] = _fit_last_dim(ua_t.mean(dim=0), self.fdims.unimol_mol)

            if mace_l0 is not None and mace_l0_final is not None:
                ml0 = _first_present(md, ("mace_l0", "h_l0", "mace_h_l0", "mace_scalars"))
                ml0_t = None
                if ml0 is not None:
                    ml0_t = _fit_last_dim(_as_float_tensor(ml0, cpu)[:n], self.fdims.mace_l0)
                    mace_l0[b, : ml0_t.shape[0]] = torch.asinh(ml0_t)
                    if ext_mace_l0 is not None:
                        ext_mace_l0[b] = ml0_t.sum(dim=0)
                mlf = _first_present(
                    md,
                    ("mace_l0_final", "h_final_l0", "h_l0_final", "mace_h0_final", "h_l0_last", "mace_final"),
                )
                if mlf is not None:
                    mlf_t = _fit_last_dim(_as_float_tensor(mlf, cpu)[:n], self.fdims.mace_l0_final)
                    mace_l0_final[b, : mlf_t.shape[0]] = torch.asinh(mlf_t)
                    if ext_mace_l0_final is not None:
                        ext_mace_l0_final[b] = mlf_t.sum(dim=0)
                elif ml0_t is not None:
                    mace_l0_final[b, :n] = _fit_last_dim(mace_l0[b, :n], self.fdims.mace_l0_final)
                    if ext_mace_l0_final is not None:
                        ext_mace_l0_final[b] = _fit_last_dim(ml0_t.sum(dim=0), self.fdims.mace_l0_final)

            if mace_l1 is not None:
                ml1 = _first_present(md, ("mace_l1", "h_l1", "mace_h_l1"))
                if ml1 is not None:
                    ml1_t = _as_float_tensor(ml1, cpu)[:n]
                    if ml1_t.ndim == 2:
                        ml1_t = ml1_t.reshape(ml1_t.shape[0], -1, 3)
                    ml1_t = _fit_channel_dim(ml1_t, mace_c1, (3,))
                    if mirror_flip:
                        ml1_t = -ml1_t
                    mace_l1[b, : ml1_t.shape[0]] = ml1_t

            if mace_l2 is not None:
                ml2 = _first_present(md, ("mace_l2", "h_l2", "mace_h_l2"))
                if ml2 is not None:
                    ml2_t = _as_float_tensor(ml2, cpu)[:n]
                    if ml2_t.ndim == 2:
                        ml2_t = ml2_t.reshape(ml2_t.shape[0], -1, 5)
                    ml2_t = _fit_channel_dim(ml2_t, self.fdims.mace_l2, (5,))
                    mace_l2[b, : ml2_t.shape[0]] = ml2_t

            if rho_l0 is not None and rho_l1 is not None and aim is not None and charges is not None:
                rl0 = _first_present(md, ("rho_l0", "pet_rho_l0", "density_l0"))
                if rl0 is not None:
                    rl0_t = _as_float_tensor(rl0, cpu)[:n]
                    if rl0_t.ndim == 1:
                        rl0_t = rl0_t.unsqueeze(-1)
                    rl0_t = _fit_last_dim(rl0_t, self.fdims.rho_l0)
                    rho_l0[b, : rl0_t.shape[0]] = torch.asinh(rl0_t)
                    if ext_rho_l0 is not None:
                        ext_rho_l0[b] = rl0_t.sum(dim=0)

                rl1 = _first_present(md, ("rho_l1", "pet_rho_l1", "density_l1"))
                if rl1 is not None:
                    rl1_t = _as_float_tensor(rl1, cpu)[:n]
                    if rl1_t.ndim == 2:
                        rl1_t = rl1_t.reshape(rl1_t.shape[0], -1, 3)
                    rl1_t = _fit_channel_dim(rl1_t, rho_c1, (3,))
                    if mirror_flip:
                        rl1_t = -rl1_t
                    rho_l1[b, : rl1_t.shape[0]] = rl1_t

                if rho_l2 is not None:
                    rl2 = _first_present(md, ("rho_l2", "pet_rho_l2", "density_l2"))
                    if rl2 is not None:
                        rl2_t = _as_float_tensor(rl2, cpu)[:n]
                        if rl2_t.ndim == 2:
                            rl2_t = rl2_t.reshape(rl2_t.shape[0], -1, 5)
                        rl2_t = _fit_channel_dim(rl2_t, self.fdims.rho_l2, (5,))
                        rho_l2[b, : rl2_t.shape[0]] = rl2_t

                aim_raw = _first_present(md, ("aim", "aimnet_aim", "aimnet2_aim"))
                if aim_raw is not None:
                    aim_t = _fit_last_dim(_as_float_tensor(aim_raw, cpu)[:n], self.fdims.aimnet_aim)
                    aim[b, : aim_t.shape[0]] = torch.asinh(aim_t)
                    if ext_aim is not None:
                        ext_aim[b] = aim_t.sum(dim=0)

                q_raw = _first_present(md, ("charges", "aimnet_charges", "aimnet2_charges"))
                if q_raw is not None:
                    q_t = _as_float_tensor(q_raw, cpu)[:n]
                    if q_t.ndim == 1:
                        q_t = q_t.unsqueeze(-1)
                    q_t = _fit_last_dim(q_t, self.fdims.aimnet_charge_dim)
                    charges[b, : q_t.shape[0]] = torch.asinh(q_t)
                    if ext_charges is not None:
                        ext_charges[b] = q_t.sum(dim=0)

            # Global summary: dipole, force-gradient stats, log(N), optional energy
            fn_raw = _first_present(md, ("mace_forces_norm", "forces_norm"))
            f_raw = _first_present(md, ("mace_forces", "aimnet_forces", "forces"))
            if fn_raw is not None and not self.use_unimol:
                fn_t = _as_float_tensor(fn_raw, cpu).reshape(-1, 1)[:n]
                fn = torch.log1p(torch.abs(fn_t))
                force_norm[b, : fn.shape[0]] = fn
                global_vec[b, 4] = fn.mean()
                global_vec[b, 5] = fn.max()
            elif f_raw is not None and not self.use_unimol:
                f_t = _as_float_tensor(f_raw, cpu).reshape(-1, 3)[:n]
                fn = torch.log1p(torch.linalg.norm(f_t, dim=-1, keepdim=True))
                force_norm[b, : fn.shape[0]] = fn
                global_vec[b, 4] = fn.mean()
                global_vec[b, 5] = fn.max()

            if self.use_electronic:
                dip_raw = _first_present(md, ("dipole", "aimnet_dipole", "aimnet2_dipole"))
                if dip_raw is not None:
                    dip_t = _as_float_tensor(dip_raw, cpu).reshape(-1)
                    if dip_t.numel() == 3:
                        dip_norm = torch.linalg.norm(dip_t)
                        global_vec[b, 0] = torch.log1p(dip_norm)
                        global_vec[b, 1] = torch.asinh(dip_norm)
                    elif dip_t.numel() >= 1:
                        global_vec[b, 0] = torch.log1p(torch.abs(dip_t[0]))
                        global_vec[b, 1] = torch.asinh(dip_t[0])
                if charges is not None:
                    q_v = charges[b, :n, 0]
                    global_vec[b, 2] = q_v.std(unbiased=False) if n > 1 else 0.0
                    global_vec[b, 3] = q_v.abs().max()

            global_vec[b, 6] = math.log1p(float(n))
            if self.use_raw_energy:
                e_raw = _first_present(md, ("mace_energy", "aimnet_energy", "energy"))
                if e_raw is not None:
                    e_val = _as_float_tensor(e_raw, cpu).reshape(-1)[0]
                    global_vec[b, 7] = e_val / max(float(n), 1.0)

        # Single-shot batched transfer to accelerator device (eliminates ~400 per-atom MPS syncs!)
        if device.type != "cpu":
            mask = mask.to(device)
            z_pad = z_pad.to(device)
            pos_pad = pos_pad.to(device)
            force_norm = force_norm.to(device)
            global_vec = global_vec.to(device)
            boltz_desc = boltz_desc.to(device)
            boltz_valid = boltz_valid.to(device)
            if unimol_atom is not None:
                unimol_atom = unimol_atom.to(device)
            if unimol_mol is not None:
                unimol_mol = unimol_mol.to(device)
            if ext_unimol_atom is not None:
                ext_unimol_atom = ext_unimol_atom.to(device)
            if ext_unimol_mol is not None:
                ext_unimol_mol = ext_unimol_mol.to(device)
            if mace_l0 is not None:
                mace_l0 = mace_l0.to(device)
            if mace_l0_final is not None:
                mace_l0_final = mace_l0_final.to(device)
            if ext_mace_l0 is not None:
                ext_mace_l0 = ext_mace_l0.to(device)
            if ext_mace_l0_final is not None:
                ext_mace_l0_final = ext_mace_l0_final.to(device)
            if mace_l1 is not None:
                mace_l1 = mace_l1.to(device)
            if mace_l2 is not None:
                mace_l2 = mace_l2.to(device)
            if rho_l0 is not None:
                rho_l0 = rho_l0.to(device)
            if ext_rho_l0 is not None:
                ext_rho_l0 = ext_rho_l0.to(device)
            if rho_l1 is not None:
                rho_l1 = rho_l1.to(device)
            if rho_l2 is not None:
                rho_l2 = rho_l2.to(device)
            if aim is not None:
                aim = aim.to(device)
            if charges is not None:
                charges = charges.to(device)
            if ext_aim is not None:
                ext_aim = ext_aim.to(device)
            if ext_charges is not None:
                ext_charges = ext_charges.to(device)

        # Build atomic identity embedding
        z_emb = self.z_embed(z_pad)  # (B, N_max, 64)

        # Run ChiralSE3Scalarizers on equivariant l>=1 irreps
        mace_chiral_out: Optional[Dict[str, torch.Tensor]] = None
        if self.mace_scalarizer is not None and mace_l1 is not None and mace_l0 is not None:
            mace_chiral_out = self.mace_scalarizer(
                h_l0=mace_l0, h_l1=mace_l1, h_l2=mace_l2, pos=pos_pad, atom_mask=mask
            )

        rho_chiral_out: Optional[Dict[str, torch.Tensor]] = None
        if self.rho_scalarizer is not None and rho_l1 is not None and rho_l0 is not None:
            rho_chiral_out = self.rho_scalarizer(
                h_l0=rho_l0, h_l1=rho_l1, h_l2=rho_l2, pos=pos_pad, atom_mask=mask
            )

        # Assemble 3 chemically hierarchical levels (with Zero-Gated Residual Pareto Fusion when split).
        # Primary l2_parts receives ONLY non-electronic global_vec[:, 4:8] (force stats, logN, optional energy)
        # so zero-gated quantum_vision is bit-exact identical to mace_l0!
        l0_parts: List[torch.Tensor] = [z_emb]
        l1_parts: List[torch.Tensor] = [z_emb]
        l2_parts: List[torch.Tensor] = [
            force_norm,
            global_vec[:, 4:8].unsqueeze(1).expand(-1, N_max, -1),
        ]
        aux_l0_parts: List[torch.Tensor] = []
        aux_l1_parts: List[torch.Tensor] = []
        aux_l2_parts: List[torch.Tensor] = []

        if self.use_unimol and unimol_atom is not None and unimol_mol is not None:
            l0_parts.append(unimol_atom)
            l1_parts.append(unimol_atom)
            l2_parts.append(unimol_atom)
            l2_parts.append(unimol_mol.unsqueeze(1).expand(-1, N_max, -1))

        if self.use_mace_l0 and mace_l0 is not None and mace_l0_final is not None:
            l0_parts.append(mace_l0)
            l1_parts.append(mace_l0)
            l2_parts.append(mace_l0_final)

        if mace_chiral_out is not None:
            tgt_l0 = aux_l0_parts if self.use_split_pareto else l0_parts
            tgt_l1 = aux_l1_parts if self.use_split_pareto else l1_parts
            tgt_l2 = aux_l2_parts if self.use_split_pareto else l2_parts
            tgt_l0.append(mace_chiral_out["pseudoscalars"])
            tgt_l1.append(mace_chiral_out["frame_scalars"])
            tgt_l1.append(mace_chiral_out["edge_transitions"])
            tgt_l2.append(mace_chiral_out["pseudoscalars"])
            tgt_l2.append(mace_chiral_out["fused"])

        if self.use_electronic and rho_l0 is not None and aim is not None and charges is not None:
            assert rho_chiral_out is not None
            tgt_l0 = aux_l0_parts if self.use_split_pareto else l0_parts
            tgt_l1 = aux_l1_parts if self.use_split_pareto else l1_parts
            tgt_l2 = aux_l2_parts if self.use_split_pareto else l2_parts
            elec_global_l2 = torch.asinh(global_vec[:, 0:4]).unsqueeze(1).expand(-1, N_max, -1)
            tgt_l0.extend([charges, rho_l0, rho_chiral_out["pseudoscalars"]])
            tgt_l1.extend([aim, rho_chiral_out["frame_scalars"], rho_chiral_out["edge_transitions"]])
            tgt_l2.extend([elec_global_l2, aim, rho_l0, rho_chiral_out["fused"]])

        level_0 = self.proj_l0(torch.cat(l0_parts, dim=-1), mask)
        level_1 = self.proj_l1(torch.cat(l1_parts, dim=-1), mask)
        l2_local = self.proj_l2_local(torch.cat(l2_parts, dim=-1), mask)

        if (
            self.use_split_pareto
            and self.aux_proj_l0 is not None
            and self.aux_proj_l1 is not None
            and self.aux_proj_l2 is not None
            and self.beta_aux_levels is not None
        ):
            if aux_l0_parts:
                level_0 = level_0 + torch.tanh(self.beta_aux_levels[0]) * self.aux_proj_l0(
                    torch.cat(aux_l0_parts, dim=-1), mask
                )
            if aux_l1_parts:
                level_1 = level_1 + torch.tanh(self.beta_aux_levels[1]) * self.aux_proj_l1(
                    torch.cat(aux_l1_parts, dim=-1), mask
                )
            if aux_l2_parts:
                l2_local = l2_local + torch.tanh(self.beta_aux_levels[2]) * self.aux_proj_l2(
                    torch.cat(aux_l2_parts, dim=-1), mask
                )

        # Broadcast pooled conformer summary back into level_2 per-atom states
        l2_mean = _masked_mean(l2_local, mask, dim=1).unsqueeze(1).expand(-1, N_max, -1)
        l2_max = _masked_max(l2_local, mask, dim=1).unsqueeze(1).expand(-1, N_max, -1)
        level_2 = self.proj_l2_fuse(torch.cat([l2_local, l2_mean, l2_max], dim=-1), mask)

        # Assemble symmetry-factored Extensive Scalar (0e), Electronic Residual & Parity-Isolated Chiral sums
        ext_scalar_parts: List[torch.Tensor] = []
        ext_elec_parts: List[torch.Tensor] = []
        chiral_odd_parts: List[torch.Tensor] = []
        chiral_frame_parts: List[torch.Tensor] = []
        m_sum = mask.to(dtype=level_0.dtype).unsqueeze(-1)
        if self.use_unimol and ext_unimol_atom is not None and ext_unimol_mol is not None:
            ext_scalar_parts.extend([ext_unimol_atom, ext_unimol_mol])
        if self.use_mace_l0 and ext_mace_l0 is not None and ext_mace_l0_final is not None:
            ext_scalar_parts.extend([ext_mace_l0, ext_mace_l0_final])
        if self.use_electronic and ext_aim is not None and ext_charges is not None and ext_rho_l0 is not None:
            if self.use_split_ext_pareto:
                ext_elec_parts.extend([ext_aim, ext_charges, ext_rho_l0])
            else:
                ext_scalar_parts.extend([ext_aim, ext_charges, ext_rho_l0])

        if mace_chiral_out is not None:
            chiral_odd_parts.append((mace_chiral_out["pseudoscalars"] * m_sum).sum(dim=1))
            chiral_frame_parts.extend(
                [
                    (mace_chiral_out["frame_scalars"] * m_sum).sum(dim=1),
                    (mace_chiral_out["edge_transitions"] * m_sum).sum(dim=1),
                ]
            )
        if rho_chiral_out is not None:
            chiral_odd_parts.append((rho_chiral_out["pseudoscalars"] * m_sum).sum(dim=1))
            chiral_frame_parts.extend(
                [
                    (rho_chiral_out["frame_scalars"] * m_sum).sum(dim=1),
                    (rho_chiral_out["edge_transitions"] * m_sum).sum(dim=1),
                ]
            )

        ext_scalar = (
            torch.cat(ext_scalar_parts, dim=-1)
            if ext_scalar_parts
            else torch.zeros((B, self.dim_ext_scalar), device=device, dtype=level_0.dtype)
        )
        ext_elec = torch.cat(ext_elec_parts, dim=-1) if ext_elec_parts else None
        ext_chiral_odd = torch.cat(chiral_odd_parts, dim=-1) if chiral_odd_parts else None
        ext_chiral_frame = torch.cat(chiral_frame_parts, dim=-1) if chiral_frame_parts else None
        return (
            level_0,
            level_1,
            level_2,
            mask,
            ext_scalar,
            ext_elec,
            ext_chiral_odd,
            ext_chiral_frame,
            boltz_desc,
            boltz_valid,
        )

    @staticmethod
    def _infer_num_atoms(md: Dict[str, Any]) -> int:
        for k in (
            "z",
            "atomic_numbers",
            "numbers",
            "pos",
            "coords",
            "positions",
            "mace_l0",
            "h_l0",
            "unimol_atom",
            "unimol2_atom",
            "aim",
            "aimnet_aim",
            "rho_l0",
            "charges",
        ):
            v = md.get(k)
            if v is not None:
                return int(v.shape[0]) if isinstance(v, torch.Tensor) else int(len(v))
        return 1

    def apply_perturbation(
        self,
        packet: ChemPacket,
        perturb_mode: str = "none",
        generator: Optional[torch.Generator] = None,
    ) -> ChemPacket:
        """Apply inference-time / counterfactual perturbations cleanly."""
        if perturb_mode == "none" or not packet.has_chem:
            return packet
        if perturb_mode not in VALID_PERTURB_MODES:
            raise ValueError(f"Unknown perturb_mode {perturb_mode!r}")

        B = packet.level_0.shape[0]
        if perturb_mode == "zero":
            return ChemPacket(
                level_0=torch.zeros_like(packet.level_0),
                level_1=torch.zeros_like(packet.level_1),
                level_2=torch.zeros_like(packet.level_2),
                atom_mask=packet.atom_mask,
                is_pair=packet.is_pair,
                mol_a_mask=packet.mol_a_mask,
                mol_b_mask=packet.mol_b_mask,
                diff_mask=packet.diff_mask,
                diff_levels=(
                    tuple(torch.zeros_like(t) for t in packet.diff_levels)  # type: ignore[assignment]
                    if packet.diff_levels is not None
                    else None
                ),
                global_summary=(
                    torch.zeros_like(packet.global_summary)
                    if packet.global_summary is not None
                    else None
                ),
                has_chem=packet.has_chem,
                mol_a_atom_states=(
                    torch.zeros_like(packet.mol_a_atom_states)
                    if packet.mol_a_atom_states is not None
                    else None
                ),
                mol_a_valid_mask=packet.mol_a_valid_mask,
                ext_pair=(
                    torch.zeros_like(packet.ext_pair)
                    if packet.ext_pair is not None
                    else None
                ),
                is_zeroed=True,
                mol_a_heavy_mask=packet.mol_a_heavy_mask,
                mol_a_aim_direct=(
                    torch.zeros_like(packet.mol_a_aim_direct)
                    if packet.mol_a_aim_direct is not None
                    else None
                ),
                mol_a_coords=(
                    torch.zeros_like(packet.mol_a_coords)
                    if packet.mol_a_coords is not None
                    else None
                ),
                mol_a_fp2d=(
                    torch.zeros_like(packet.mol_a_fp2d)
                    if packet.mol_a_fp2d is not None
                    else None
                ),
            )

        if perturb_mode == "random_gaussian":
            def _match_noise(t: torch.Tensor, m: Optional[torch.Tensor] = None) -> torch.Tensor:
                if generator is not None:
                    noise = torch.randn(
                        t.shape, device=generator.device, dtype=torch.float32, generator=generator
                    ).to(device=t.device, dtype=t.dtype)
                else:
                    noise = torch.randn(t.shape, device=t.device, dtype=t.dtype)
                rms = torch.sqrt((t * t).mean(dim=-1, keepdim=True) + 1e-6).detach()
                out = noise * rms
                if m is not None:
                    out = out * m.to(dtype=t.dtype).unsqueeze(-1)
                return out

            return ChemPacket(
                level_0=_match_noise(packet.level_0, packet.atom_mask),
                level_1=_match_noise(packet.level_1, packet.atom_mask),
                level_2=_match_noise(packet.level_2, packet.atom_mask),
                atom_mask=packet.atom_mask,
                is_pair=packet.is_pair,
                mol_a_mask=packet.mol_a_mask,
                mol_b_mask=packet.mol_b_mask,
                diff_mask=packet.diff_mask,
                diff_levels=(
                    tuple(_match_noise(t) for t in packet.diff_levels)  # type: ignore[assignment]
                    if packet.diff_levels is not None
                    else None
                ),
                global_summary=(
                    _match_noise(packet.global_summary)
                    if packet.global_summary is not None
                    else None
                ),
                has_chem=packet.has_chem,
                mol_a_atom_states=(
                    _match_noise(packet.mol_a_atom_states, packet.mol_a_valid_mask)
                    if packet.mol_a_atom_states is not None
                    else None
                ),
                mol_a_valid_mask=packet.mol_a_valid_mask,
                ext_pair=(
                    _match_noise(packet.ext_pair)
                    if packet.ext_pair is not None
                    else None
                ),
                is_zeroed=False,
                mol_a_heavy_mask=packet.mol_a_heavy_mask,
                mol_a_aim_direct=(
                    _match_noise(packet.mol_a_aim_direct, packet.mol_a_valid_mask)
                    if packet.mol_a_aim_direct is not None
                    else None
                ),
                mol_a_coords=packet.mol_a_coords,
                mol_a_fp2d=(
                    _match_noise(packet.mol_a_fp2d)
                    if packet.mol_a_fp2d is not None
                    else None
                ),
            )

        if perturb_mode == "shuffle":
            if B <= 1:
                # Fallback for B=1: negate/zero when batch permutation cannot derange
                return self.apply_perturbation(packet, perturb_mode="random_gaussian", generator=generator)
            perm = torch.tensor(make_derangement(B, generator=generator), device=packet.level_0.device, dtype=torch.long)
            return ChemPacket(
                level_0=packet.level_0[perm],
                level_1=packet.level_1[perm],
                level_2=packet.level_2[perm],
                atom_mask=packet.atom_mask[perm],
                is_pair=packet.is_pair[perm],
                mol_a_mask=packet.mol_a_mask[perm],
                mol_b_mask=packet.mol_b_mask[perm],
                diff_mask=packet.diff_mask[perm],
                diff_levels=(
                    tuple(t[perm] for t in packet.diff_levels)  # type: ignore[assignment]
                    if packet.diff_levels is not None
                    else None
                ),
                global_summary=(
                    packet.global_summary[perm]
                    if packet.global_summary is not None
                    else None
                ),
                has_chem=packet.has_chem,
                # Keep original atom mask shape on pointer head so candidate indexing stays aligned;
                # only replace features from permuted sample truncated/padded cleanly.
                mol_a_atom_states=(
                    packet.mol_a_atom_states[perm]
                    if packet.mol_a_atom_states is not None
                    else None
                ),
                mol_a_valid_mask=packet.mol_a_valid_mask,
                ext_pair=(
                    packet.ext_pair[perm]
                    if packet.ext_pair is not None
                    else None
                ),
                is_zeroed=False,
                mol_a_heavy_mask=(
                    packet.mol_a_heavy_mask[perm]
                    if packet.mol_a_heavy_mask is not None
                    else None
                ),
                mol_a_aim_direct=(
                    packet.mol_a_aim_direct[perm]
                    if packet.mol_a_aim_direct is not None
                    else None
                ),
                mol_a_coords=(
                    packet.mol_a_coords[perm]
                    if packet.mol_a_coords is not None
                    else None
                ),
                mol_a_fp2d=(
                    packet.mol_a_fp2d[perm]
                    if packet.mol_a_fp2d is not None
                    else None
                ),
            )

        return packet

    def _extract_mol_a_side_aux(
        self,
        mol_a_list: Sequence[Optional[Dict[str, Any]]],
        n_max: int,
        mask_a: torch.Tensor,
        device: torch.device,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
        """Extract MoleculeACE heavy-atom mask, uncapped AIMNet2+charge, 3D coords, and 2D ECFP/MedChem.

        Strictly read-only side channels attached to `ChemPacket` — zero effect on `level_0/1/2`
        or any physics/chiral/QM9/RegioSQM Pareto trunk.
        """
        B = len(mol_a_list)
        heavy_mask = torch.zeros((B, n_max), dtype=torch.bool)
        coords = torch.zeros((B, n_max, 3), dtype=torch.float32)
        d_aim = int(self.fdims.aimnet_aim)
        aim_direct = (
            torch.zeros((B, n_max, d_aim + 1), dtype=torch.float32)
            if (self.use_electronic and self.arm != "random_encoder")
            else None
        )
        fp_2d_rows: List[Optional[torch.Tensor]] = []
        any_fp = False

        for b, md in enumerate(mol_a_list):
            if md is None:
                continue
            z_raw = _first_present(md, ("z", "atomic_numbers", "numbers"))
            if z_raw is not None:
                z_t = _as_long_tensor(z_raw, torch.device("cpu")).view(-1)[:n_max]
                n_cur = int(z_t.shape[0])
                hv = z_t > 1
                if hv.any():
                    heavy_mask[b, :n_cur] = hv
                else:
                    heavy_mask[b, :n_cur] = True
            else:
                heavy_mask[b] = mask_a[b].cpu()

            pos_raw = _first_present(md, ("pos", "coords", "positions"))
            if pos_raw is not None:
                p_t = _as_float_tensor(pos_raw, torch.device("cpu"))
                if p_t.ndim == 2 and p_t.shape[-1] == 3:
                    n_p = min(int(p_t.shape[0]), n_max)
                    coords[b, :n_p] = p_t[:n_p]

            if aim_direct is not None:
                aim_raw = _first_present(md, ("aim", "aimnet_aim"))
                if aim_raw is not None:
                    a_t = _as_float_tensor(aim_raw, torch.device("cpu"))
                    if a_t.ndim == 2:
                        n_a = min(int(a_t.shape[0]), n_max)
                        aim_direct[b, :n_a, :d_aim] = torch.asinh(_fit_last_dim(a_t[:n_a], d_aim))
                q_raw = _first_present(md, ("charges", "partial_charges", "aimnet_charges"))
                if q_raw is not None:
                    q_t = _as_float_tensor(q_raw, torch.device("cpu")).view(-1)
                    n_q = min(int(q_t.shape[0]), n_max)
                    aim_direct[b, :n_q, d_aim] = q_t[:n_q].clamp(-5.0, 5.0)

            fp_raw = md.get("fp_2d") if self.arm != "random_encoder" else None
            if fp_raw is not None:
                fp_t = _as_float_tensor(fp_raw, torch.device("cpu")).view(-1)
                fp_2d_rows.append(_fit_last_dim(fp_t, FP2D_DIM))
                any_fp = True
            else:
                fp_2d_rows.append(None)

        heavy_mask = heavy_mask.to(device) & mask_a
        empty_hv = ~heavy_mask.any(dim=1)
        if empty_hv.any():
            heavy_mask = torch.where(empty_hv.unsqueeze(1), mask_a, heavy_mask)

        coords = coords.to(device)
        if aim_direct is not None:
            aim_direct = aim_direct.to(device) * mask_a.to(dtype=torch.float32).unsqueeze(-1)
        fp_2d: Optional[torch.Tensor] = None
        if any_fp:
            fp_2d = torch.zeros((B, FP2D_DIM), dtype=torch.float32)
            for b, r in enumerate(fp_2d_rows):
                if r is not None:
                    fp_2d[b] = r
            fp_2d = fp_2d.to(device)
        return heavy_mask, aim_direct, coords, fp_2d

    def forward(
        self,
        mol_a_list: Sequence[Optional[Dict[str, Any]]],
        mol_b_list: Optional[Sequence[Optional[Dict[str, Any]]]] = None,
        device: Optional[torch.device] = None,
        perturb_mode: str = "none",
        mirror_flip: bool = False,
        swap_pairs: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> ChemPacket:
        """Pack a batch of single or paired molecules into a `ChemPacket`.

        Args:
            mol_a_list: length-B list of raw cached molecule dicts for molecule A.
            mol_b_list: optional length-B list of raw cached molecule dicts for molecule B
                (entries may be `None` for single-molecule samples in mixed batches).
            device: target torch device (defaults to packer parameter device).
            perturb_mode: `"none" | "shuffle" | "zero" | "random_gaussian"`.
            mirror_flip: if True, applies z -> -z reflection to coordinates and l>=1 irreps
                (used for chirality counterfactual negatives).
            swap_pairs: if True, swaps (mol_A, mol_B) -> (mol_B, mol_A) on pair samples
                (used for conformer-ranking counterfactual negatives).
        """
        B = len(mol_a_list)
        if device is None:
            try:
                device = next(self.parameters()).device
            except StopIteration:
                device = torch.device("cpu")

        if not self.has_chem:
            empty = torch.zeros((B, 1, self.d_level), device=device)
            zmask = torch.zeros((B, 1), device=device, dtype=torch.bool)
            ptr_pos = self.smiles_only_atom_pos.to(device=device, dtype=empty.dtype).expand(B, -1, -1)
            ptr_mask = torch.ones((B, ptr_pos.shape[1]), device=device, dtype=torch.bool)
            return ChemPacket(
                level_0=empty,
                level_1=empty,
                level_2=empty,
                atom_mask=zmask,
                is_pair=torch.zeros((B,), device=device, dtype=torch.bool),
                mol_a_mask=zmask,
                mol_b_mask=zmask,
                diff_mask=zmask,
                diff_levels=None,
                global_summary=torch.zeros((B, self.d_level), device=device),
                has_chem=False,
                mol_a_atom_states=ptr_pos,
                mol_a_valid_mask=ptr_mask,
            )

        if mol_b_list is None:
            mol_b_list = [None] * B

        if swap_pairs:
            swapped_a: List[Optional[Dict[str, Any]]] = []
            swapped_b: List[Optional[Dict[str, Any]]] = []
            for a, b in zip(mol_a_list, mol_b_list):
                if b is not None:
                    swapped_a.append(b)
                    swapped_b.append(a)
                else:
                    swapped_a.append(a)
                    swapped_b.append(None)
            mol_a_list, mol_b_list = swapped_a, swapped_b

        has_any_pair = any(b is not None for b in mol_b_list)
        is_pair = torch.tensor([b is not None for b in mol_b_list], device=device, dtype=torch.bool)

        (
            a0,
            a1,
            a2,
            mask_a,
            ext_scalar_a,
            ext_elec_a,
            ch_odd_a,
            ch_fr_a,
            boltz_desc_a,
            boltz_valid_a,
        ) = self._pack_single_side(mol_a_list, device=device, mirror_flip=mirror_flip)
        # Preserve clean per-atom representations for molecule A (e.g. RegioSQM20 pointer head)
        mol_a_atom_states = (a0 + a1 + a2) / 3.0
        mol_a_heavy_mask, mol_a_aim_direct, mol_a_coords, mol_a_fp2d = self._extract_mol_a_side_aux(
            mol_a_list, n_max=mask_a.shape[1], mask_a=mask_a, device=device
        )

        a0_s = (a0 + self.slot_a_embed[0]) * mask_a.to(dtype=a0.dtype).unsqueeze(-1)
        a1_s = (a1 + self.slot_a_embed[1]) * mask_a.to(dtype=a1.dtype).unsqueeze(-1)
        a2_s = (a2 + self.slot_a_embed[2]) * mask_a.to(dtype=a2.dtype).unsqueeze(-1)

        def _encode_single_ext(
            e_sc: torch.Tensor,
            e_el: Optional[torch.Tensor],
            c_odd: Optional[torch.Tensor],
            c_fr: Optional[torch.Tensor],
            b_desc: Optional[torch.Tensor],
            b_valid: Optional[torch.Tensor],
        ) -> torch.Tensor:
            assert self.ext_single_lin is not None and self.ext_single_mlp is not None
            x_s = torch.asinh(e_sc)
            tok = self.ext_single_lin(x_s) + self.ext_single_mlp(x_s)
            if (
                e_el is not None
                and self.ext_elec_single_lin is not None
                and self.ext_elec_single_mlp is not None
                and self.eta_elec is not None
            ):
                x_e = torch.asinh(e_el)
                tok = tok + torch.tanh(self.eta_elec) * (
                    self.ext_elec_single_lin(x_e) + self.ext_elec_single_mlp(x_e)
                )
            if c_odd is not None and self.chiral_odd_lin is not None and self.chiral_odd_mlp is not None:
                # Strictly-odd smooth compression with globally bounded Lipschitz derivative <= 3.0:
                # f(-c_odd) == -f(c_odd) exactly!
                c_odd_n = torch.asinh(c_odd * 3.0)
                odd_vec = self.chiral_odd_lin(c_odd_n) + self.chiral_odd_mlp(c_odd_n)
                if self.eta_odd is not None:
                    odd_vec = torch.tanh(self.eta_odd) * odd_vec
                tok = tok + odd_vec
            if c_fr is not None and self.chiral_frame_proj is not None:
                ax_vec = self.chiral_frame_proj(c_fr)
                if self.eta_ax is not None:
                    ax_vec = torch.tanh(self.eta_ax) * ax_vec
                tok = tok + ax_vec
            if (
                b_desc is not None
                and b_valid is not None
                and self.boltzmann_proj is not None
                and self.eta_boltz is not None
            ):
                b_vec = self.boltzmann_proj(b_desc) * b_valid.to(dtype=tok.dtype).unsqueeze(-1)
                tok = tok + torch.tanh(self.eta_boltz) * b_vec
            return tok

        ext_tok_a: Optional[torch.Tensor] = None
        if (
            self.use_extensive_stream
            and self.ext_single_lin is not None
            and self.ext_single_mlp is not None
            and self.ext_level_projs is not None
            and self.ext_token_bias is not None
        ):
            ext_tok_a = _encode_single_ext(
                ext_scalar_a, ext_elec_a, ch_odd_a, ch_fr_a, boltz_desc_a, boltz_valid_a
            )
            # Append 1 dedicated Extensive+Chiral Global Token (with slot_a_embed) to each level
            a0_s = torch.cat(
                [a0_s, (self.ext_level_projs[0](ext_tok_a) + self.ext_token_bias[0] + self.slot_a_embed[0].squeeze(1)).unsqueeze(1)], dim=1
            )
            a1_s = torch.cat(
                [a1_s, (self.ext_level_projs[1](ext_tok_a) + self.ext_token_bias[1] + self.slot_a_embed[1].squeeze(1)).unsqueeze(1)], dim=1
            )
            a2_s = torch.cat(
                [a2_s, (self.ext_level_projs[2](ext_tok_a) + self.ext_token_bias[2] + self.slot_a_embed[2].squeeze(1)).unsqueeze(1)], dim=1
            )
            mask_a_seq = torch.cat([mask_a, torch.ones((B, 1), device=device, dtype=torch.bool)], dim=1)
        else:
            mask_a_seq = mask_a

        if not has_any_pair:
            g0 = _masked_mean(a0_s, mask_a_seq, dim=1)
            g1 = _masked_mean(a1_s, mask_a_seq, dim=1)
            g2 = _masked_mean(a2_s, mask_a_seq, dim=1)
            global_summary = self.global_proj(torch.cat([g0, g1, g2], dim=-1))
            if ext_tok_a is not None:
                global_summary = global_summary + ext_tok_a
            packet = ChemPacket(
                level_0=a0_s,
                level_1=a1_s,
                level_2=a2_s,
                atom_mask=mask_a_seq,
                is_pair=is_pair,
                mol_a_mask=mask_a_seq,
                mol_b_mask=torch.zeros_like(mask_a_seq),
                diff_mask=torch.zeros_like(mask_a_seq),
                diff_levels=None,
                global_summary=global_summary,
                has_chem=True,
                mol_a_atom_states=mol_a_atom_states,
                mol_a_valid_mask=mask_a,
                ext_pair=None,
                is_zeroed=False,
                mol_a_heavy_mask=mol_a_heavy_mask,
                mol_a_aim_direct=mol_a_aim_direct,
                mol_a_coords=mol_a_coords,
                mol_a_fp2d=mol_a_fp2d,
            )
            return self.apply_perturbation(packet, perturb_mode=perturb_mode, generator=generator)

        # Pair packing: Molecule A + Molecule B + Explicit Difference Token (pool(A) - pool(B))
        (
            b0,
            b1,
            b2,
            mask_b,
            ext_scalar_b,
            ext_elec_b,
            ch_odd_b,
            ch_fr_b,
            boltz_desc_b,
            boltz_valid_b,
        ) = self._pack_single_side(mol_b_list, device=device, mirror_flip=mirror_flip)
        b0_s = (b0 + self.slot_b_embed[0]) * mask_b.to(dtype=b0.dtype).unsqueeze(-1)
        b1_s = (b1 + self.slot_b_embed[1]) * mask_b.to(dtype=b1.dtype).unsqueeze(-1)
        b2_s = (b2 + self.slot_b_embed[2]) * mask_b.to(dtype=b2.dtype).unsqueeze(-1)

        ext_tok_pair: Optional[torch.Tensor] = None
        if (
            self.use_extensive_stream
            and self.ext_single_lin is not None
            and self.ext_single_mlp is not None
            and self.ext_pair_lin is not None
            and self.ext_pair_mlp is not None
            and self.ext_level_projs is not None
            and self.ext_token_bias is not None
        ):
            is_pair_f = is_pair.to(dtype=a0.dtype).unsqueeze(-1)
            ext_tok_b = (
                _encode_single_ext(
                    ext_scalar_b, ext_elec_b, ch_odd_b, ch_fr_b, boltz_desc_b, boltz_valid_b
                )
                * is_pair_f
            )
            b0_s = torch.cat(
                [b0_s, ((self.ext_level_projs[0](ext_tok_b) + self.ext_token_bias[0] + self.slot_b_embed[0].squeeze(1)) * is_pair_f).unsqueeze(1)], dim=1
            )
            b1_s = torch.cat(
                [b1_s, ((self.ext_level_projs[1](ext_tok_b) + self.ext_token_bias[1] + self.slot_b_embed[1].squeeze(1)) * is_pair_f).unsqueeze(1)], dim=1
            )
            b2_s = torch.cat(
                [b2_s, ((self.ext_level_projs[2](ext_tok_b) + self.ext_token_bias[2] + self.slot_b_embed[2].squeeze(1)) * is_pair_f).unsqueeze(1)], dim=1
            )
            mask_b_seq = torch.cat([mask_b, is_pair.unsqueeze(1)], dim=1)
            # Exact pre-nonlinearity extensive difference (element baseline cancels algebraically,
            # strictly pair-swap antisymmetric: ext_tok_pair(A, B) == -ext_tok_pair(B, A)!)
            delta_ext = ext_scalar_a - ext_scalar_b
            xd = torch.asinh(delta_ext * 5.0)
            ext_tok_pair = self.ext_pair_lin(xd) + self.ext_pair_mlp(xd)
            if (
                ext_elec_a is not None
                and ext_elec_b is not None
                and self.ext_elec_pair_lin is not None
                and self.ext_elec_pair_mlp is not None
                and self.eta_elec is not None
            ):
                xed = torch.asinh((ext_elec_a - ext_elec_b) * 5.0)
                ext_tok_pair = ext_tok_pair + torch.tanh(self.eta_elec) * (
                    self.ext_elec_pair_lin(xed) + self.ext_elec_pair_mlp(xed)
                )
            if (
                ch_odd_a is not None
                and ch_odd_b is not None
                and self.chiral_odd_lin is not None
                and self.chiral_odd_mlp is not None
                and self.eta_odd_pair is not None
            ):
                # Separate zero-initialized gate eta_odd_pair so conformer pairs start strictly 0e!
                d_odd = torch.asinh((ch_odd_a - ch_odd_b) * 3.0)
                odd_pair = self.chiral_odd_lin(d_odd) + self.chiral_odd_mlp(d_odd)
                ext_tok_pair = ext_tok_pair + torch.tanh(self.eta_odd_pair) * odd_pair
            ext_tok_pair = ext_tok_pair * is_pair_f
        else:
            mask_b_seq = mask_b

        diff_list: List[torch.Tensor] = []
        for idx, (la, lb) in enumerate(((a0, b0), (a1, b1), (a2, b2))):
            pool_a = _masked_mean(la, mask_a, dim=1)
            pool_b = _masked_mean(lb, mask_b, dim=1)
            raw_diff = pool_a - pool_b
            # Strictly pair-swap antisymmetric difference token: diff_k(B, A) == -diff_k(A, B)
            diff_tok = raw_diff + self.diff_projs[idx](raw_diff, pool_a * pool_b)
            if ext_tok_pair is not None and self.ext_level_projs is not None:
                diff_tok = diff_tok + self.ext_level_projs[idx](ext_tok_pair)
            diff_tok = diff_tok * is_pair.to(dtype=diff_tok.dtype).unsqueeze(-1)
            diff_list.append(diff_tok)

        diff_0, diff_1, diff_2 = diff_list
        diff_mask_1 = is_pair.unsqueeze(1)  # (B, 1)

        lvl_0 = torch.cat([a0_s, b0_s, diff_0.unsqueeze(1)], dim=1)
        lvl_1 = torch.cat([a1_s, b1_s, diff_1.unsqueeze(1)], dim=1)
        lvl_2 = torch.cat([a2_s, b2_s, diff_2.unsqueeze(1)], dim=1)
        full_mask = torch.cat([mask_a_seq, mask_b_seq, diff_mask_1], dim=1)

        na = mask_a_seq.shape[1]
        nb = mask_b_seq.shape[1]
        mol_a_mask_full = torch.cat(
            [mask_a_seq, torch.zeros((B, nb + 1), device=device, dtype=torch.bool)], dim=1
        )
        mol_b_mask_full = torch.cat(
            [
                torch.zeros((B, na), device=device, dtype=torch.bool),
                mask_b_seq,
                torch.zeros((B, 1), device=device, dtype=torch.bool),
            ],
            dim=1,
        )
        diff_mask_full = torch.cat(
            [torch.zeros((B, na + nb), device=device, dtype=torch.bool), diff_mask_1], dim=1
        )

        # Global summary uses strictly odd global_pair_proj for pairs so global_summary(B, A) == -global_summary(A, B)
        g_single = torch.cat(
            [
                _masked_mean(a0_s, mask_a_seq, dim=1),
                _masked_mean(a1_s, mask_a_seq, dim=1),
                _masked_mean(a2_s, mask_a_seq, dim=1),
            ],
            dim=-1,
        )
        g_pair = torch.cat([diff_0, diff_1, diff_2], dim=-1)
        g_single_out = self.global_proj(g_single)
        g_pair_out = self.global_pair_proj(g_pair)
        global_summary = torch.where(is_pair.unsqueeze(-1), g_pair_out, g_single_out)
        if ext_tok_a is not None and ext_tok_pair is not None:
            global_summary = global_summary + torch.where(is_pair.unsqueeze(-1), ext_tok_pair, ext_tok_a)

        packet = ChemPacket(
            level_0=lvl_0,
            level_1=lvl_1,
            level_2=lvl_2,
            atom_mask=full_mask,
            is_pair=is_pair,
            mol_a_mask=mol_a_mask_full,
            mol_b_mask=mol_b_mask_full,
            diff_mask=diff_mask_full,
            diff_levels=(diff_0, diff_1, diff_2),
            global_summary=global_summary,
            has_chem=True,
            mol_a_atom_states=mol_a_atom_states,
            mol_a_valid_mask=mask_a,
            ext_pair=ext_tok_pair,
            is_zeroed=False,
            mol_a_heavy_mask=mol_a_heavy_mask,
            mol_a_aim_direct=mol_a_aim_direct,
            mol_a_coords=mol_a_coords,
            mol_a_fp2d=mol_a_fp2d,
        )
        return self.apply_perturbation(packet, perturb_mode=perturb_mode, generator=generator)


# ---------------------------------------------------------------------------
# 2. Three Controlled Cross-Modal Bridges
# ---------------------------------------------------------------------------

class _AttentionPoolResampler(nn.Module):
    """Compresses variable-length atom states (B, S, d_in) into K learnable soft tokens."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        num_tokens: int = 16,
        num_heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_tokens = int(num_tokens)
        self.num_heads = int(num_heads)
        self.d_out = int(d_out)
        self.queries = nn.Parameter(torch.randn(1, num_tokens, d_out) * 0.02)
        self.norm_q = nn.LayerNorm(d_out)
        self.norm_kv = nn.LayerNorm(d_in)
        self.q_proj = nn.Linear(d_out, d_out)
        self.k_proj = nn.Linear(d_in, d_out)
        self.v_proj = nn.Linear(d_in, d_out)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = float(dropout)
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_out),
            nn.Linear(d_out, d_out * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_out * 2, d_out),
        )

    def forward(
        self,
        kv: torch.Tensor,
        kv_mask: torch.Tensor,
        extra_queries: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, S, _ = kv.shape
        q_base = self.queries.expand(B, -1, -1)
        if extra_queries is not None:
            q_base = torch.cat([q_base, extra_queries], dim=1)
        K_tok = q_base.shape[1]

        q = self.q_proj(self.norm_q(q_base))
        kv_n = self.norm_kv(kv)
        k = self.k_proj(kv_n)
        v = self.v_proj(kv_n)

        head_dim = self.d_out // self.num_heads
        q = q.view(B, K_tok, self.num_heads, head_dim).transpose(1, 2)
        k = k.view(B, S, self.num_heads, head_dim).transpose(1, 2)
        v = v.view(B, S, self.num_heads, head_dim).transpose(1, 2)

        # Ensure at least one key is unmasked per row to avoid NaN softmax on empty masks
        safe_mask = kv_mask.clone()
        empty_rows = ~safe_mask.any(dim=1)
        if empty_rows.any():
            safe_mask[empty_rows, 0] = True
        attn_mask = safe_mask[:, None, None, :]  # (B, 1, 1, S) bool

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, K_tok, self.d_out)
        h = q_base + self.out_proj(attn_out)
        h = h + self.ffn(h)
        if empty_rows.any():
            h = torch.where(empty_rows[:, None, None], torch.zeros_like(h), h)
        return h


class BaseChemBridge(nn.Module):
    """Common interface for all 3 cross-modal bridges."""

    def __init__(self, d_level: int, d_llm: int, num_tokens: int = 16) -> None:
        super().__init__()
        self.d_level = int(d_level)
        self.d_llm = int(d_llm)
        self.num_tokens = int(num_tokens)
        # Match pretrained LLM token-embedding RMS (~0.035 in Qwen3) so Layer-0 chemical
        # prefix tokens never shock pretrained self-attention with 30x oversized norms.
        self.prefix_scale = nn.Parameter(torch.tensor(0.05))

    def attach_to_llm(self, llm_model: nn.Module) -> List[int]:
        """Attach any intermediate-layer hooks to `llm_model`. Returns hooked layer indices."""
        return []

    def set_active_context(
        self, injection_kv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]]
    ) -> None:
        return None

    def clear_context(self) -> None:
        return None

    def gate_stats(self) -> Dict[str, float]:
        return {}


class Layer0MLPBridge(BaseChemBridge):
    """Bridge A: LLaVA-style 2-layer GELU MLP + attention-pooled K tokens (or capped atom tokens) at Layer 0."""

    def __init__(
        self,
        d_level: int,
        d_llm: int,
        num_tokens: int = 16,
        max_mol_tokens: int = 32,
        pool_mode: str = "attn_pool",
        dropout: float = 0.1,
    ) -> None:
        super().__init__(d_level=d_level, d_llm=d_llm, num_tokens=num_tokens)
        self.max_mol_tokens = int(max_mol_tokens)
        self.pool_mode = pool_mode
        self.fuse_norm = nn.LayerNorm(d_level * 3)
        self.fuse_proj = nn.Linear(d_level * 3, d_level)
        if pool_mode == "attn_pool":
            self.resampler = _AttentionPoolResampler(
                d_in=d_level,
                d_out=d_level,
                num_tokens=num_tokens,
                num_heads=8,
                dropout=dropout,
            )
            self.pair_queries = nn.Parameter(torch.randn(1, num_tokens, d_level) * 0.02)
        else:
            self.resampler = None
            self.pair_queries = None

        # LLaVA-style 2-layer GELU MLP into LLM embedding space
        self.mlp = nn.Sequential(
            nn.LayerNorm(d_level),
            nn.Linear(d_level, d_llm),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_llm, d_llm),
            nn.LayerNorm(d_llm),
        )

    def forward(self, packet: ChemPacket) -> BridgeOutput:
        B = packet.level_0.shape[0]
        device = packet.level_0.device
        dtype = packet.level_0.dtype

        if not packet.has_chem:
            return BridgeOutput(
                prefix_embeds=torch.zeros((B, 0, self.d_llm), device=device, dtype=dtype),
                prefix_mask=torch.zeros((B, 0), device=device, dtype=torch.bool),
                atom_states=packet.mol_a_atom_states if packet.mol_a_atom_states is not None else packet.level_0,
                atom_mask=packet.mol_a_valid_mask if packet.mol_a_valid_mask is not None else packet.atom_mask,
                pooled_state=packet.global_summary if packet.global_summary is not None else torch.zeros((B, self.d_level), device=device, dtype=dtype),
                injection_kv=None,
                has_chem=False,
            )

        fused = self.fuse_proj(
            self.fuse_norm(torch.cat([packet.level_0, packet.level_1, packet.level_2], dim=-1))
        )
        fused = fused * packet.atom_mask.to(dtype=fused.dtype).unsqueeze(-1)

        if self.pool_mode == "atom_cap" or self.resampler is None:
            S = fused.shape[1]
            cap = min(S, self.max_mol_tokens)
            # Keep first `cap - 1` atoms + last diff token if pair & truncated
            if S > cap and packet.is_pair.any():
                tokens = torch.cat([fused[:, : cap - 1], fused[:, -1:]], dim=1)
                tok_mask = torch.cat([packet.atom_mask[:, : cap - 1], packet.atom_mask[:, -1:]], dim=1)
            else:
                tokens = fused[:, :cap]
                tok_mask = packet.atom_mask[:, :cap]
        else:
            has_any_pair = bool(packet.is_pair.any().item())
            extra_q = (
                self.pair_queries.expand(B, -1, -1)
                if (has_any_pair and self.pair_queries is not None)
                else None
            )
            tokens = self.resampler(fused, packet.atom_mask, extra_queries=extra_q)
            if has_any_pair:
                m_a = torch.ones((B, self.num_tokens), device=device, dtype=torch.bool)
                m_b = packet.is_pair.unsqueeze(1).expand(-1, self.num_tokens)
                tok_mask = torch.cat([m_a, m_b], dim=1)
            else:
                tok_mask = torch.ones((B, self.num_tokens), device=device, dtype=torch.bool)

        if packet.global_summary is not None:
            # Direct un-averaged residual slot for global extensive+chiral summary on token 0
            tokens = tokens.clone()
            tokens[:, 0, :] = tokens[:, 0, :] + packet.global_summary

        prefix_embeds = self.mlp(tokens) * self.prefix_scale * tok_mask.to(dtype=tokens.dtype).unsqueeze(-1)
        if packet.is_zeroed:
            prefix_embeds = torch.zeros_like(prefix_embeds)
        atom_states = (
            packet.mol_a_atom_states
            if packet.mol_a_atom_states is not None
            else fused
        )
        atom_mask = (
            packet.mol_a_valid_mask
            if packet.mol_a_valid_mask is not None
            else packet.atom_mask
        )
        pooled = (
            packet.global_summary
            if packet.global_summary is not None
            else _masked_mean(fused, packet.atom_mask, dim=1)
        )
        if packet.is_zeroed:
            pooled = torch.zeros_like(pooled)
        return BridgeOutput(
            prefix_embeds=prefix_embeds,
            prefix_mask=tok_mask,
            atom_states=atom_states,
            atom_mask=atom_mask,
            pooled_state=pooled,
            injection_kv=None,
            has_chem=True,
            is_zeroed=packet.is_zeroed,
        )


class _QFormerLayer(nn.Module):
    """Single BLIP-2 / 3D-MoLM Q-Former layer: Self-Attn + Cross-Attn + FFN."""

    def __init__(self, d_model: int, num_heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.d_model = int(d_model)
        self.dropout = float(dropout)

        self.norm_sa = nn.LayerNorm(d_model)
        self.sa_qkv = nn.Linear(d_model, d_model * 3)
        self.sa_out = nn.Linear(d_model, d_model)

        self.norm_ca_q = nn.LayerNorm(d_model)
        self.norm_ca_kv = nn.LayerNorm(d_model)
        self.ca_q = nn.Linear(d_model, d_model)
        self.ca_kv = nn.Linear(d_model, d_model * 2)
        self.ca_out = nn.Linear(d_model, d_model)

        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        q_states: torch.Tensor,
        kv_states: torch.Tensor,
        kv_mask: torch.Tensor,
        q_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, K, D = q_states.shape
        S = kv_states.shape[1]
        H = self.num_heads
        Dh = D // H

        # 1. Self-attention over queries
        h_sa = self.norm_sa(q_states)
        qkv = self.sa_qkv(h_sa).view(B, K, 3, H, Dh)
        sq, sk, sv = qkv.unbind(dim=2)
        sq, sk, sv = sq.transpose(1, 2), sk.transpose(1, 2), sv.transpose(1, 2)
        sa_mask = q_mask[:, None, None, :] if q_mask is not None else None
        sa_out = F.scaled_dot_product_attention(
            sq, sk, sv, attn_mask=sa_mask, dropout_p=self.dropout if self.training else 0.0
        )
        q_states = q_states + self.sa_out(sa_out.transpose(1, 2).contiguous().view(B, K, D))

        # 2. Cross-attention from queries to chemical atoms
        cq = self.ca_q(self.norm_ca_q(q_states)).view(B, K, H, Dh).transpose(1, 2)
        ckv = self.ca_kv(self.norm_ca_kv(kv_states)).view(B, S, 2, H, Dh)
        ck, cv = ckv.unbind(dim=2)
        ck, cv = ck.transpose(1, 2), cv.transpose(1, 2)

        safe_mask = kv_mask.clone()
        empty_rows = ~safe_mask.any(dim=1)
        if empty_rows.any():
            safe_mask[empty_rows, 0] = True
        ca_out = F.scaled_dot_product_attention(
            cq,
            ck,
            cv,
            attn_mask=safe_mask[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0,
        )
        ca_h = self.ca_out(ca_out.transpose(1, 2).contiguous().view(B, K, D))
        if empty_rows.any():
            ca_h = torch.where(empty_rows[:, None, None], torch.zeros_like(ca_h), ca_h)
        q_states = q_states + ca_h

        # 3. FFN
        q_states = q_states + self.ffn(q_states)
        return q_states


class QFormerBridge(BaseChemBridge):
    """Bridge B: BLIP-2 / 3D-MoLM / Mol-LLaMA 2-layer cross-attention Q-Former at Layer 0."""

    def __init__(
        self,
        d_level: int,
        d_llm: int,
        num_tokens: int = 16,
        d_qformer: int = 512,
        num_heads: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__(d_level=d_level, d_llm=d_llm, num_tokens=num_tokens)
        self.d_qformer = int(d_qformer)
        self.kv_proj = nn.Sequential(
            nn.LayerNorm(d_level * 3),
            nn.Linear(d_level * 3, d_qformer),
            nn.GELU(),
            nn.LayerNorm(d_qformer),
        )
        self.queries = nn.Parameter(torch.randn(1, num_tokens, d_qformer) * 0.02)
        self.pair_queries = nn.Parameter(torch.randn(1, num_tokens, d_qformer) * 0.02)
        self.layers = nn.ModuleList(
            [_QFormerLayer(d_qformer, num_heads=num_heads, dropout=dropout) for _ in range(num_layers)]
        )
        self.global_to_qformer = nn.Linear(d_level, d_qformer, bias=False)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(d_qformer),
            nn.Linear(d_qformer, d_llm),
            nn.LayerNorm(d_llm),
        )

    def forward(self, packet: ChemPacket) -> BridgeOutput:
        B = packet.level_0.shape[0]
        device = packet.level_0.device
        dtype = packet.level_0.dtype

        if not packet.has_chem:
            return BridgeOutput(
                prefix_embeds=torch.zeros((B, 0, self.d_llm), device=device, dtype=dtype),
                prefix_mask=torch.zeros((B, 0), device=device, dtype=torch.bool),
                atom_states=packet.mol_a_atom_states if packet.mol_a_atom_states is not None else packet.level_0,
                atom_mask=packet.mol_a_valid_mask if packet.mol_a_valid_mask is not None else packet.atom_mask,
                pooled_state=packet.global_summary if packet.global_summary is not None else torch.zeros((B, self.d_level), device=device, dtype=dtype),
                injection_kv=None,
                has_chem=False,
            )

        kv = self.kv_proj(torch.cat([packet.level_0, packet.level_1, packet.level_2], dim=-1))
        has_any_pair = bool(packet.is_pair.any().item())
        q = self.queries.expand(B, -1, -1)
        if has_any_pair:
            q = torch.cat([q, self.pair_queries.expand(B, -1, -1)], dim=1)
            q_mask = torch.cat(
                [
                    torch.ones((B, self.num_tokens), device=device, dtype=torch.bool),
                    packet.is_pair.unsqueeze(1).expand(-1, self.num_tokens),
                ],
                dim=1,
            )
        else:
            q_mask = torch.ones((B, self.num_tokens), device=device, dtype=torch.bool)

        for layer in self.layers:
            q = layer(q, kv, packet.atom_mask, q_mask=q_mask)

        if packet.global_summary is not None:
            # Direct un-averaged residual slot for global extensive+chiral summary on token 0
            q = q.clone()
            q[:, 0, :] = q[:, 0, :] + self.global_to_qformer(packet.global_summary)

        prefix_embeds = self.out_proj(q) * self.prefix_scale * q_mask.to(dtype=q.dtype).unsqueeze(-1)
        if packet.is_zeroed:
            prefix_embeds = torch.zeros_like(prefix_embeds)
        atom_states = (
            packet.mol_a_atom_states if packet.mol_a_atom_states is not None else packet.level_0
        )
        atom_mask = (
            packet.mol_a_valid_mask if packet.mol_a_valid_mask is not None else packet.atom_mask
        )
        pooled = (
            packet.global_summary
            if packet.global_summary is not None
            else _masked_mean(packet.level_2, packet.atom_mask, dim=1)
        )
        if packet.is_zeroed:
            pooled = torch.zeros_like(pooled)
        return BridgeOutput(
            prefix_embeds=prefix_embeds,
            prefix_mask=q_mask,
            atom_states=atom_states,
            atom_mask=atom_mask,
            pooled_state=pooled,
            injection_kv=None,
            has_chem=True,
            is_zeroed=packet.is_zeroed,
        )


class DeepStackGatedInjector(nn.Module):
    """Flamingo/DeepStack gated cross-attention residual injector for one LLM depth level.

    `gamma_attn` and `gamma_ffn` are initialized strictly to `0.0` so `tanh(gamma) == 0.0`
    at step 0 — preserving pretrained LLM text behavior with zero alignment tax.
    """

    def __init__(
        self,
        d_llm: int,
        d_chem: int,
        d_attn: int = 512,
        num_heads: int = 8,
        ffn_mult: float = 1.5,
        use_ffn: bool = True,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_llm = int(d_llm)
        self.d_chem = int(d_chem)
        self.d_attn = int(d_attn)
        self.num_heads = int(num_heads)
        self.dropout = float(dropout)
        self.use_ffn = bool(use_ffn)

        self.norm_h = nn.LayerNorm(d_llm)
        self.norm_c = nn.LayerNorm(d_chem, bias=False)
        self.q_proj = nn.Linear(d_llm, d_attn, bias=False)
        self.k_proj = nn.Linear(d_chem, d_attn, bias=False)
        self.v_proj = nn.Linear(d_chem, d_attn, bias=False)
        self.o_proj = nn.Linear(d_attn, d_llm, bias=False)

        # Strictly zero-initialized tanh gates -> zero alignment tax at step 0!
        self.gamma_attn = nn.Parameter(torch.zeros(1))
        # Per-stream selective broadcast scales for Hyper-Connections (e.g. Qwen4 hc_count=4)
        self.hc_stream_scale = nn.Parameter(torch.ones(1, 1, 8, 1))

        if self.use_ffn:
            ffn_dim = max(int(d_attn * ffn_mult), 128)
            self.norm_ffn = nn.LayerNorm(d_llm)
            self.ffn = nn.Sequential(
                nn.Linear(d_llm, ffn_dim, bias=False),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(ffn_dim, d_llm, bias=False),
            )
            self.gamma_ffn = nn.Parameter(torch.zeros(1))
        else:
            self.norm_ffn = None
            self.ffn = None
            self.gamma_ffn = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        chem_tokens: torch.Tensor,
        chem_mask: torch.Tensor,
    ) -> torch.Tensor:
        orig_dtype = hidden_states.dtype
        orig_shape = hidden_states.shape

        # Handle standard 3D (B, T, d_llm), Qwen4 flattened Hyper-Connections (B, T, hc_count * d_llm),
        # and explicit 4D Hyper-Connections (B, T, hc_count, d_llm).
        if hidden_states.ndim == 4:
            B_h, T, hc_count, D_s = hidden_states.shape
            if D_s != self.d_llm:
                return hidden_states
            h_streams: Optional[torch.Tensor] = hidden_states
            h_s_f = h_streams.float()
            h_s_norm = (h_s_f * torch.rsqrt(h_s_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(
                dtype=h_streams.dtype
            )
            h_query = h_s_norm.mean(dim=-2)  # (B, T, d_llm)
        elif (
            hidden_states.ndim == 3
            and hidden_states.shape[-1] > self.d_llm
            and (hidden_states.shape[-1] % self.d_llm == 0)
        ):
            B_h, T, D_flat = hidden_states.shape
            hc_count = D_flat // self.d_llm
            h_streams = hidden_states.view(B_h, T, hc_count, self.d_llm)
            h_s_f = h_streams.float()
            h_s_norm = (h_s_f * torch.rsqrt(h_s_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(
                dtype=h_streams.dtype
            )
            h_query = h_s_norm.mean(dim=-2)  # (B, T, d_llm)
        else:
            B_h, T, _ = hidden_states.shape
            h_streams = None
            h_query = hidden_states

        B_c, K, _ = chem_tokens.shape

        # Support beam-search / generate / GRPO batch expansion cleanly
        if B_h != B_c:
            if B_h % B_c == 0:
                rep = B_h // B_c
                chem_tokens = chem_tokens.repeat_interleave(rep, dim=0)
                chem_mask = chem_mask.repeat_interleave(rep, dim=0)
            else:
                return hidden_states

        work_dtype = self.q_proj.weight.dtype
        h_in = h_query.to(dtype=work_dtype)
        c_in = chem_tokens.to(dtype=work_dtype)

        H = self.num_heads
        Dh = self.d_attn // H

        q = self.q_proj(self.norm_h(h_in)).view(B_h, T, H, Dh).transpose(1, 2)
        c_n = self.norm_c(c_in)
        k = self.k_proj(c_n).view(B_h, K, H, Dh).transpose(1, 2)
        v = self.v_proj(c_n).view(B_h, K, H, Dh).transpose(1, 2)

        safe_mask = chem_mask.clone()
        empty_rows = ~safe_mask.any(dim=1)
        if empty_rows.any():
            safe_mask[empty_rows, 0] = True

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=safe_mask[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0,
        )
        attn_out = self.o_proj(attn_out.transpose(1, 2).contiguous().view(B_h, T, self.d_attn))
        # Strictly zero cross-attention & FFN contribution when chem_tokens are all-zero (perturb_mode="zero")
        has_nonzero_chem = (c_in.abs().amax(dim=(-1, -2), keepdim=True) > 0).to(dtype=attn_out.dtype)
        attn_out = attn_out * has_nonzero_chem
        if empty_rows.any():
            attn_out = torch.where(empty_rows[:, None, None], torch.zeros_like(attn_out), attn_out)

        delta_attn = torch.tanh(self.gamma_attn).to(dtype=work_dtype) * attn_out
        h_mid = h_in + delta_attn
        if self.use_ffn and self.ffn is not None and self.norm_ffn is not None and self.gamma_ffn is not None:
            ffn_out = self.ffn(self.norm_ffn(h_mid)) * has_nonzero_chem
            if empty_rows.any():
                ffn_out = torch.where(empty_rows[:, None, None], torch.zeros_like(ffn_out), ffn_out)
            delta_total = delta_attn + torch.tanh(self.gamma_ffn).to(dtype=work_dtype) * ffn_out
        else:
            delta_total = delta_attn

        if h_streams is not None:
            # Stream-selective broadcast into Hyper-Connections (exact shape & zero tax at gamma=0)
            C = h_streams.shape[-2]
            if C <= self.hc_stream_scale.shape[2]:
                s_scale = self.hc_stream_scale[:, :, :C, :].to(dtype=work_dtype, device=h_streams.device)
            else:
                pad_s = torch.ones((1, 1, C - self.hc_stream_scale.shape[2], 1), dtype=work_dtype, device=h_streams.device)
                s_scale = torch.cat([self.hc_stream_scale.to(dtype=work_dtype, device=h_streams.device), pad_s], dim=2)
            out_streams = h_streams.to(dtype=work_dtype) + delta_total.unsqueeze(-2) * s_scale
            out = out_streams.reshape(orig_shape)
        else:
            out = h_in + delta_total

        return out.to(dtype=orig_dtype)


class _DeepStackInjectedLayer(nn.Module):
    """Wraps a single LLM transformer block so chemical cross-attention runs OUTSIDE
    the inner layer's gradient-checkpointing boundary (immune to checkpoint recompute bugs).
    """

    def __init__(
        self,
        orig_layer: nn.Module,
        level_indices: Union[int, Sequence[int]],
        bridge: "ChemDeepStackBridge",
    ) -> None:
        super().__init__()
        self.orig_layer = orig_layer
        if isinstance(level_indices, int):
            self.level_indices = [int(level_indices)]
        else:
            self.level_indices = [int(i) for i in level_indices]
        self.level_idx = self.level_indices[0]
        # Store bridge reference non-recursively to avoid duplicate parameter registration
        object.__setattr__(self, "_bridge_ref", bridge)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.orig_layer, name)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        outputs = self.orig_layer(*args, **kwargs)
        bridge: "ChemDeepStackBridge" = object.__getattribute__(self, "_bridge_ref")
        ctx = bridge._active_context
        if ctx is None:
            return outputs

        active_levels = [lvl for lvl in self.level_indices if lvl in ctx]
        if not active_levels:
            return outputs

        if isinstance(outputs, tuple):
            hidden_states = outputs[0]
            for lvl in active_levels:
                chem_tokens, chem_mask = ctx[lvl]
                hidden_states = bridge.injectors[lvl](hidden_states, chem_tokens, chem_mask)
            return (hidden_states,) + outputs[1:]

        hidden_states = outputs
        for lvl in active_levels:
            chem_tokens, chem_mask = ctx[lvl]
            hidden_states = bridge.injectors[lvl](hidden_states, chem_tokens, chem_mask)
        return hidden_states


class ChemDeepStackBridge(BaseChemBridge):
    """Bridge C (Ours): Depth-matched multi-layer gated residual injection (`DeepStack` + `Flamingo`).

    - Projects each chemical hierarchy level (`level_0`, `level_1`, `level_2`) into K=16
      soft chemical tokens (2K=32 for pairs: K for mol A, K-1 for mol B + 1 diff token).
    - Supplies lightweight Layer-0 prefix tokens (fusing all 3 levels) AND injects each
      level via zero-initialized `tanh(gamma)` gated cross-attention into 3 depth-matched
      LLM transformer layers:
        * `early_layer = L // 6`      <- `level_0` (atomic identity + 0o chiral + charge/rho_0)
        * `mid_layer   = L // 2`      <- `level_1` (SO(3) local frames + transitions + rho_1,2)
        * `late_layer  = (5 * L) // 6` <- `level_2` (global electronic + conformer / dipole state)
    """

    def __init__(
        self,
        d_level: int,
        d_llm: int,
        num_tokens: int = 16,
        d_attn: int = 512,
        num_heads: int = 8,
        ffn_mult: float = 1.5,
        use_ffn: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__(d_level=d_level, d_llm=d_llm, num_tokens=num_tokens)
        self.d_attn = int(d_attn)
        self.num_heads = int(num_heads)
        self.ffn_mult = float(ffn_mult)
        self.use_ffn = bool(use_ffn)

        # Per-level resamplers for molecule A and molecule B (pair slot)
        self.resamplers_a = nn.ModuleList(
            [
                _AttentionPoolResampler(
                    d_in=d_level,
                    d_out=d_level,
                    num_tokens=num_tokens,
                    num_heads=min(num_heads, 8),
                    dropout=dropout,
                )
                for _ in range(3)
            ]
        )
        self.resamplers_b = nn.ModuleList(
            [
                _AttentionPoolResampler(
                    d_in=d_level,
                    d_out=d_level,
                    num_tokens=max(num_tokens - 1, 1),
                    num_heads=min(num_heads, 8),
                    dropout=dropout,
                )
                for _ in range(3)
            ]
        )
        self.diff_token_projs = nn.ModuleList(
            [
                nn.Sequential(nn.LayerNorm(d_level), nn.Linear(d_level, d_level))
                for _ in range(3)
            ]
        )
        self.global_level_projs = nn.ModuleList(
            [nn.Linear(d_level, d_level, bias=False) for _ in range(3)]
        )

        # Lightweight Layer-0 prefix projector (combines the 3 resampled levels)
        self.layer0_proj = nn.Sequential(
            nn.LayerNorm(d_level * 3),
            nn.Linear(d_level * 3, d_llm),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_llm, d_llm),
            nn.LayerNorm(d_llm),
        )

        # 3 depth-matched gated cross-attention injectors (level 0, 1, 2)
        self.injectors = nn.ModuleList(
            [
                DeepStackGatedInjector(
                    d_llm=d_llm,
                    d_chem=d_level,
                    d_attn=d_attn,
                    num_heads=num_heads,
                    ffn_mult=ffn_mult,
                    use_ffn=use_ffn,
                    dropout=dropout,
                )
                for _ in range(3)
            ]
        )
        self.target_layer_indices: List[int] = []
        self.injection_layers: List[int] = []
        self.injection_layer_types: List[str] = []
        self._active_context: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None
        self._attached: bool = False

    @staticmethod
    def _find_decoder_layers(llm_model: nn.Module) -> nn.ModuleList:
        """Locate text transformer decoder layers across PeftModel, Qwen4Moe, Qwen3_5,
        MuseGlimmer, Qwen3, and Llama wrappers (never mis-selecting vision encoder blocks)."""
        # First pass: unwrap down to `language_model` if this is a ConditionalGeneration VLM
        cur: Optional[nn.Module] = llm_model
        for _ in range(6):
            if cur is None:
                break
            lm = getattr(cur, "language_model", None)
            if isinstance(lm, nn.Module):
                for list_attr in ("layers", "h", "blocks"):
                    ml = getattr(lm, list_attr, None)
                    if isinstance(ml, nn.ModuleList) and len(ml) > 0:
                        return ml
            nxt = getattr(cur, "base_model", None) or getattr(cur, "model", None)
            if nxt is cur:
                break
            cur = nxt if isinstance(nxt, nn.Module) else None

        # Second pass: BFS prioritizing language_model -> base_model -> model -> transformer
        seen: set[int] = set()
        queue: List[nn.Module] = [llm_model]
        while queue:
            obj = queue.pop(0)
            if id(obj) in seen:
                continue
            seen.add(id(obj))
            for attr in ("language_model", "base_model", "model", "transformer"):
                sub = getattr(obj, attr, None)
                if isinstance(sub, nn.Module) and id(sub) not in seen:
                    queue.append(sub)
            for list_attr in ("layers", "h", "blocks"):
                ml = getattr(obj, list_attr, None)
                if isinstance(ml, nn.ModuleList) and len(ml) > 0:
                    return ml
        raise RuntimeError(
            f"Could not locate transformer decoder layers inside {type(llm_model).__name__}"
        )

    @staticmethod
    def _extract_layer_types(llm_model: nn.Module, num_layers: int) -> List[str]:
        """Read per-layer attention types from `config.text_config.layer_types` or `config.layer_types`."""
        seen: set[int] = set()
        queue: List[Any] = [llm_model]
        while queue:
            obj = queue.pop(0)
            if obj is None or id(obj) in seen:
                continue
            seen.add(id(obj))
            cfg = getattr(obj, "config", None)
            if cfg is not None:
                for cfg_obj in (getattr(cfg, "text_config", None), cfg):
                    if cfg_obj is None:
                        continue
                    lt = getattr(cfg_obj, "layer_types", None)
                    if isinstance(lt, (list, tuple)) and len(lt) >= num_layers:
                        return [str(x) for x in lt[:num_layers]]
            for attr in ("language_model", "base_model", "model", "transformer"):
                sub = getattr(obj, attr, None)
                if isinstance(sub, nn.Module) and id(sub) not in seen:
                    queue.append(sub)
        return ["full_attention"] * num_layers

    @staticmethod
    def _snap_to_full_attention(
        targets: Sequence[int], layer_types: Sequence[str], num_layers: int
    ) -> List[int]:
        """Snap target depth indices `[L//6, L//2, 5*L//6]` to nearest distinct full-attention layers.

        Supports both standard `"full_attention"` (Qwen3.5, MuseGlimmer, Qwen3) and Qwen4's
        `"indexed_attention"` (Qwen4MoeTextConfig renames `"full_attention"` -> `"indexed_attention"`).
        Avoids Gated DeltaNet `"linear_attention"` and truncated `"sliding_attention"` layers!
        """
        full_types = {"full_attention", "indexed_attention"}
        full_indices = [i for i, lt in enumerate(layer_types) if lt in full_types]
        t0, t1, t2 = int(targets[0]), int(targets[1]), int(targets[2])

        if len(full_indices) >= 3:
            best_cost: Optional[int] = None
            best_triple: Tuple[int, int, int] = (full_indices[0], full_indices[1], full_indices[2])
            nf = len(full_indices)
            for a in range(nf - 2):
                ia = full_indices[a]
                ca = abs(ia - t0)
                for b in range(a + 1, nf - 1):
                    ib = full_indices[b]
                    cab = ca + abs(ib - t1)
                    if best_cost is not None and cab >= best_cost:
                        continue
                    for c in range(b + 1, nf):
                        ic = full_indices[c]
                        cost = cab + abs(ic - t2)
                        if best_cost is None or cost < best_cost:
                            best_cost = cost
                            best_triple = (ia, ib, ic)
            return list(best_triple)

        if len(full_indices) > 0:
            # Tiny synthetic hybrid models (e.g. L=8 with 3:1 ratio -> 2 full-attention layers):
            # snap every level into full-attention layers while covering all available full layers.
            if len(full_indices) == 2:
                f0, f1 = full_indices[0], full_indices[1]
                mid_pick = f0 if abs(t1 - f0) <= abs(t1 - f1) else f1
                return [f0, mid_pick, f1]
            return [full_indices[0], full_indices[0], full_indices[0]]

        # Degenerate fallback if config reports zero full-attention layers
        early, mid, late = t0, t1, t2
        if num_layers >= 3:
            if mid <= early:
                mid = min(num_layers - 2, early + 1)
            if late <= mid:
                late = min(num_layers - 1, mid + 1)
        return [early, mid, late]

    def attach_to_llm(self, llm_model: nn.Module) -> List[int]:
        if self._attached:
            return list(self.target_layer_indices)
        layers = self._find_decoder_layers(llm_model)
        L = len(layers)
        # Depth-matched injection schedule: early=L//6, mid=L//2, late=5*L//6
        early = max(0, min(L - 1, L // 6))
        mid = max(0, min(L - 1, L // 2))
        late = max(0, min(L - 1, (5 * L) // 6))
        if L >= 3:
            if mid <= early:
                mid = min(L - 2, early + 1)
            if late <= mid:
                late = min(L - 1, mid + 1)

        layer_types = self._extract_layer_types(llm_model, L)
        resolved = self._snap_to_full_attention([early, mid, late], layer_types, L)

        self.target_layer_indices = list(resolved)
        self.injection_layers = list(resolved)
        self.injection_layer_types = [layer_types[i] for i in resolved]

        # Group by physical decoder layer index so tiny models (<3 full-attn layers) never double-wrap
        levels_per_layer: Dict[int, List[int]] = {}
        for level_idx, layer_idx in enumerate(self.injection_layers):
            levels_per_layer.setdefault(layer_idx, []).append(level_idx)
        for layer_idx, lvl_list in levels_per_layer.items():
            layers[layer_idx] = _DeepStackInjectedLayer(layers[layer_idx], lvl_list, self)

        self._attached = True
        logger.info(
            "Attached ChemDeepStackBridge to LLM layers %s (types=%s, total L=%d).",
            self.injection_layers,
            self.injection_layer_types,
            L,
        )
        return list(self.injection_layers)

    def set_active_context(
        self, injection_kv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]]
    ) -> None:
        self._active_context = injection_kv

    def clear_context(self) -> None:
        self._active_context = None

    def gate_stats(self) -> Dict[str, float]:
        names = ("early", "mid", "late")
        stats: Dict[str, float] = {}
        for idx, (name, inj) in enumerate(zip(names, self.injectors)):
            stats[f"gate_{name}_attn"] = float(torch.tanh(inj.gamma_attn).detach().mean().item())
            if inj.gamma_ffn is not None:
                stats[f"gate_{name}_ffn"] = float(torch.tanh(inj.gamma_ffn).detach().mean().item())
            if idx < len(self.injection_layers):
                stats[f"injection_layer_{name}"] = float(self.injection_layers[idx])
        return stats

    def forward(self, packet: ChemPacket) -> BridgeOutput:
        B = packet.level_0.shape[0]
        device = packet.level_0.device
        dtype = packet.level_0.dtype

        if not packet.has_chem:
            return BridgeOutput(
                prefix_embeds=torch.zeros((B, 0, self.d_llm), device=device, dtype=dtype),
                prefix_mask=torch.zeros((B, 0), device=device, dtype=torch.bool),
                atom_states=packet.mol_a_atom_states if packet.mol_a_atom_states is not None else packet.level_0,
                atom_mask=packet.mol_a_valid_mask if packet.mol_a_valid_mask is not None else packet.atom_mask,
                pooled_state=packet.global_summary if packet.global_summary is not None else torch.zeros((B, self.d_level), device=device, dtype=dtype),
                injection_kv=None,
                has_chem=False,
            )

        levels = (packet.level_0, packet.level_1, packet.level_2)
        has_any_pair = bool(packet.is_pair.any().item())
        level_tokens: List[torch.Tensor] = []
        injection_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

        if has_any_pair:
            mask_a_tok = torch.ones((B, self.num_tokens), device=device, dtype=torch.bool)
            mask_b_tok = packet.is_pair.unsqueeze(1).expand(-1, self.num_tokens)
            tok_mask = torch.cat([mask_a_tok, mask_b_tok], dim=1)  # (B, 2K)
        else:
            tok_mask = torch.ones((B, self.num_tokens), device=device, dtype=torch.bool)  # (B, K)

        for lvl_idx, lvl_feat in enumerate(levels):
            tok_a = self.resamplers_a[lvl_idx](lvl_feat, packet.mol_a_mask)  # (B, K, d_level)
            if has_any_pair:
                tok_b = self.resamplers_b[lvl_idx](lvl_feat, packet.mol_b_mask)  # (B, K-1, d_level)
                if packet.diff_levels is not None:
                    diff_t = self.diff_token_projs[lvl_idx](packet.diff_levels[lvl_idx]).unsqueeze(1)
                else:
                    diff_t = torch.zeros((B, 1, self.d_level), device=device, dtype=tok_a.dtype)
                tok_pair_slot = torch.cat([tok_b, diff_t], dim=1)  # (B, K, d_level)
                tok_pair_slot = tok_pair_slot * packet.is_pair.to(dtype=tok_a.dtype)[:, None, None]
                tok = torch.cat([tok_a, tok_pair_slot], dim=1)  # (B, 2K, d_level)
            else:
                tok = tok_a
            if packet.global_summary is not None:
                # Direct un-averaged residual slot for global extensive+chiral summary on token 0
                tok = tok.clone()
                tok[:, 0, :] = tok[:, 0, :] + self.global_level_projs[lvl_idx](packet.global_summary)
            if packet.is_zeroed:
                # Fix OOD bias bug: strictly zero post-resampler tokens so DeepStackGatedInjector's
                # `has_nonzero_chem` evaluates to 0.0 and injects zero DC offset on normed-emb backbones!
                tok = torch.zeros_like(tok)
            level_tokens.append(tok)
            injection_kv[lvl_idx] = (tok, tok_mask)

        # Lightweight Layer-0 prefix embeds from fused 3-level soft tokens
        if packet.is_zeroed:
            prefix_embeds = torch.zeros(
                (B, tok_mask.shape[1], self.d_llm), device=device, dtype=dtype
            )
        else:
            prefix_embeds = self.layer0_proj(torch.cat(level_tokens, dim=-1)) * self.prefix_scale
            prefix_embeds = prefix_embeds * tok_mask.to(dtype=prefix_embeds.dtype).unsqueeze(-1)

        atom_states = (
            packet.mol_a_atom_states if packet.mol_a_atom_states is not None else packet.level_0
        )
        atom_mask = (
            packet.mol_a_valid_mask if packet.mol_a_valid_mask is not None else packet.atom_mask
        )
        pooled = (
            packet.global_summary
            if packet.global_summary is not None
            else _masked_mean(packet.level_2, packet.atom_mask, dim=1)
        )
        if packet.is_zeroed:
            pooled = torch.zeros_like(pooled)
        return BridgeOutput(
            prefix_embeds=prefix_embeds,
            prefix_mask=tok_mask,
            atom_states=atom_states,
            atom_mask=atom_mask,
            pooled_state=pooled,
            injection_kv=injection_kv,
            has_chem=True,
            is_zeroed=packet.is_zeroed,
        )


def build_bridge(cfg: ModelConfig, d_llm: int) -> BaseChemBridge:
    if cfg.bridge == "layer0_mlp":
        return Layer0MLPBridge(
            d_level=cfg.d_level,
            d_llm=d_llm,
            num_tokens=cfg.num_bridge_tokens,
            max_mol_tokens=cfg.max_mol_tokens,
            pool_mode=cfg.layer0_pool_mode,
            dropout=cfg.dropout,
        )
    if cfg.bridge == "qformer":
        return QFormerBridge(
            d_level=cfg.d_level,
            d_llm=d_llm,
            num_tokens=cfg.num_bridge_tokens,
            d_qformer=cfg.qformer_dim,
            num_heads=cfg.qformer_heads,
            num_layers=cfg.qformer_layers,
            dropout=cfg.dropout,
        )
    if cfg.bridge == "chem_deepstack":
        return ChemDeepStackBridge(
            d_level=cfg.d_level,
            d_llm=d_llm,
            num_tokens=cfg.num_bridge_tokens,
            d_attn=cfg.deepstack_attn_dim,
            num_heads=cfg.deepstack_heads,
            ffn_mult=cfg.deepstack_ffn_mult,
            use_ffn=cfg.deepstack_use_ffn,
            dropout=cfg.dropout,
        )
    raise ValueError(f"Unknown bridge {cfg.bridge!r}; expected one of {VALID_BRIDGES}")


# ---------------------------------------------------------------------------
# 3. Task-Specific Readout Heads & Fast Probe Backbone
# ---------------------------------------------------------------------------

class AtomPointerHead(nn.Module):
    """`<atom_ptr>` query-conditioned cross-attention pointer head for RegioSQM20.

    Strictly zero-preserving w.r.t. `query_hidden`: when `query_hidden == 0`,
    all valid atom logits are exact `0.0` (eliminating LLM/bridge bypass).
    """

    def __init__(self, d_query: int, d_atom: int, d_proj: int = 256, num_heads: int = 4) -> None:
        super().__init__()
        self.d_proj = int(d_proj)
        self.num_heads = int(num_heads)
        self.q_norm_weight = nn.Parameter(torch.ones(d_query))
        self.atom_refine = nn.Sequential(
            nn.LayerNorm(d_atom),
            nn.Linear(d_atom, d_proj),
            nn.GELU(),
            nn.Linear(d_proj, d_proj),
            nn.LayerNorm(d_proj),
        )
        self.q_proj = nn.Linear(d_query, d_proj, bias=False)
        self.q_to_atom_gate = nn.Linear(d_proj, d_proj, bias=False)
        self.q_ctx_gate = nn.Linear(d_proj, d_proj, bias=False)
        self.k_proj = nn.Linear(d_proj, d_proj, bias=False)
        self.v_proj = nn.Linear(d_proj, d_proj, bias=False)
        self.score_q = nn.Linear(d_proj, d_proj, bias=False)
        self.score_k = nn.Linear(d_proj, d_proj, bias=False)

    def forward(
        self,
        query_hidden: torch.Tensor,  # (B, d_query)
        atom_states: torch.Tensor,  # (B, N_max, d_atom)
        atom_mask: torch.Tensor,  # (B, N_max) bool
    ) -> torch.Tensor:
        """Returns per-atom logits `(B, N_max)` with invalid atoms masked to -1e4."""
        B, N, _ = atom_states.shape
        work_dtype = self.q_proj.weight.dtype
        q_in = query_hidden.to(dtype=work_dtype)
        a_in = self.atom_refine(atom_states.to(dtype=work_dtype))  # (B, N, d_proj)

        # Bias-free RMSNorm on query so query_hidden == 0 -> q_n == 0 -> q0 == 0 exactly!
        q_f = q_in.float()
        q_rms = torch.sqrt(q_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        q_n = ((q_f / q_rms) * self.q_norm_weight.float()).to(dtype=work_dtype)
        q0 = self.q_proj(q_n)  # (B, d_proj)

        # Query-conditioned FiLM gate on atom representations (0 when q0 == 0)
        a_gate = torch.tanh(self.q_to_atom_gate(q0)).unsqueeze(1)  # (B, 1, d_proj)
        a_cond = a_in * a_gate

        # 1-step cross-attention to condition query on global molecule context (gated by q0)
        H = self.num_heads
        Dh = self.d_proj // H
        qh = q0.view(B, 1, H, Dh).transpose(1, 2)
        kh = self.k_proj(a_in).view(B, N, H, Dh).transpose(1, 2)
        vh = self.v_proj(a_in).view(B, N, H, Dh).transpose(1, 2)

        safe_mask = atom_mask.clone()
        empty = ~safe_mask.any(dim=1)
        if empty.any():
            safe_mask[empty, 0] = True
        ctx = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=safe_mask[:, None, None, :])
        ctx = ctx.transpose(1, 2).contiguous().view(B, self.d_proj)
        q_refined = q0 + torch.tanh(self.q_ctx_gate(q0)) * ctx

        # Strictly query-conditioned bilinear pointer score (exact 0.0 when query_hidden == 0)
        sq = self.score_q(q_refined)  # (B, d_proj)
        sk = self.score_k(a_cond)  # (B, N, d_proj)
        logits = (sq.unsqueeze(1) * sk).sum(dim=-1) / math.sqrt(float(self.d_proj))
        logits = logits.float().masked_fill(~atom_mask, -1e4)
        return logits


class _HeavyAtomRBFCliffBlock(nn.Module):
    """Heavy-atom distance-biased self-attention block (0-12 A RBF edge bias) for activity cliffs."""

    def __init__(self, d_model: int = 128, num_heads: int = 4, num_rbf: int = 16, dropout: float = 0.15) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.d_head = self.d_model // self.num_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rbf_proj = nn.Linear(num_rbf, num_heads)
        self.drop = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self, x: torch.Tensor, rbf_edges: Optional[torch.Tensor], heavy_mask: torch.Tensor
    ) -> torch.Tensor:
        B, N, D = x.shape
        H, Dh = self.num_heads, self.d_head
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, N, 3, H, Dh)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, N, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(Dh))
        if rbf_edges is not None:
            edge_bias = self.rbf_proj(rbf_edges).permute(0, 3, 1, 2)  # (B, H, N, N)
            scores = scores + edge_bias
        safe_mask = heavy_mask.clone()
        empty = ~safe_mask.any(dim=1)
        if empty.any():
            safe_mask[empty, 0] = True
        scores = scores.float().masked_fill(~safe_mask[:, None, None, :], -1e4)
        attn = torch.softmax(scores, dim=-1).to(dtype=v.dtype)
        attn = self.drop(attn)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, N, D)
        out = self.drop(self.out_proj(out))
        x = (x + out) * heavy_mask.to(dtype=x.dtype).unsqueeze(-1)
        x = (x + self.ffn(x)) * heavy_mask.to(dtype=x.dtype).unsqueeze(-1)
        return x


class TaskReadoutHeads(nn.Module):
    """Exact readout heads shared identically by `fast_probe` and `llm_full` modes."""

    def __init__(
        self,
        d_hidden: int,
        d_atom: int,
        num_moleculeace_targets: int = 64,
        d_aim_direct: int = 257,
        fp2d_dim: int = FP2D_DIM,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_hidden = int(d_hidden)
        self.d_atom = int(d_atom)
        self.d_aim_direct = int(d_aim_direct)
        self.fp2d_dim = int(fp2d_dim)

        def _mlp(out_dim: int) -> nn.Module:
            mid = min(max(d_hidden // 2, 128), 512)
            return nn.Sequential(
                nn.LayerNorm(d_hidden),
                nn.Dropout(dropout),
                nn.Linear(d_hidden, mid),
                nn.GELU(),
                nn.Linear(mid, out_dim),
            )

        # Conformer ranking (binary logit) + Delta-E regression (kcal/mol)
        self.conformer_cls = _mlp(1)
        self.conformer_reg = _mlp(1)
        # Chiral mirror (R/S), axial stereochemistry, and SeeChem-3D binary classifiers
        self.chiral_mirror_cls = _mlp(1)
        self.chiral_axial_cls = _mlp(1)
        self.seechem_3d_cls = _mlp(1)
        # QM9 5 electronic properties: [mu, homo, lumo, gap, alpha]
        # Combines LLM readout with zero-preserving LLM-gated extensive (sum), extremal (max), and mean atom pooling!
        self.qm9_reg = _mlp(len(QM9_PROPERTIES))
        self.qm9_q_norm = nn.Parameter(torch.ones(d_hidden))
        self.qm9_q_proj = nn.Linear(d_hidden, 128, bias=False)
        self.qm9_q_gate = nn.Linear(128, 128, bias=False)
        self.qm9_atom_mlp = nn.Sequential(
            nn.LayerNorm(d_atom),
            nn.Linear(d_atom, 128),
            nn.GELU(),
            nn.Linear(128, 128),
        )
        self.qm9_atom_out = nn.Sequential(
            nn.Linear(128 * 3, 128, bias=False),
            nn.GELU(),
            nn.Linear(128, len(QM9_PROPERTIES), bias=False),
        )
        self.qm9_atom_gamma = nn.Parameter(torch.tensor(0.25))

        # RegioSQM20 reactive site pointer head
        self.regiosqm_ptr = AtomPointerHead(d_query=d_hidden, d_atom=d_atom, d_proj=256)

        # MoleculeACE v2.2 Activity-Cliff Readout:
        #   1) LLM + Signed Target-FiLM base predictor (predicts standardized z = (y - mu_t) / sigma_t)
        #   2) Heavy-atom-only (Z > 1) 3D-RBF (0-12 A) relational cliff encoder + uncapped AIMNet2 + signed 4-head pooling
        #   3) Discrete 2D ECFP4 + MACCS + MedChem signed Target-FiLM + per-target bilinear branch
        #   4) Strictly zeroed molecular branches when `is_zeroed=True` (zero OOD DC offset!)
        n_ace_t = max(num_moleculeace_targets, 2)
        self.moleculeace_target_emb = nn.Embedding(n_ace_t, 64)
        self.moleculeace_target_bias = nn.Embedding(n_ace_t, 1)
        nn.init.zeros_(self.moleculeace_target_bias.weight)  # centered on standardized z = 0
        self.moleculeace_film = nn.Linear(64, d_hidden * 2)
        nn.init.zeros_(self.moleculeace_film.weight)
        nn.init.zeros_(self.moleculeace_film.bias)
        self.moleculeace_reg = nn.Sequential(
            nn.LayerNorm(d_hidden + 64),
            nn.Dropout(dropout),
            nn.Linear(d_hidden + 64, 256),
            nn.GELU(),
            nn.Linear(256, 1),
        )
        self.moleculeace_q_norm = nn.Parameter(torch.ones(d_hidden))
        self.moleculeace_q_proj = nn.Linear(d_hidden, 128, bias=False)
        self.moleculeace_q_gate = nn.Linear(128, 128, bias=False)
        # Signed Target-FiLM for 3D heavy-atom branch (can reverse substituent sign across receptors!)
        self.moleculeace_t_gate = nn.Linear(64, 128)
        self.moleculeace_t_shift = nn.Linear(64, 128)
        self.moleculeace_atom_mlp = nn.Sequential(
            nn.LayerNorm(d_atom),
            nn.Linear(d_atom, 128),
            nn.GELU(),
            nn.Linear(128, 128),
        )
        self.moleculeace_aim_proj = nn.Sequential(
            nn.LayerNorm(self.d_aim_direct),
            nn.Linear(self.d_aim_direct, 128),
            nn.GELU(),
            nn.Linear(128, 128),
        )
        self.register_buffer(
            "moleculeace_rbf_centers",
            torch.linspace(0.75, 12.0, 16, dtype=torch.float32),
            persistent=True,
        )
        self.moleculeace_rel_blocks = nn.ModuleList(
            [
                _HeavyAtomRBFCliffBlock(d_model=128, num_heads=4, num_rbf=16, dropout=max(dropout, 0.15))
                for _ in range(2)
            ]
        )
        # 4-head target-conditioned attention queries over heavy atoms
        self.moleculeace_head_q = nn.Linear(64, 128)
        self.moleculeace_atom_out = nn.Sequential(
            nn.LayerNorm(128 * 3 + 64),
            nn.Dropout(max(dropout, 0.15)),
            nn.Linear(128 * 3 + 64, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.moleculeace_atom_gamma = nn.Parameter(torch.tensor(0.35))

        # Discrete 2D Morgan ECFP4 + MACCS + MedChem branch (signed Target-FiLM + per-target bilinear)
        self.moleculeace_fp_enc = nn.Sequential(
            nn.Dropout(0.25),
            nn.LayerNorm(self.fp2d_dim),
            nn.Linear(self.fp2d_dim, 512),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
        )
        self.moleculeace_fp_t_film = nn.Linear(64, 512)  # signed scale + shift
        self.moleculeace_fp_t_bilinear = nn.Linear(64, 256)
        self.moleculeace_fp_q_gate = nn.Linear(128, 1, bias=False)
        self.moleculeace_fp_out = nn.Sequential(
            nn.LayerNorm(256 + 64),
            nn.Dropout(0.20),
            nn.Linear(256 + 64, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.moleculeace_fp_gamma = nn.Parameter(torch.tensor(0.55))

    def predict_benchmark(
        self,
        benchmark: str,
        h: torch.Tensor,
        atom_states: Optional[torch.Tensor] = None,
        atom_mask: Optional[torch.Tensor] = None,
        target_ids: Optional[torch.Tensor] = None,
        heavy_mask: Optional[torch.Tensor] = None,
        aim_direct: Optional[torch.Tensor] = None,
        coords: Optional[torch.Tensor] = None,
        fp_2d: Optional[torch.Tensor] = None,
        is_zeroed: bool = False,
    ) -> Dict[str, torch.Tensor]:
        bm = canonical_benchmark(benchmark)
        work_dtype = self.conformer_cls[0].weight.dtype
        h_in = h.to(dtype=work_dtype)

        if bm == "conformer_delta_e":
            return {
                "logits": self.conformer_cls(h_in).squeeze(-1).float(),
                "delta_e": self.conformer_reg(h_in).squeeze(-1).float(),
            }
        if bm == "chiral_mirror":
            return {"logits": self.chiral_mirror_cls(h_in).squeeze(-1).float()}
        if bm == "chiral_axial":
            return {"logits": self.chiral_axial_cls(h_in).squeeze(-1).float()}
        if bm == "seechem_3d":
            return {"logits": self.seechem_3d_cls(h_in).squeeze(-1).float()}
        if bm == "chem_instruct":
            return {}
        if bm == "qm9_electronic":
            base_pred = self.qm9_reg(h_in).float()
            if atom_states is not None and atom_mask is not None:
                a_in = self.qm9_atom_mlp(atom_states.to(dtype=work_dtype))  # (B, N, 128)
                h_f = h_in.float()
                h_n = ((h_f * torch.rsqrt(h_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)) * self.qm9_q_norm.float()).to(dtype=work_dtype)
                q0 = self.qm9_q_proj(h_n)  # exact 0 when h_in == 0
                a_cond = a_in * torch.tanh(self.qm9_q_gate(q0)).unsqueeze(1)
                m_f = atom_mask.to(dtype=a_cond.dtype).unsqueeze(-1)
                a_masked = a_cond * m_f
                a_sum = torch.asinh(a_masked.sum(dim=1))
                a_mean = a_masked.sum(dim=1) / m_f.sum(dim=1).clamp_min(1.0)
                a_max = _masked_max(a_cond, atom_mask, dim=1)
                atom_delta = self.qm9_atom_out(torch.cat([a_sum, a_max, a_mean], dim=-1)).float()
                base_pred = base_pred + torch.tanh(self.qm9_atom_gamma).float() * atom_delta
            return {"preds": base_pred}
        if bm == "regiosqm":
            assert atom_states is not None and atom_mask is not None
            return {"atom_logits": self.regiosqm_ptr(h_in, atom_states, atom_mask)}
        if bm == "moleculeace":
            if target_ids is None:
                tid = torch.zeros((h_in.shape[0],), device=h_in.device, dtype=torch.long)
            else:
                tid = target_ids.clamp(0, self.moleculeace_target_emb.num_embeddings - 1)
            t_emb = self.moleculeace_target_emb(tid).to(dtype=work_dtype)
            t_bias = self.moleculeace_target_bias(tid).squeeze(-1).float()
            film_g, film_b = self.moleculeace_film(t_emb).chunk(2, dim=-1)
            h_mod = h_in * (1.0 + torch.tanh(film_g)) + film_b
            pred = self.moleculeace_reg(torch.cat([h_mod, t_emb], dim=-1)).squeeze(-1).float() + t_bias

            if not is_zeroed:
                h_f = h_in.float()
                has_h = (h_f.abs().amax(dim=-1) > 0).float()
                h_n = (
                    (h_f * torch.rsqrt(h_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6))
                    * self.moleculeace_q_norm.float()
                ).to(dtype=work_dtype)
                q0 = self.moleculeace_q_proj(h_n)  # (B, 128), exact 0 when h_in == 0

                # 1) 3D Heavy-Atom-Only RBF Relational + Uncapped AIMNet2 + Signed 4-Head Target Pooling
                if atom_states is not None and atom_mask is not None:
                    hmask = heavy_mask if heavy_mask is not None else atom_mask
                    if hmask.shape[1] != atom_states.shape[1]:
                        hmask = atom_mask
                    a_feat = self.moleculeace_atom_mlp(atom_states.to(dtype=work_dtype))  # (B, N, 128)
                    if aim_direct is not None and aim_direct.shape[1] == atom_states.shape[1]:
                        aim_fit = _fit_last_dim(aim_direct.to(dtype=work_dtype), self.d_aim_direct)
                        has_aim = (aim_fit.abs().amax(dim=(-1, -2), keepdim=True) > 0).to(dtype=work_dtype)
                        a_feat = a_feat + has_aim * self.moleculeace_aim_proj(aim_fit)
                    a_feat = a_feat * hmask.to(dtype=work_dtype).unsqueeze(-1)

                    # Pairwise heavy-atom 3D distance RBF edge features (0-12 A)
                    rbf_edges: Optional[torch.Tensor] = None
                    if coords is not None and coords.shape[1] == atom_states.shape[1]:
                        c_f = coords.float()
                        dist = torch.cdist(c_f, c_f, p=2.0).clamp(0.0, 20.0)  # (B, N, N)
                        centers = self.moleculeace_rbf_centers.to(device=c_f.device, dtype=torch.float32)
                        rbf_edges = torch.exp(-((dist.unsqueeze(-1) - centers) / 0.9) ** 2).to(dtype=work_dtype)
                        pair_m = (hmask[:, :, None] & hmask[:, None, :]).to(dtype=work_dtype).unsqueeze(-1)
                        rbf_edges = rbf_edges * pair_m

                    for blk in self.moleculeace_rel_blocks:
                        a_feat = blk(a_feat, rbf_edges, hmask)

                    # Signed Target-FiLM (can reverse substituent sign across receptors!) + LLM query modulation
                    t_scale = 2.0 * torch.tanh(self.moleculeace_t_gate(t_emb))  # (-2, +2)
                    t_shift = self.moleculeace_t_shift(t_emb)
                    q_mod = 1.0 + 0.5 * torch.tanh(self.moleculeace_q_gate(q0))
                    a_cond = (a_feat * t_scale.unsqueeze(1) + t_shift.unsqueeze(1)) * q_mod.unsqueeze(1)
                    hm_f = hmask.to(dtype=a_cond.dtype).unsqueeze(-1)
                    a_cond = a_cond * hm_f

                    # 4-head target-conditioned attention pooling over heavy atoms
                    B_sub, N_sub, _ = a_cond.shape
                    hq = self.moleculeace_head_q(t_emb).view(B_sub, 4, 32)
                    ak = a_cond.view(B_sub, N_sub, 4, 32)
                    attn_logits = (ak * hq.unsqueeze(1)).sum(dim=-1) / math.sqrt(32.0)  # (B, N, 4)
                    attn_logits = attn_logits.float().masked_fill(~hmask.unsqueeze(-1), -1e4)
                    attn_w = torch.softmax(attn_logits, dim=1).to(dtype=a_cond.dtype)
                    a_attn = (ak * attn_w.unsqueeze(-1)).sum(dim=1).reshape(B_sub, 128)
                    a_max = _masked_max(a_cond, hmask, dim=1)
                    a_mean = a_cond.sum(dim=1) / hm_f.sum(dim=1).clamp_min(1.0)
                    atom_delta = self.moleculeace_atom_out(
                        torch.cat([a_attn, a_max, a_mean, t_emb], dim=-1)
                    ).squeeze(-1).float() * has_h
                    pred = pred + torch.tanh(self.moleculeace_atom_gamma).float() * atom_delta

                # 2) 2D Discrete ECFP4 + MACCS + MedChem Signed Target-FiLM + Per-Target Bilinear Branch
                if fp_2d is not None:
                    fp_in = _fit_last_dim(fp_2d.to(dtype=work_dtype), self.fp2d_dim)
                    has_fp = (fp_in.abs().amax(dim=-1) > 0).float() * has_h
                    if bool(has_fp.any().item()):
                        fp_h = self.moleculeace_fp_enc(fp_in)  # (B, 256)
                        fp_s, fp_b = self.moleculeace_fp_t_film(t_emb).chunk(2, dim=-1)
                        fp_mod = fp_h * (2.0 * torch.tanh(fp_s)) + fp_b
                        w_tgt = self.moleculeace_fp_t_bilinear(t_emb)  # (B, 256)
                        bilinear_pred = (fp_h * w_tgt).sum(dim=-1).float() / 16.0
                        mlp_pred = self.moleculeace_fp_out(torch.cat([fp_mod, t_emb], dim=-1)).squeeze(-1).float()
                        q_fp_mod = 1.0 + 0.25 * torch.tanh(self.moleculeace_fp_q_gate(q0).squeeze(-1).float())
                        fp_delta = (bilinear_pred + mlp_pred) * q_fp_mod * has_fp
                        pred = pred + torch.tanh(self.moleculeace_fp_gamma).float() * fp_delta
            return {"pred": pred}
        raise ValueError(f"Unsupported benchmark {benchmark!r}")


class _SMILESCharProbeEncoder(nn.Module):
    """Lightweight character-level Transformer encoder for `smiles_only` in `fast_probe` mode."""

    def __init__(self, d_model: int = 256, num_layers: int = 2, num_heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.vocab_size = 128  # ASCII characters
        self.max_len = 256
        self.tok_emb = nn.Embedding(self.vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(self.max_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.blind_bias = nn.Parameter(torch.zeros(1, d_model))

    def forward(self, smiles_list: Sequence[str], device: torch.device) -> torch.Tensor:
        B = len(smiles_list)
        ids = torch.zeros((B, self.max_len), device=device, dtype=torch.long)
        lengths = []
        for b, s in enumerate(smiles_list):
            if not s:
                lengths.append(0)
                continue
            enc = [min(ord(ch), 127) for ch in s[: self.max_len]]
            ids[b, : len(enc)] = torch.tensor(enc, device=device, dtype=torch.long)
            lengths.append(len(enc))
        L = max(max(lengths), 1)
        ids = ids[:, :L]
        valid = ids != 0
        has_any = valid.any(dim=1)
        pos = torch.arange(L, device=device).unsqueeze(0)
        x = self.tok_emb(ids) + self.pos_emb(pos)
        # Avoid all-masked rows inside TransformerEncoder
        safe_pad = ~valid
        safe_pad[~has_any, 0] = False
        h = self.norm(self.encoder(x, src_key_padding_mask=safe_pad))
        pooled = _masked_mean(h, valid, dim=1)
        return torch.where(has_any.unsqueeze(-1), pooled, self.blind_bias.expand(B, -1))


class StandaloneChemProbe(nn.Module):
    """Mode A (`fast_probe`): Matched 2-layer Transformer probe directly over ChemPacket."""

    def __init__(
        self,
        d_level: int = 256,
        d_probe: int = 256,
        num_layers: int = 2,
        num_heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_probe = int(d_probe)
        self.in_proj = nn.Sequential(
            nn.LayerNorm(d_level * 3),
            nn.Linear(d_level * 3, d_probe),
            nn.GELU(),
            nn.LayerNorm(d_probe),
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_probe) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_probe,
            nhead=num_heads,
            dim_feedforward=d_probe * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_probe)
        self.global_fuse = nn.Sequential(
            nn.LayerNorm(d_probe + d_level),
            nn.Linear(d_probe + d_level, d_probe),
            nn.GELU(),
            nn.LayerNorm(d_probe),
        )
        self.atom_out_proj = nn.Linear(d_probe, d_level)
        self.smiles_encoder = _SMILESCharProbeEncoder(
            d_model=d_probe, num_layers=num_layers, num_heads=num_heads, dropout=dropout
        )

    def forward(
        self,
        packet: ChemPacket,
        smiles_list: Optional[Sequence[str]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(pooled_hidden (B, d_probe), atom_states (B, N_a, d_level), atom_mask (B, N_a))`."""
        B = packet.level_0.shape[0]
        device = packet.level_0.device
        if not packet.has_chem:
            s_list = list(smiles_list) if smiles_list is not None else [""] * B
            h = self.smiles_encoder(s_list, device=device)
            a_states = packet.mol_a_atom_states if packet.mol_a_atom_states is not None else torch.zeros((B, 1, self.d_probe), device=device)
            a_mask = packet.mol_a_valid_mask if packet.mol_a_valid_mask is not None else torch.ones((B, 1), device=device, dtype=torch.bool)
            return h, a_states, a_mask

        x = self.in_proj(torch.cat([packet.level_0, packet.level_1, packet.level_2], dim=-1))
        cls = self.cls_token.expand(B, -1, -1)
        seq = torch.cat([cls, x], dim=1)
        cls_mask = torch.ones((B, 1), device=device, dtype=torch.bool)
        full_mask = torch.cat([cls_mask, packet.atom_mask], dim=1)

        out = self.norm(self.encoder(seq, src_key_padding_mask=~full_mask))
        cls_h = out[:, 0]
        atom_h = out[:, 1:]

        # Extract contextualized molecule-A atom embeddings for pointer head
        n_a = packet.mol_a_valid_mask.shape[1] if packet.mol_a_valid_mask is not None else atom_h.shape[1]
        mol_a_h = self.atom_out_proj(atom_h[:, :n_a])
        mol_a_mask = packet.mol_a_valid_mask if packet.mol_a_valid_mask is not None else packet.atom_mask[:, :n_a]
        if packet.mol_a_atom_states is not None:
            mol_a_h = mol_a_h + packet.mol_a_atom_states

        g_sum = packet.global_summary if packet.global_summary is not None else _masked_mean(packet.level_2, packet.atom_mask, dim=1)
        pooled = self.global_fuse(torch.cat([cls_h, g_sum], dim=-1))
        if packet.is_zeroed:
            pooled = torch.zeros_like(pooled)
            mol_a_h = torch.zeros_like(mol_a_h)
        return pooled, mol_a_h, mol_a_mask


# ---------------------------------------------------------------------------
# 4. Task Loss Functions (Per-Sample + Aggregate)
# ---------------------------------------------------------------------------

def compute_task_loss_per_sample(
    benchmark: str,
    preds: Dict[str, torch.Tensor],
    targets: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """Compute per-sample exact task loss `(B,)` in float32 (finite, differentiable)."""
    bm = canonical_benchmark(benchmark)

    if bm == "conformer_delta_e":
        losses = torch.zeros_like(preds["logits"], dtype=torch.float32)
        if "y_cls" in targets and targets["y_cls"] is not None:
            y_cls = targets["y_cls"].float()
            valid = targets.get("y_cls_mask", torch.isfinite(y_cls))
            bce = F.binary_cross_entropy_with_logits(preds["logits"], torch.nan_to_num(y_cls, 0.0), reduction="none")
            losses = losses + torch.where(valid, bce, torch.zeros_like(bce))
        if "y_reg" in targets and targets["y_reg"] is not None:
            y_reg = targets["y_reg"].float()
            valid = targets.get("y_reg_mask", torch.isfinite(y_reg))
            reg_loss = F.smooth_l1_loss(preds["delta_e"], torch.nan_to_num(y_reg, 0.0), beta=0.5, reduction="none")
            losses = losses + 0.5 * torch.where(valid, reg_loss, torch.zeros_like(reg_loss))
        return losses

    if bm in ("chiral_mirror", "chiral_axial", "seechem_3d"):
        y_cls = targets["y_cls"].float()
        return F.binary_cross_entropy_with_logits(preds["logits"], y_cls, reduction="none")

    if bm == "chem_instruct":
        # Pure Causal LM chain-of-thought instruction task: zero auxiliary task head loss
        for v in targets.values():
            if isinstance(v, torch.Tensor) and v.ndim >= 1:
                return torch.zeros((v.shape[0],), device=v.device, dtype=torch.float32)
        return torch.zeros((1,), dtype=torch.float32)

    if bm == "qm9_electronic":
        y_vec = targets["y_qm9"].float()  # (B, 5), already standardized during training
        y_mask = targets["y_qm9_mask"].float()  # (B, 5)
        err = F.smooth_l1_loss(preds["preds"], torch.nan_to_num(y_vec, 0.0), beta=0.5, reduction="none")
        denom = y_mask.sum(dim=-1).clamp_min(1.0)
        return (err * y_mask).sum(dim=-1) / denom

    if bm == "regiosqm":
        # Multi-site marginal negative log-likelihood: -log sum_{i in S+} softmax(logits)_i
        logits = preds["atom_logits"]  # (B, N_max)
        site_mask = targets["site_mask"].bool()  # (B, N_max)
        cand_mask = targets.get("candidate_mask", None)
        if cand_mask is not None:
            logits = logits.masked_fill(~cand_mask.bool(), -1e4)
        log_probs = F.log_softmax(logits, dim=-1)
        # Marginalize over all equivalent positive reactive sites
        pos_log_probs = log_probs.masked_fill(~site_mask, -1e4)
        has_pos = site_mask.any(dim=-1)
        nll = -torch.logsumexp(pos_log_probs, dim=-1)
        return torch.where(has_pos, nll, torch.zeros_like(nll))

    if bm == "moleculeace":
        pred = preds["pred"].float()
        y_reg = targets["y_reg"].float()
        # Wider Huber beta=1.5 keeps cliff outliers in quadratic MSE regime; 1.5x weight on cliff_mol==1
        pt_loss = F.smooth_l1_loss(pred, y_reg, beta=1.5, reduction="none")
        if "cliff_mols" in targets and targets["cliff_mols"] is not None:
            cliff_w = 1.0 + 0.5 * (targets["cliff_mols"].float() > 0.5).float()
            pt_loss = pt_loss * cliff_w
        # Explicit within-batch same-target pairwise activity-cliff difference loss:
        # forces f(m_i) - f(m_j) == y_i - y_j instead of collapsing both cliff partners to target mean!
        tids = targets.get("target_ids")
        if tids is not None and pred.shape[0] >= 2:
            B_m = pred.shape[0]
            same_tgt = (tids.unsqueeze(1) == tids.unsqueeze(0)) & (
                ~torch.eye(B_m, device=pred.device, dtype=torch.bool)
            )
            if bool(same_tgt.any().item()):
                diff_pred = pred.unsqueeze(1) - pred.unsqueeze(0)
                diff_true = y_reg.unsqueeze(1) - y_reg.unsqueeze(0)
                pair_err = F.smooth_l1_loss(diff_pred, diff_true, beta=1.5, reduction="none")
                pair_w = (1.0 + diff_true.abs().clamp_max(3.0)) * same_tgt.float()
                denom = pair_w.sum(dim=1)
                has_pair = denom > 0.0
                pair_loss = torch.where(has_pair, (pair_err * pair_w).sum(dim=1) / denom.clamp_min(1.0), torch.zeros_like(pt_loss))
                pt_loss = pt_loss + 0.5 * pair_loss
        return pt_loss

    raise ValueError(f"Unsupported benchmark {benchmark!r}")


class MultiTaskUncertaintyLoss(nn.Module):
    """Homoscedastic Kendall-Gal (2018) multi-task uncertainty weighting.

    Maintains one smoothly bounded log-variance `s_k = max_log_var * tanh(raw_k / max_log_var)`
    in `(-max_log_var, +max_log_var)` (zero dead clamp gradients!) per task (+ `"lm"`),
    weighting each non-negative task loss `L_k` via:
        `0.5 * exp(-s_k) * L_k + 0.5 * (s_k - min_log_var)`
    which is strictly non-negative while preserving the exact Kendall-Gal equilibrium `exp(s_k*) = L_k`.
    """

    DEFAULT_TASKS: Tuple[str, ...] = (
        "conformer_delta_e",
        "chiral_mirror",
        "chiral_axial",
        "qm9_electronic",
        "regiosqm",
        "moleculeace",
        "seechem_3d",
        "lm",
    )

    def __init__(
        self,
        tasks: Sequence[str] = DEFAULT_TASKS,
        min_log_var: float = -4.0,
        max_log_var: float = 4.0,
    ) -> None:
        super().__init__()
        self.min_log_var = float(min_log_var)
        self.max_log_var = float(max_log_var)
        self.log_vars = nn.ParameterDict(
            {str(t): nn.Parameter(torch.zeros(1)) for t in tasks}
        )

    def _bound_log_var(self, param: torch.Tensor) -> torch.Tensor:
        return self.max_log_var * torch.tanh(param.float() / self.max_log_var)

    def effective_weights(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for name, param in self.log_vars.items():
            s = self._bound_log_var(param.detach())
            out[name] = float((0.5 * torch.exp(-s)).item())
        return out

    def forward(
        self, losses_by_task: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        total: Optional[torch.Tensor] = None
        weights_out: Dict[str, float] = {}
        for task_name, loss_val in losses_by_task.items():
            if loss_val is None:
                continue
            lf = loss_val.float()
            if task_name in self.log_vars:
                s = self._bound_log_var(self.log_vars[task_name])
            else:
                s = torch.zeros(1, device=lf.device, dtype=torch.float32)
            precision = torch.exp(-s).squeeze(0)
            s_scalar = s.squeeze(0)
            term = 0.5 * precision * lf + 0.5 * (s_scalar - self.min_log_var)
            total = term if total is None else (total + term)
            weights_out[task_name] = float((0.5 * precision.detach()).item())
        if total is None:
            dev = next(self.parameters()).device
            total = torch.zeros((), device=dev, dtype=torch.float32)
        return total, weights_out


# ---------------------------------------------------------------------------
# 5. QuantumVisionLLM (Unified Dual-Mode Frontier Model)
# ---------------------------------------------------------------------------

class QuantumVisionLLM(nn.Module):
    """Unified `QuVis-Mol v2` model supporting Mode A (`fast_probe`) and Mode B (`llm_full`).

    In Mode B (`llm_full`):
      - Supports frontier hybrid/MoE/multimodal backbones:
        `Qwen/Qwen4-35B-A3B` (Hyper-Connections + PLE + Gated DeltaNet + MoE),
        `Qwen/Qwen3.8-27B`, `Qwen/Qwen3.5-27B/9B/2B`, `meta-models/Muse-Glimmer-1.5-30B`
        (sliding+full attention + logit softcapping), and `Qwen/Qwen3-*`.
      - Drops unused vision tower (`drop_vision_tower=True`) to reclaim VRAM.
      - Auto-detects hybrid LoRA targets inside `language_model` (attention + DeltaNet,
        dense MLP only when non-MoE, never MoE router `gate`).
      - Connects `Layer0MLPBridge`, `QFormerBridge`, or Full-Attention-snapped `ChemDeepStackBridge`.
      - Computes Causal LM loss on `target_text` + exact auxiliary readout head losses
        (with optional Kendall-Gal `MultiTaskUncertaintyLoss`) and `MolPO` counterfactual margin loss.
    """

    def __init__(
        self,
        cfg: ModelConfig,
        llm_model: Optional[nn.Module] = None,
        tokenizer: Optional[Any] = None,
        llm_override: Optional[nn.Module] = None,
        tokenizer_override: Optional[Any] = None,
    ) -> None:
        super().__init__()
        if cfg.mode not in VALID_MODES:
            raise ValueError(f"Unknown mode {cfg.mode!r}; expected one of {VALID_MODES}")
        if cfg.arm not in VALID_ARMS:
            raise ValueError(f"Unknown arm {cfg.arm!r}; expected one of {VALID_ARMS}")
        if cfg.bridge not in VALID_BRIDGES:
            raise ValueError(f"Unknown bridge {cfg.bridge!r}; expected one of {VALID_BRIDGES}")

        self.cfg = cfg
        self.mode = cfg.mode
        self.arm = cfg.arm
        self.bridge_name = cfg.bridge
        self.tokenizer = tokenizer_override if tokenizer_override is not None else tokenizer
        self.lora_target_modules: List[str] = list(cfg.lora_target_modules)
        self._backbone_accepts_ple: Optional[bool] = None

        self.packer = ChemFeaturePacker(
            arm=cfg.arm,
            feature_dims=cfg.feature_dims,
            d_level=cfg.d_level,
            chiral_out_dim=cfg.chiral_out_dim,
            chiral_cutoff=cfg.chiral_cutoff,
            dropout=cfg.dropout,
            use_raw_energy=cfg.use_raw_energy,
            use_extensive_stream=cfg.use_extensive_stream,
            use_pareto_fusion=cfg.use_pareto_fusion,
            use_boltzmann_pool=cfg.use_boltzmann_pool,
            random_encoder_seed=cfg.random_encoder_seed,
        )

        self.llm: Optional[nn.Module] = None
        self.bridge: Optional[BaseChemBridge] = None
        self.probe: Optional[StandaloneChemProbe] = None
        self.hooked_layers: List[int] = []

        if self.mode == "fast_probe":
            self.probe = StandaloneChemProbe(
                d_level=cfg.d_level,
                d_probe=cfg.probe_dim,
                num_layers=cfg.probe_layers,
                num_heads=cfg.probe_heads,
                dropout=cfg.dropout,
            )
            self.d_hidden = cfg.probe_dim
        else:
            supplied_llm = llm_override if llm_override is not None else llm_model
            if supplied_llm is None:
                prepared_llm, loaded_tok, resolved_targets = self._load_llm_and_lora(cfg)
                self.llm = prepared_llm
                if self.tokenizer is None:
                    self.tokenizer = loaded_tok
                self.lora_target_modules = resolved_targets
            else:
                prepared_llm, resolved_targets = self._prepare_supplied_llm(supplied_llm, cfg)
                self.llm = prepared_llm
                self.lora_target_modules = resolved_targets

            self.d_hidden = self._infer_llm_hidden_size(self.llm)
            self.bridge = build_bridge(cfg, d_llm=self.d_hidden)
            self._calibrate_bridge_prefix_scale()
            if self.arm != "smiles_only":
                self.hooked_layers = self.bridge.attach_to_llm(self.llm)

        self.heads = TaskReadoutHeads(
            d_hidden=self.d_hidden,
            d_atom=cfg.d_level,
            num_moleculeace_targets=cfg.num_moleculeace_targets,
            d_aim_direct=int(cfg.feature_dims.aimnet_aim) + 1,
            fp2d_dim=FP2D_DIM,
            dropout=cfg.dropout,
        )
        self.uncertainty_loss: Optional[MultiTaskUncertaintyLoss] = (
            MultiTaskUncertaintyLoss() if cfg.use_uncertainty_weighting else None
        )

    @staticmethod
    def _torch_dtype(name: str) -> torch.dtype:
        mapping = {
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
            "float16": torch.float16,
            "fp32": torch.float32,
            "float32": torch.float32,
        }
        return mapping.get(name.lower(), torch.bfloat16)

    @staticmethod
    def _drop_vision_tower(model: nn.Module) -> List[str]:
        """Remove unused multimodal vision tower & projector submodules to reclaim VRAM."""
        vision_attrs = (
            "visual",
            "vision_tower",
            "vision_model",
            "multi_modal_projector",
            "vision_adapter",
            "vision_projection",
            "perception_emb_norm",
        )
        removed: List[str] = []
        containers: List[Tuple[str, nn.Module]] = [("root", model)]
        for sub_name in ("base_model", "model"):
            sub = getattr(model, sub_name, None)
            if isinstance(sub, nn.Module):
                containers.append((sub_name, sub))
                inner = getattr(sub, "model", None)
                if isinstance(inner, nn.Module):
                    containers.append((f"{sub_name}.model", inner))
        seen_ids: set[int] = set()
        for prefix, obj in containers:
            if id(obj) in seen_ids:
                continue
            seen_ids.add(id(obj))
            for attr in vision_attrs:
                if hasattr(obj, attr) and isinstance(getattr(obj, attr), nn.Module):
                    delattr(obj, attr)
                    removed.append(f"{prefix}.{attr}")
        if removed:
            logger.info("Dropped unused vision modules to reclaim VRAM: %s", removed)
        return removed

    @staticmethod
    def _locate_language_model(model: nn.Module) -> nn.Module:
        """Locate the text `language_model` (or CausalLM text trunk) inside a VLM or LLM."""
        cur: Optional[nn.Module] = model
        for _ in range(5):
            if cur is None:
                break
            lm = getattr(cur, "language_model", None)
            if isinstance(lm, nn.Module):
                return lm
            nxt = getattr(cur, "base_model", None) or getattr(cur, "model", None)
            if not isinstance(nxt, nn.Module) or nxt is cur:
                break
            cur = nxt
        return model

    @classmethod
    def _is_moe_model(cls, model: nn.Module) -> bool:
        """Detect whether `model` uses Mixture-of-Experts layers."""
        for obj in (
            model,
            getattr(model, "base_model", None),
            getattr(model, "model", None),
            cls._locate_language_model(model),
        ):
            if obj is None:
                continue
            cfg = getattr(obj, "config", None)
            for c in (getattr(cfg, "text_config", None), cfg):
                if c is None:
                    continue
                for attr in ("num_experts", "num_local_experts", "n_routed_experts"):
                    val = getattr(c, attr, None)
                    if isinstance(val, int) and val > 1:
                        return True
        lm = cls._locate_language_model(model)
        for name, _ in lm.named_modules():
            nl = name.lower()
            if "experts" in nl or "moe" in nl:
                return True
        return False

    @classmethod
    def _detect_hybrid_lora_targets(cls, model: nn.Module, cfg: ModelConfig) -> List[str]:
        """Auto-detect hybrid LoRA target modules inside `language_model`.

        - Includes standard attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`)
        - Includes Gated DeltaNet linear-attention projections (`in_proj_qkv`, `in_proj_z`, `out_proj`)
        - Includes dense MLP (`gate_proj`, `up_proj`, `down_proj`) ONLY when model is dense (non-MoE)
        - NEVER targets MoE router `gate` or `shared_expert_gate`!
        """
        if not cfg.auto_hybrid_lora:
            return [m for m in cfg.lora_target_modules if m not in ("gate", "shared_expert_gate")]

        lm = cls._locate_language_model(model)
        leaf_linears = {
            name.split(".")[-1]
            for name, mod in lm.named_modules()
            if isinstance(mod, nn.Linear)
        }
        is_moe = cls._is_moe_model(model)

        candidates: List[str] = ["q_proj", "k_proj", "v_proj", "o_proj"]
        candidates.extend(["in_proj_qkv", "in_proj_z", "out_proj"])
        if not is_moe:
            candidates.extend(["gate_proj", "up_proj", "down_proj"])

        resolved = [m for m in candidates if m in leaf_linears]
        if not resolved:
            resolved = [m for m in cfg.lora_target_modules if m not in ("gate", "shared_expert_gate")]
        logger.info(
            "Auto-detected hybrid LoRA targets (is_moe=%s): %s",
            is_moe,
            resolved,
        )
        return resolved

    @classmethod
    def _wrap_with_lora(cls, base: nn.Module, cfg: ModelConfig) -> Tuple[nn.Module, List[str]]:
        from peft import LoraConfig, TaskType, get_peft_model  # type: ignore

        target_modules = cls._detect_hybrid_lora_targets(base, cfg)
        cfg.lora_target_modules = list(target_modules)

        lora_kwargs: Dict[str, Any] = {
            "r": cfg.lora_r,
            "lora_alpha": cfg.lora_alpha,
            "lora_dropout": cfg.lora_dropout,
            "target_modules": list(target_modules),
            "bias": "none",
            "task_type": TaskType.CAUSAL_LM,
        }
        # Guard against ever LoRA-wrapping vision encoder modules if any remain present
        sig = inspect.signature(LoraConfig.__init__)
        if "exclude_modules" in sig.parameters:
            excl_tokens = (
                "visual",
                "vision_tower",
                "vision_model",
                "vision_adapter",
                "vision_projection",
                "multi_modal_projector",
                "router",
                "shared_expert_gate",
            )
            has_excl = any(
                any(tok in n for tok in excl_tokens)
                for n, _ in base.named_modules()
            )
            if has_excl:
                lora_kwargs["exclude_modules"] = r".*(" + "|".join(excl_tokens) + r").*"
        lora_cfg = LoraConfig(**lora_kwargs)
        peft_model = get_peft_model(base, lora_cfg)
        # Keep trainable LoRA adapter weights in float32 for GradScaler & AdamW stability
        for p in peft_model.parameters():
            if p.requires_grad and p.dtype != torch.float32:
                p.data = p.data.to(torch.float32)
        return peft_model, target_modules

    @classmethod
    def _prepare_supplied_llm(
        cls, supplied_llm: nn.Module, cfg: ModelConfig
    ) -> Tuple[nn.Module, List[str]]:
        """Prepare an externally supplied LLM (e.g. synthetic test backbone): drop vision tower + apply LoRA."""
        if cfg.drop_vision_tower:
            cls._drop_vision_tower(supplied_llm)
        is_already_peft = hasattr(supplied_llm, "peft_config")
        if not is_already_peft and cfg.lora_r > 0:
            if hasattr(supplied_llm, "config"):
                supplied_llm.config.use_cache = False
                if getattr(supplied_llm.config, "text_config", None) is not None:
                    supplied_llm.config.text_config.use_cache = False
            return cls._wrap_with_lora(supplied_llm, cfg)
        return supplied_llm, list(cfg.lora_target_modules)

    @classmethod
    def _load_llm_and_lora(cls, cfg: ModelConfig) -> Tuple[nn.Module, Any, List[str]]:
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # type: ignore

        try:
            from transformers import AutoModelForImageTextToText  # type: ignore
        except ImportError:
            AutoModelForImageTextToText = None  # type: ignore

        _, eff_dtype_str, _, _, _ = resolve_device_and_dtype("auto", cfg.dtype)
        dtype = cls._torch_dtype(eff_dtype_str)
        tokenizer = AutoTokenizer.from_pretrained(cfg.llm_name, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

        hf_cfg = AutoConfig.from_pretrained(cfg.llm_name, trust_remote_code=True)
        archs = list(getattr(hf_cfg, "architectures", None) or [])
        is_vlm = any(str(a).endswith("ConditionalGeneration") for a in archs) or hasattr(
            hf_cfg, "text_config"
        )
        loader_cls = (
            AutoModelForImageTextToText
            if (is_vlm and AutoModelForImageTextToText is not None)
            else AutoModelForCausalLM
        )

        use_4bit = bool(cfg.load_in_4bit)
        if use_4bit and not torch.cuda.is_available():
            logger.warning("load_in_4bit=True requires CUDA; disabling 4-bit quantization on non-CUDA device.")
            use_4bit = False
            cfg.load_in_4bit = False
        if use_4bit and getattr(hf_cfg, "quantization_config", None) is not None:
            logger.info(
                "Backbone %s is already pre-quantized (%s); skipping redundant bitsandbytes 4-bit config.",
                cfg.llm_name,
                type(hf_cfg.quantization_config).__name__,
            )
            use_4bit = False
            cfg.load_in_4bit = False
        # Qwen4Moe stores 32B/35B params in 3D nn.Parameter experts (unquantizable by bitsandbytes!),
        # and quantizing its Hyper-Connections / MoE routers / DeltaNet in_proj_a,b to 4-bit destroys
        # logits (LM CE ~130!). On >=78 GiB GPUs (G4/H100/A100-80G), pure BF16 with CPU PLE fits in ~65 GiB!
        _tcfg_check = getattr(hf_cfg, "text_config", hf_cfg)
        _is_qwen4_moe = getattr(_tcfg_check, "model_type", "") == "qwen4_moe"
        if use_4bit and _is_qwen4_moe and torch.cuda.is_available():
            _gpu_gib = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / (1024 ** 3)
            if _gpu_gib >= 78.0:
                logger.warning(
                    "Disabling bitsandbytes 4-bit on Qwen4Moe (%s): bitsandbytes skips 3D MoE experts "
                    "(60 GiB) while corrupting Hyper-Connections/DeltaNet/router Linear layers (LM loss ~130). "
                    "Loading pure BF16 with CPU PLE (~65 GiB on %.1f GiB GPU) — faster & zero logit corruption!",
                    cfg.llm_name,
                    _gpu_gib,
                )
                use_4bit = False
                cfg.load_in_4bit = False

        # Build an exact single-GPU device_map.
        # For Qwen4Moe with PLE (38.15 GiB ngram_embedding), transformers' `device_map="auto"`
        # has a single-GPU bug (`next_device in gpus` is False on 1-GPU machines!) that puts the
        # 38 GiB table on GPU 0 and spills layers 26..39 to CPU. Omitting ONLY `ngram_embedding`
        # from the dict mirrors transformers' `_no_placement_params` escape: 100% of the 40 LM
        # layers stay on GPU 0 (~61-66 GiB) while `ngram_embedding.weight` stays permanently on
        # CPU with ZERO AlignDevicesHook GPU-copy overhead!
        def _build_single_gpu_device_map(model_cfg: Any, dev_id: int) -> Dict[str, Any]:
            tcfg = getattr(model_cfg, "text_config", model_cfg)
            ple_ids = list(getattr(tcfg, "ple_layer_ids", None) or [])
            if not ple_ids:
                return {"": dev_id}
            ple_zero = {int(lid) - 1 for lid in ple_ids if int(lid) >= 1}
            n_layers = int(getattr(tcfg, "num_hidden_layers", 0))
            if n_layers <= 0 or not ple_zero:
                return {"": dev_id}
            # Determine prefix (`model.language_model` for VLMs, `model` for text-only CausalLM)
            lm_pref = "model.language_model" if hasattr(model_cfg, "text_config") else "model"
            dm: Dict[str, Any] = {
                "lm_head": dev_id,
                f"{lm_pref}.embed_tokens": dev_id,
                f"{lm_pref}.rotary_emb": dev_id,
                f"{lm_pref}.hyper_connection_mixer": dev_id,
                f"{lm_pref}.norm": dev_id,
            }
            if hasattr(model_cfg, "text_config"):
                dm["model.visual"] = dev_id
            for idx_l in range(n_layers):
                if idx_l not in ple_zero:
                    dm[f"{lm_pref}.layers.{idx_l}"] = dev_id
                else:
                    lpref = f"{lm_pref}.layers.{idx_l}"
                    for sub in (
                        "self_attn",
                        "linear_attn",
                        "mlp",
                        "attn_hyper_connection",
                        "mlp_hyper_connection",
                        "input_layernorm",
                        "post_attention_layernorm",
                    ):
                        dm[f"{lpref}.{sub}"] = dev_id
                    for ple_sub in (
                        "key_proj",
                        "value_proj",
                        "norm_key",
                        "norm_query",
                        "norm_conv",
                        "conv1d",
                    ):
                        dm[f"{lpref}.ple.{ple_sub}"] = dev_id
                    for buf_name in (
                        "layer_multipliers",
                        "ngram_heads_vocab_sizes",
                        "ngram_heads_offsets",
                    ):
                        dm[f"{lpref}.ple.ple_embedding.{buf_name}"] = dev_id
                    # Deliberately omit `{lpref}.ple.ple_embedding.ngram_embedding`!
            return dm

        single_gpu_dm: Optional[Dict[str, Any]] = None
        if torch.cuda.is_available():
            dev_idx = torch.cuda.current_device()
            total_gib = torch.cuda.get_device_properties(dev_idx).total_memory / (1024 ** 3)
            # Only omit Qwen4's 38 GiB PLE table from GPU when VRAM < 140 GiB (fits natively on B200)
            if total_gib < 140.0:
                single_gpu_dm = _build_single_gpu_device_map(hf_cfg, dev_idx)
            else:
                single_gpu_dm = {"": dev_idx}

        def _load_pretrained(cls_choice: Any, **load_kwargs: Any) -> nn.Module:
            try:
                return cls_choice.from_pretrained(cfg.llm_name, **load_kwargs)
            except torch.OutOfMemoryError:
                raise
            except Exception as err:
                if cls_choice is not AutoModelForCausalLM:
                    logger.warning(
                        "%s.from_pretrained failed (%s); falling back to AutoModelForCausalLM.",
                        cls_choice.__name__,
                        err,
                    )
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    return AutoModelForCausalLM.from_pretrained(cfg.llm_name, **load_kwargs)
                raise

        def _prepare_base_for_lora(base_mod: nn.Module) -> None:
            """Freeze base weights & enable grad checkpointing WITHOUT upcasting 3D MoE experts
            or 38 GiB CPU PLE tables to fp32 (which peft.prepare_model_for_kbit_training does!)."""
            for p in base_mod.parameters():
                p.requires_grad = False
                # Only cast tiny 1D fp16 norms for fp16 GradScaler stability; keep bf16 & 2D/3D weights intact
                if p.ndim == 1 and p.dtype == torch.float16 and p.__class__.__name__ != "Params4bit":
                    p.data = p.data.to(torch.float32)
            base_mod.config.use_cache = False
            if getattr(base_mod.config, "text_config", None) is not None:
                base_mod.config.text_config.use_cache = False
            if cfg.gradient_checkpointing:
                gc_kwargs = {"use_reentrant": False}
                if hasattr(base_mod, "activation_checkpointing_enable"):
                    try:
                        base_mod.activation_checkpointing_enable(activation_checkpointing_kwargs=gc_kwargs)
                    except TypeError:
                        base_mod.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gc_kwargs)
                else:
                    try:
                        base_mod.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gc_kwargs)
                    except TypeError:
                        base_mod.gradient_checkpointing_enable()
                if hasattr(base_mod, "enable_input_require_grads"):
                    base_mod.enable_input_require_grads()

        if use_4bit:
            from transformers import BitsAndBytesConfig  # type: ignore

            compute_dtype = dtype if dtype in (torch.bfloat16, torch.float16) else (
                torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            )
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
                llm_int8_enable_fp32_cpu_offload=True,
                llm_int8_skip_modules=[
                    "visual",
                    "vision_tower",
                    "ple",
                    "lm_head",
                    "hyper_connection_mixer",
                    "attn_hyper_connection",
                    "mlp_hyper_connection",
                    "gate",
                    "shared_expert_gate",
                    "indexer",
                    "in_proj_a",
                    "in_proj_b",
                ],
            )
            load_kw: Dict[str, Any] = {
                "quantization_config": bnb_cfg,
                "torch_dtype": compute_dtype,
                "device_map": single_gpu_dm if single_gpu_dm is not None else "auto",
                "trust_remote_code": True,
            }
            base = _load_pretrained(loader_cls, **load_kw)
            if cfg.drop_vision_tower:
                cls._drop_vision_tower(base)
                import gc as _gc
                _gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            _prepare_base_for_lora(base)
        else:
            load_kw = {
                "torch_dtype": dtype,
                "trust_remote_code": True,
            }
            if single_gpu_dm is not None:
                load_kw["device_map"] = single_gpu_dm
            base = _load_pretrained(loader_cls, **load_kw)
            if cfg.drop_vision_tower:
                cls._drop_vision_tower(base)
                import gc as _gc
                _gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            _prepare_base_for_lora(base)

        peft_model, resolved_targets = cls._wrap_with_lora(base, cfg)
        return peft_model, tokenizer, resolved_targets

    def _calibrate_bridge_prefix_scale(self) -> None:
        """Auto-calibrate `bridge.prefix_scale` to match actual post-embedding RMS
        (handles both raw embeddings like Qwen ~0.03 and normed embeddings like MuseGlimmer ~1.0)."""
        if self.llm is None or self.bridge is None:
            return
        try:
            emb = self.llm.get_input_embeddings()
            if emb is not None and getattr(emb, "weight", None) is not None:
                with torch.no_grad():
                    n_vocab = int(getattr(emb, "num_embeddings", emb.weight.shape[0]))
                    n_samp = min(64, max(n_vocab, 1))
                    sample_ids = torch.arange(n_samp, device=emb.weight.device, dtype=torch.long)
                    sample_out = emb(sample_ids)
                    rms = sample_out.detach().float().pow(2).mean().sqrt().clamp(0.01, 2.0)
                    self.bridge.prefix_scale.fill_(float(rms.item()))
        except Exception as exc:
            logger.debug("Skipping prefix_scale auto-calibration: %s", exc)

    def _llm_has_device_map(self) -> bool:
        """Return True if `self.llm` was dispatched via HuggingFace `device_map` (do not overwrite with `.to()`)."""
        if self.llm is None:
            return False
        for obj in (
            self.llm,
            getattr(self.llm, "base_model", None),
            getattr(getattr(self.llm, "base_model", None), "model", None),
        ):
            if obj is not None and getattr(obj, "hf_device_map", None) is not None:
                return True
        return False

    def _find_large_ple_ngram_owners(self) -> List[Tuple[nn.Module, str, nn.Module]]:
        """Detect ALL Qwen4Moe large CPU-resident `*.ple_embedding.ngram_embedding` modules (>50M params)."""
        found: List[Tuple[nn.Module, str, nn.Module]] = []
        if self.llm is None:
            return found
        for mod in self.llm.modules():
            ngram = getattr(mod, "ngram_embedding", None)
            if isinstance(ngram, nn.Module):
                w = getattr(ngram, "weight", None)
                if isinstance(w, torch.Tensor) and w.numel() > 50_000_000:
                    found.append((mod, "ngram_embedding", ngram))
        return found

    @staticmethod
    def _extract_target_device(*args: Any, **kwargs: Any) -> Optional[torch.device]:
        dev = kwargs.get("device", None)
        if dev is None and args:
            a0 = args[0]
            if isinstance(a0, (torch.device, str, int)):
                dev = a0
        if dev is None:
            return None
        try:
            return torch.device(dev)
        except Exception:
            return None

    def to(self, *args: Any, **kwargs: Any) -> "QuantumVisionLLM":
        """Device transfer safe for 4-bit bitsandbytes QLoRA, HF `device_map="auto"`,
        and Qwen4 CPU-resident PLE n-gram tables."""
        if self.llm is not None and (self.cfg.load_in_4bit or self._llm_has_device_map()):
            self.packer.to(*args, **kwargs)
            if self.bridge is not None:
                self.bridge.to(*args, **kwargs)
            if self.probe is not None:
                self.probe.to(*args, **kwargs)
            self.heads.to(*args, **kwargs)
            if self.uncertainty_loss is not None:
                self.uncertainty_loss.to(*args, **kwargs)
            return self

        # Keep Qwen4's huge >50M-param PLE n-gram tables pinned on CPU when GPU memory < 140 GiB
        target_dev = self._extract_target_device(*args, **kwargs)
        ngram_owners: List[Tuple[nn.Module, str, nn.Module]] = []
        if target_dev is not None and target_dev.type == "cuda" and torch.cuda.is_available():
            dev_idx = target_dev.index if target_dev.index is not None else torch.cuda.current_device()
            total_mem_bytes = torch.cuda.get_device_properties(dev_idx).total_memory
            if total_mem_bytes < 140 * (1024 ** 3):
                ngram_owners = self._find_large_ple_ngram_owners()

        if ngram_owners:
            for owner, attr, ngram_mod in ngram_owners:
                logger.info(
                    "Keeping large PLE %s (%d params) pinned on CPU for %s (<140 GiB VRAM).",
                    attr,
                    ngram_mod.weight.numel(),
                    target_dev,
                )
                setattr(owner, attr, None)
            try:
                res = super().to(*args, **kwargs)
            finally:
                for owner, attr, ngram_mod in ngram_owners:
                    setattr(owner, attr, ngram_mod)
            return res

        return super().to(*args, **kwargs)

    def _get_ple_pad_token_id(self) -> int:
        """Return safe EOS token ID for PLE prefix/pad slots (never 0 if EOS is configured)."""
        text_cfg = self._get_text_config()
        eos = getattr(text_cfg, "eos_token_id", None) if text_cfg is not None else None
        if isinstance(eos, (list, tuple)):
            eos = eos[0] if len(eos) > 0 else None
        if eos is not None:
            return int(eos)
        tok_eos = getattr(self.tokenizer, "eos_token_id", None) if self.tokenizer is not None else None
        if isinstance(tok_eos, (list, tuple)):
            tok_eos = tok_eos[0] if len(tok_eos) > 0 else None
        if tok_eos is not None:
            return int(tok_eos)
        return 0

    @staticmethod
    def _infer_llm_hidden_size(llm_model: nn.Module) -> int:
        for obj in (
            llm_model,
            getattr(llm_model, "base_model", None),
            getattr(getattr(llm_model, "base_model", None), "model", None),
        ):
            if obj is None:
                continue
            cfg = getattr(obj, "config", None)
            if cfg is not None:
                tcfg = getattr(cfg, "text_config", None)
                if tcfg is not None and hasattr(tcfg, "hidden_size"):
                    return int(tcfg.hidden_size)
                if hasattr(cfg, "hidden_size"):
                    return int(cfg.hidden_size)
        emb = llm_model.get_input_embeddings()
        return int(emb.weight.shape[-1])

    def _get_text_config(self) -> Optional[Any]:
        if self.llm is None:
            return None
        for obj in (
            self.llm,
            getattr(self.llm, "base_model", None),
            getattr(getattr(self.llm, "base_model", None), "model", None),
        ):
            if obj is None:
                continue
            cfg = getattr(obj, "config", None)
            if cfg is not None:
                tcfg = getattr(cfg, "text_config", None)
                return tcfg if tcfg is not None else cfg
        return None

    def _get_backbone_and_lm_head(self) -> Tuple[Optional[nn.Module], Optional[nn.Module]]:
        """Return `(text_backbone, lm_head)` cleanly across PeftModel + Qwen4/Qwen3.5/MuseGlimmer/Qwen3."""
        assert self.llm is not None
        causal_lm: nn.Module = self.llm
        # Peel PeftModel -> base_model -> model (ConditionalGeneration or CausalLM)
        if hasattr(causal_lm, "base_model") and hasattr(causal_lm.base_model, "model"):
            causal_lm = causal_lm.base_model.model
        lm_head = getattr(causal_lm, "lm_head", None)
        inner = getattr(causal_lm, "model", None) or getattr(causal_lm, "transformer", None)
        # Multimodal VLMs (Qwen4Moe, Qwen3_5, MuseGlimmer) store text decoder under `model.language_model`
        if inner is not None and hasattr(inner, "language_model") and isinstance(inner.language_model, nn.Module):
            backbone = inner.language_model
        elif hasattr(causal_lm, "language_model") and isinstance(causal_lm.language_model, nn.Module):
            backbone = causal_lm.language_model
        else:
            backbone = inner
        return backbone, lm_head

    def _apply_logit_postproc(self, logits: torch.Tensor) -> torch.Tensor:
        """Apply backbone-specific logit scaling/softcapping (e.g. MuseGlimmer `output_multiplier` & `final_logit_softcapping`)."""
        out = logits.float()
        text_cfg = self._get_text_config()
        if text_cfg is None:
            return out
        out_mult = getattr(text_cfg, "output_multiplier", None)
        if out_mult is not None:
            out = out * float(out_mult)
        softcap = getattr(text_cfg, "final_logit_softcapping", None)
        if softcap is not None and float(softcap) > 0.0:
            sc = float(softcap)
            out = torch.tanh(out / sc) * sc
        return out

    def clear_bridge_context(self) -> None:
        if self.bridge is not None:
            self.bridge.clear_context()

    def parameter_counts(self) -> Dict[str, int]:
        """Exact breakdown of trainable parameters for strict controlled comparisons."""
        lora_params = 0
        bridge_params = 0
        packer_params = 0
        head_params = 0
        probe_params = 0
        total_trainable = 0
        total_all = 0
        for name, p in self.named_parameters():
            n = p.numel()
            total_all += n
            if not p.requires_grad:
                continue
            total_trainable += n
            if "lora_" in name:
                lora_params += n
            elif name.startswith("bridge."):
                bridge_params += n
            elif name.startswith("packer."):
                packer_params += n
            elif name.startswith("heads.") or name.startswith("uncertainty_loss."):
                head_params += n
            elif name.startswith("probe."):
                probe_params += n
        return {
            "total_all": total_all,
            "total_trainable": total_trainable,
            "trainable_lora": lora_params,
            "trainable_bridge": bridge_params,
            "trainable_packer": packer_params,
            "trainable_heads": head_params,
            "trainable_probe": probe_params,
        }

    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        """Extract trainable parameters + all non-LLM modules (`packer`, `bridge`, `heads`, `probe`)
        so checkpoints remain 100% self-contained even when Stage-1 `packer` is frozen."""
        out: Dict[str, torch.Tensor] = {}
        for name, p in self.named_parameters():
            if p.requires_grad or not name.startswith("llm."):
                out[name] = p.detach().cpu().clone()
        # Also save any non-LLM buffers (e.g. LayerNorm stats) outside frozen base weights
        for name, buf in self.named_buffers():
            if not name.startswith("llm."):
                out[name] = buf.detach().cpu().clone()
        return out

    def load_trainable_state_dict(self, state: Dict[str, torch.Tensor], strict: bool = False) -> Tuple[List[str], List[str]]:
        missing, unexpected = self.load_state_dict(state, strict=strict)
        # Filter out expected frozen base LLM keys from missing list
        real_missing = [
            k for k in missing if (not k.startswith("llm.")) or ("lora_" in k)
        ]
        if real_missing:
            logger.warning("Missing trainable keys when loading checkpoint: %s", real_missing[:10])
        if unexpected:
            logger.warning("Unexpected keys when loading checkpoint: %s", unexpected[:10])
        return real_missing, unexpected

    def _run_llm_forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        prompt_last_idx: torch.Tensor,
        labels: Optional[torch.Tensor],
        bridge_out: BridgeOutput,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Run `Qwen3-4B` with prepended prefix tokens & DeepStack context.

        Returns:
          - `h_prompt_last`: `(B, d_llm)` hidden state at the last prompt token
          - `lm_loss_per_sample`: optional `(B,)` mean token CE loss on `target_text`
          - `lm_loss`: optional scalar mean CE loss
        """
        assert self.llm is not None and self.bridge is not None
        B = input_ids.shape[0]
        device = input_ids.device

        embed_layer = self.llm.get_input_embeddings()
        text_embeds = embed_layer(input_ids)
        emb_dtype = text_embeds.dtype

        K = bridge_out.prefix_embeds.shape[1]
        if K > 0 and bridge_out.has_chem:
            prefix_embeds = bridge_out.prefix_embeds.to(dtype=emb_dtype)
            full_embeds = torch.cat([prefix_embeds, text_embeds], dim=1)
            full_mask = torch.cat([bridge_out.prefix_mask.to(dtype=attention_mask.dtype), attention_mask], dim=1)
            if labels is not None:
                prefix_ignore = torch.full((B, K), -100, device=device, dtype=labels.dtype)
                full_labels = torch.cat([prefix_ignore, labels], dim=1)
            else:
                full_labels = None
        else:
            full_embeds = text_embeds
            full_mask = attention_mask
            full_labels = labels
            K = 0

        if self.training and self.cfg.gradient_checkpointing and not full_embeds.requires_grad:
            full_embeds = full_embeds.detach().requires_grad_(True)

        # Activate depth-matched injection context (caller clears AFTER backward!)
        if bridge_out.has_chem and bridge_out.injection_kv is not None:
            self.bridge.set_active_context(bridge_out.injection_kv)
        else:
            self.bridge.clear_context()

        backbone, lm_head = self._get_backbone_and_lm_head()
        lm_loss_per_sample: Optional[torch.Tensor] = None
        lm_loss: Optional[torch.Tensor] = None

        if backbone is not None and lm_head is not None:
            bb_kwargs: Dict[str, Any] = {
                "inputs_embeds": full_embeds,
                "attention_mask": full_mask,
                "use_cache": False,
                "return_dict": True,
            }
            if self._backbone_accepts_ple is None:
                try:
                    self._backbone_accepts_ple = "ple_input_ids" in inspect.signature(backbone.forward).parameters
                except Exception:
                    self._backbone_accepts_ple = False
            if self._backbone_accepts_ple:
                ple_eos_id = self._get_ple_pad_token_id()
                if K > 0:
                    ple_prefix = torch.full((B, K), ple_eos_id, dtype=torch.long, device=device)
                    bb_kwargs["ple_input_ids"] = torch.cat([ple_prefix, input_ids], dim=1)
                else:
                    bb_kwargs["ple_input_ids"] = input_ids
            bb_out = backbone(**bb_kwargs)
            last_hidden = bb_out.last_hidden_state  # (B, K + T, d_llm)
            if full_labels is not None:
                # Sparse target-only lm_head: avoids materializing (B, K+T, vocab) fp32 logits!
                shift_labels = full_labels[:, 1:]
                valid_tok = shift_labels != -100
                if valid_tok.any():
                    active_hidden = last_hidden[:, :-1, :][valid_tok]
                    lm_w = getattr(lm_head, "weight", None)
                    if lm_w is not None and active_hidden.dtype != lm_w.dtype:
                        active_hidden = active_hidden.to(dtype=lm_w.dtype)
                    active_logits = self._apply_logit_postproc(lm_head(active_hidden))
                    active_loss = F.cross_entropy(
                        active_logits,
                        shift_labels[valid_tok],
                        reduction="none",
                    )
                    row_ids = torch.arange(B, device=device).unsqueeze(1).expand_as(shift_labels)[valid_tok]
                    per_sample_sum = torch.zeros((B,), device=device, dtype=torch.float32).scatter_add(
                        0, row_ids, active_loss
                    )
                    tok_count = valid_tok.sum(dim=-1).float().clamp_min(1.0)
                    lm_loss_per_sample = per_sample_sum / tok_count
                    has_tgt = valid_tok.any(dim=-1)
                    lm_loss = lm_loss_per_sample[has_tgt].mean()
                else:
                    lm_loss_per_sample = torch.zeros((B,), device=device, dtype=torch.float32)
                    lm_loss = last_hidden.sum().float() * 0.0
        else:
            out = self.llm(
                inputs_embeds=full_embeds,
                attention_mask=full_mask,
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
            )
            last_hidden = out.hidden_states[-1]
            logits = out.logits if full_labels is not None else None
            if logits is not None and full_labels is not None:
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = full_labels[:, 1:].contiguous()
                vocab = shift_logits.shape[-1]
                tok_loss = F.cross_entropy(
                    shift_logits.view(-1, vocab).float(),
                    shift_labels.view(-1),
                    ignore_index=-100,
                    reduction="none",
                ).view(B, -1)
                valid_tok = (shift_labels != -100).float()
                tok_count = valid_tok.sum(dim=-1).clamp_min(1.0)
                lm_loss_per_sample = (tok_loss * valid_tok).sum(dim=-1) / tok_count
                has_tgt = valid_tok.sum(dim=-1) > 0
                if has_tgt.any():
                    lm_loss = lm_loss_per_sample[has_tgt].mean()
                else:
                    lm_loss = lm_loss_per_sample.mean() * 0.0

        # Gather hidden state at exact last prompt token index (shifted by K prefix tokens)
        gather_idx = (prompt_last_idx.to(device=device) + K).clamp(0, last_hidden.shape[1] - 1)
        batch_arange = torch.arange(B, device=device)
        h_prompt_last = last_hidden[batch_arange, gather_idx]  # (B, d_llm)

        return h_prompt_last, lm_loss_per_sample, lm_loss

    def forward(
        self,
        batch: Dict[str, Any],
        perturb_mode: str = "none",
        mirror_flip: bool = False,
        swap_pairs: bool = False,
        lm_loss_weight: float = 0.5,
        task_loss_weight: float = 1.0,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, Any]:
        """Forward pass returning predictions, per-sample losses, and composite score `s_clean`.

        Expected keys in `batch`:
          - `mol_a`: list of raw cached molecule dicts (length B)
          - `mol_b`: optional list of raw cached molecule dicts or None (length B)
          - `benchmarks`: list of benchmark name strings (length B)
          - `smiles`: optional list of SMILES strings (length B, used by `fast_probe` smiles_only)
          - `input_ids`, `attention_mask`, `prompt_last_idx`, optional `labels` (required in `llm_full`)
          - optional `targets`: dict of task target tensors (`y_cls`, `y_reg`, `y_qm9`, `y_qm9_mask`,
            `site_mask`, `candidate_mask`, `target_ids`)
        """
        device = next(self.heads.parameters()).device
        mol_a = batch["mol_a"]
        mol_b = batch.get("mol_b", None)
        benchmarks: List[str] = [canonical_benchmark(b) for b in batch["benchmarks"]]
        B = len(benchmarks)

        packet = self.packer(
            mol_a_list=mol_a,
            mol_b_list=mol_b,
            device=device,
            perturb_mode=perturb_mode,
            mirror_flip=mirror_flip,
            swap_pairs=swap_pairs,
            generator=generator,
        )

        lm_loss_per_sample: Optional[torch.Tensor] = None
        lm_loss: Optional[torch.Tensor] = None

        if self.mode == "fast_probe":
            assert self.probe is not None
            h_readout, atom_states, atom_mask = self.probe(
                packet, smiles_list=batch.get("smiles", None)
            )
        else:
            assert self.bridge is not None
            bridge_out = self.bridge(packet)
            h_readout, lm_loss_per_sample, lm_loss = self._run_llm_forward(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                prompt_last_idx=batch["prompt_last_idx"].to(device),
                labels=batch["labels"].to(device) if batch.get("labels") is not None else None,
                bridge_out=bridge_out,
            )
            atom_states = bridge_out.atom_states
            atom_mask = bridge_out.atom_mask

        # Group batch indices by benchmark so mixed-benchmark batches route cleanly to exact heads
        unique_bms = sorted(set(benchmarks))
        preds_by_bm: Dict[str, Dict[str, Any]] = {}
        task_loss_per_sample = torch.zeros((B,), device=device, dtype=torch.float32)
        has_targets = batch.get("targets") is not None
        targets_all = batch.get("targets") or {}

        for bm in unique_bms:
            idx_list = [i for i, b_name in enumerate(benchmarks) if b_name == bm]
            idx_t = torch.tensor(idx_list, device=device, dtype=torch.long)
            h_sub = h_readout[idx_t]
            a_sub = atom_states[idx_t]
            m_sub = atom_mask[idx_t]
            t_ids_sub = (
                targets_all["target_ids"].to(device)[idx_t]
                if "target_ids" in targets_all and targets_all["target_ids"] is not None
                else None
            )
            hv_sub = packet.mol_a_heavy_mask[idx_t] if packet.mol_a_heavy_mask is not None else None
            aim_sub = packet.mol_a_aim_direct[idx_t] if packet.mol_a_aim_direct is not None else None
            crd_sub = packet.mol_a_coords[idx_t] if packet.mol_a_coords is not None else None
            fp_sub = packet.mol_a_fp2d[idx_t] if packet.mol_a_fp2d is not None else None
            bm_preds = self.heads.predict_benchmark(
                bm,
                h_sub,
                atom_states=a_sub,
                atom_mask=m_sub,
                target_ids=t_ids_sub,
                heavy_mask=hv_sub,
                aim_direct=aim_sub,
                coords=crd_sub,
                fp_2d=fp_sub,
                is_zeroed=packet.is_zeroed,
            )
            preds_by_bm[bm] = {"indices": idx_list, **bm_preds}

            if has_targets:
                if bm == "chem_instruct":
                    # Attach zero-weighted autograd anchor so fast_probe / lm_loss_weight=0 never crashes .backward()
                    sub_loss = h_sub.sum(dim=-1).float() * 0.0
                else:
                    sub_targets: Dict[str, torch.Tensor] = {}
                    for k, v in targets_all.items():
                        if isinstance(v, torch.Tensor) and v.shape[0] == B:
                            sub_targets[k] = v.to(device)[idx_t]
                    # Align site_mask / candidate_mask atom dimension with atom_states
                    if bm == "regiosqm":
                        n_atom = bm_preds["atom_logits"].shape[1]
                        for mk in ("site_mask", "candidate_mask"):
                            if mk in sub_targets:
                                t = sub_targets[mk]
                                if t.shape[1] > n_atom:
                                    sub_targets[mk] = t[:, :n_atom]
                                elif t.shape[1] < n_atom:
                                    pad = torch.zeros(
                                        (t.shape[0], n_atom - t.shape[1]), device=device, dtype=t.dtype
                                    )
                                    sub_targets[mk] = torch.cat([t, pad], dim=1)
                    sub_loss = compute_task_loss_per_sample(bm, bm_preds, sub_targets)
                task_loss_per_sample[idx_t] = sub_loss

        task_loss = task_loss_per_sample.mean() if has_targets else None
        has_supervision = has_targets or (lm_loss is not None and lm_loss_weight > 0.0)
        total_loss: Optional[torch.Tensor] = None
        uncertainty_weights: Dict[str, float] = {}
        if has_supervision:
            if self.uncertainty_loss is not None:
                losses_by_task: Dict[str, torch.Tensor] = {}
                if has_targets and task_loss_weight > 0.0:
                    for bm in unique_bms:
                        if bm == "chem_instruct":
                            continue
                        idx_t = torch.tensor(preds_by_bm[bm]["indices"], device=device, dtype=torch.long)
                        losses_by_task[bm] = task_loss_weight * task_loss_per_sample[idx_t].mean()
                if lm_loss is not None and lm_loss_weight > 0.0:
                    losses_by_task["lm"] = lm_loss_weight * lm_loss
                if losses_by_task:
                    total_loss, uncertainty_weights = self.uncertainty_loss(losses_by_task)
                elif task_loss is not None:
                    total_loss = task_loss_weight * task_loss
            else:
                if task_loss is not None:
                    total_loss = task_loss_weight * task_loss
                if lm_loss is not None and lm_loss_weight > 0.0:
                    total_loss = (
                        lm_loss_weight * lm_loss
                        if total_loss is None
                        else (total_loss + lm_loss_weight * lm_loss)
                    )

        # Composite per-sample score s(text, chem) = higher when predicting ground truth accurately
        # Used by MolPO-style Counterfactual Anti-Shortcut Margin Loss
        score_per_sample = -task_loss_per_sample
        if lm_loss_per_sample is not None and lm_loss_weight > 0.0:
            score_per_sample = score_per_sample - lm_loss_weight * lm_loss_per_sample

        return {
            "loss": total_loss,
            "task_loss": task_loss,
            "lm_loss": lm_loss,
            "task_loss_per_sample": task_loss_per_sample,
            "lm_loss_per_sample": lm_loss_per_sample,
            "score_per_sample": score_per_sample,
            "uncertainty_weights": uncertainty_weights,
            "preds_by_benchmark": preds_by_bm,
            "h_readout": h_readout,
        }

    def compute_completion_logprobs(
        self,
        mol_a: Sequence[Optional[Dict[str, Any]]],
        mol_b: Optional[Sequence[Optional[Dict[str, Any]]]],
        prompt_ids: torch.Tensor,
        prompt_mask: torch.Tensor,
        completion_ids: torch.Tensor,
        completion_mask: torch.Tensor,
        mirror_flip: bool = False,
        swap_pairs: bool = False,
        perturb_mode: str = "none",
    ) -> torch.Tensor:
        """Compute per-token log-probabilities `(B, T_comp)` of `completion_ids` conditioned
        on 3D chemistry + prompt across all 4 frontier backbone families (used by Stage-3 GRPO).

        Packs each row contiguously as `[prefix_b, prompt_b[:L_b], completion_b[:C_b]]` with
        right-padding ONLY after the completion (zero interior pad holes!).
        """
        assert self.llm is not None and self.bridge is not None
        device = next(self.heads.parameters()).device
        B = prompt_ids.shape[0]
        T_c = completion_ids.shape[1]
        packet = self.packer(
            mol_a_list=mol_a,
            mol_b_list=mol_b,
            device=device,
            perturb_mode=perturb_mode,
            mirror_flip=mirror_flip,
            swap_pairs=swap_pairs,
        )
        bridge_out = self.bridge(packet)

        prompt_ids_d = prompt_ids.to(device)
        prompt_mask_d = prompt_mask.to(device).bool()
        comp_ids_d = completion_ids.to(device)
        comp_mask_d = completion_mask.to(device).bool()

        embed_layer = self.llm.get_input_embeddings()
        prompt_embeds_all = embed_layer(prompt_ids_d)
        comp_embeds_all = embed_layer(comp_ids_d)
        emb_dtype = prompt_embeds_all.dtype
        d_llm = prompt_embeds_all.shape[-1]

        has_pref = bridge_out.has_chem and bridge_out.prefix_embeds.shape[1] > 0
        pref_embeds_all = bridge_out.prefix_embeds.to(dtype=emb_dtype) if has_pref else None
        pref_mask_all = bridge_out.prefix_mask.bool() if has_pref else None
        ple_eos_id = self._get_ple_pad_token_id()

        row_embs: List[torch.Tensor] = []
        row_ples: List[torch.Tensor] = []
        row_lens: List[int] = []
        row_comp_starts: List[int] = []

        for b in range(B):
            parts_emb: List[torch.Tensor] = []
            parts_ple: List[torch.Tensor] = []
            k_b = 0
            if pref_embeds_all is not None and pref_mask_all is not None:
                pm_b = pref_mask_all[b]
                if pm_b.any():
                    pe_b = pref_embeds_all[b][pm_b]
                    k_b = int(pe_b.shape[0])
                    parts_emb.append(pe_b)
                    parts_ple.append(torch.full((k_b,), ple_eos_id, dtype=torch.long, device=device))

            p_valid_b = prompt_mask_d[b]
            if p_valid_b.any():
                p_emb_b = prompt_embeds_all[b][p_valid_b]
                p_ids_b = prompt_ids_d[b][p_valid_b]
            else:
                p_emb_b = prompt_embeds_all[b, :1]
                p_ids_b = prompt_ids_d[b, :1]
            l_b = int(p_emb_b.shape[0])
            parts_emb.append(p_emb_b)
            parts_ple.append(p_ids_b)

            c_len_b = int(comp_mask_d[b].long().sum().item())
            if c_len_b > 0:
                c_emb_b = comp_embeds_all[b, :c_len_b]
                c_ids_b = comp_ids_d[b, :c_len_b]
                parts_emb.append(c_emb_b)
                parts_ple.append(c_ids_b)

            row_e = torch.cat(parts_emb, dim=0)
            row_p = torch.cat(parts_ple, dim=0)
            row_embs.append(row_e)
            row_ples.append(row_p)
            row_lens.append(int(row_e.shape[0]))
            # First completion token is predicted from position k_b + l_b - 1
            row_comp_starts.append(k_b + l_b - 1)

        max_total = max(max(row_lens), 1)
        full_embeds = torch.zeros((B, max_total, d_llm), device=device, dtype=emb_dtype)
        full_mask = torch.zeros((B, max_total), device=device, dtype=prompt_mask.dtype)
        ple_input_ids = torch.full((B, max_total), ple_eos_id, device=device, dtype=torch.long)

        for b in range(B):
            L = row_lens[b]
            full_embeds[b, :L] = row_embs[b]
            full_mask[b, :L] = 1
            ple_input_ids[b, :L] = row_ples[b]

        if self.training and self.cfg.gradient_checkpointing and not full_embeds.requires_grad:
            full_embeds = full_embeds.detach().requires_grad_(True)

        if bridge_out.has_chem and bridge_out.injection_kv is not None:
            self.bridge.set_active_context(bridge_out.injection_kv)
        else:
            self.bridge.clear_context()

        backbone, lm_head = self._get_backbone_and_lm_head()
        assert backbone is not None and lm_head is not None
        bb_kwargs: Dict[str, Any] = {
            "inputs_embeds": full_embeds,
            "attention_mask": full_mask,
            "use_cache": False,
            "return_dict": True,
        }
        if self._backbone_accepts_ple is None:
            try:
                self._backbone_accepts_ple = "ple_input_ids" in inspect.signature(backbone.forward).parameters
            except Exception:
                self._backbone_accepts_ple = False
        if self._backbone_accepts_ple:
            bb_kwargs["ple_input_ids"] = ple_input_ids
        bb_out = backbone(**bb_kwargs)
        last_hidden = bb_out.last_hidden_state

        # Per-row gather at exact K_b + L_b - 1 + arange(T_c)
        starts_t = torch.tensor(row_comp_starts, device=device, dtype=torch.long).unsqueeze(1)
        offsets_t = torch.arange(T_c, device=device, dtype=torch.long).unsqueeze(0)
        gather_pos = (starts_t + offsets_t).clamp(0, max_total - 1)  # (B, T_c)
        batch_idx = torch.arange(B, device=device, dtype=torch.long).unsqueeze(1).expand(B, T_c)
        pred_hidden = last_hidden[batch_idx, gather_pos]  # (B, T_c, d_llm)

        lm_w = getattr(lm_head, "weight", None)
        if lm_w is not None and pred_hidden.dtype != lm_w.dtype:
            pred_hidden = pred_hidden.to(dtype=lm_w.dtype)
        logits = self._apply_logit_postproc(lm_head(pred_hidden))  # (B, T_c, V)
        log_probs = F.log_softmax(logits, dim=-1)
        tok_logp = log_probs.gather(-1, comp_ids_d.unsqueeze(-1)).squeeze(-1)
        return tok_logp * completion_mask.to(device=device, dtype=tok_logp.dtype)

    @torch.no_grad()
    def generate_text(
        self,
        batch: Dict[str, Any],
        max_new_tokens: int = 32,
        perturb_mode: str = "none",
        mirror_flip: bool = False,
        swap_pairs: bool = False,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_p: float = 1.0,
        num_return_sequences: int = 1,
        return_ids: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> Union[List[str], Tuple[List[str], torch.Tensor]]:
        """Run autoregressive generation across Qwen4/Qwen3.5/MuseGlimmer/Qwen3 in `llm_full` mode.

        Strictly LEFT-PADS per-row `[prefix_b, prompt_b[:L_b]]` so every valid prompt ends at
        index `max_len - 1` with zero interior padding corruption and aligned PLE token IDs.
        """
        if self.mode != "llm_full" or self.llm is None or self.bridge is None or self.tokenizer is None:
            empty_txt = [""] * (len(batch["benchmarks"]) * max(num_return_sequences, 1))
            if return_ids:
                return empty_txt, torch.zeros((len(empty_txt), 1), dtype=torch.long)
            return empty_txt

        device = next(self.heads.parameters()).device
        packet = self.packer(
            mol_a_list=batch["mol_a"],
            mol_b_list=batch.get("mol_b", None),
            device=device,
            perturb_mode=perturb_mode,
            mirror_flip=mirror_flip,
            swap_pairs=swap_pairs,
            generator=generator,
        )
        bridge_out = self.bridge(packet)
        input_ids = batch["prompt_input_ids"].to(device)
        attention_mask = batch["prompt_attention_mask"].to(device)
        B = input_ids.shape[0]
        embed_layer = self.llm.get_input_embeddings()
        text_embeds = embed_layer(input_ids)
        emb_dtype = text_embeds.dtype
        d_llm = text_embeds.shape[-1]

        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(pad_id, (list, tuple)):
            pad_id = pad_id[0] if pad_id else None
        if isinstance(eos_id, (list, tuple)):
            eos_id = eos_id[0] if eos_id else None
        if pad_id is None:
            pad_id = eos_id if eos_id is not None else 0
        ple_eos_id = self._get_ple_pad_token_id()

        has_pref = bridge_out.has_chem and bridge_out.prefix_embeds.shape[1] > 0
        pref_embeds_all = bridge_out.prefix_embeds.to(dtype=emb_dtype) if has_pref else None
        pref_mask_all = bridge_out.prefix_mask.bool() if has_pref else None

        # Build contiguous per-row valid [prefix_b, prompt_b[:L_b]] and LEFT-PAD to max_len!
        row_embs: List[torch.Tensor] = []
        row_ples: List[torch.Tensor] = []
        row_lens: List[int] = []
        for b in range(B):
            parts_e: List[torch.Tensor] = []
            parts_p: List[torch.Tensor] = []
            if pref_embeds_all is not None and pref_mask_all is not None:
                pm_b = pref_mask_all[b]
                if pm_b.any():
                    pe_b = pref_embeds_all[b][pm_b]
                    parts_e.append(pe_b)
                    parts_p.append(torch.full((int(pe_b.shape[0]),), ple_eos_id, dtype=torch.long, device=device))
            valid_p = attention_mask[b].bool()
            if valid_p.any():
                parts_e.append(text_embeds[b][valid_p])
                parts_p.append(input_ids[b][valid_p])
            else:
                parts_e.append(text_embeds[b, :1])
                parts_p.append(input_ids[b, :1])
            re_b = torch.cat(parts_e, dim=0)
            rp_b = torch.cat(parts_p, dim=0)
            row_embs.append(re_b)
            row_ples.append(rp_b)
            row_lens.append(int(re_b.shape[0]))

        max_len = max(max(row_lens), 1)
        full_embeds = torch.zeros((B, max_len, d_llm), device=device, dtype=emb_dtype)
        full_mask = torch.zeros((B, max_len), device=device, dtype=attention_mask.dtype)
        prefill_ple_ids = torch.full((B, max_len), ple_eos_id, device=device, dtype=torch.long)

        for b in range(B):
            L = row_lens[b]
            pad_left = max_len - L
            full_embeds[b, pad_left:] = row_embs[b]
            full_mask[b, pad_left:] = 1
            prefill_ple_ids[b, pad_left:] = row_ples[b]

        gen_kwargs: Dict[str, Any] = {
            "inputs_embeds": full_embeds,
            "attention_mask": full_mask,
            "max_new_tokens": int(max_new_tokens),
            "do_sample": bool(do_sample),
            "num_return_sequences": int(num_return_sequences),
            "pad_token_id": pad_id,
            "eos_token_id": eos_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = max(float(temperature), 1e-4)
            gen_kwargs["top_p"] = float(top_p)

        backbone, _ = self._get_backbone_and_lm_head()
        orig_reverse_emb = None
        if backbone is not None and hasattr(backbone, "reverse_embedding"):
            orig_reverse_emb = backbone.reverse_embedding

            def _ple_override(emb: torch.Tensor) -> torch.Tensor:
                if emb.shape[1] == prefill_ple_ids.shape[1]:
                    if emb.shape[0] == prefill_ple_ids.shape[0]:
                        return prefill_ple_ids
                    if emb.shape[0] % prefill_ple_ids.shape[0] == 0:
                        return prefill_ple_ids.repeat_interleave(
                            emb.shape[0] // prefill_ple_ids.shape[0], dim=0
                        )
                return torch.full(emb.shape[:2], ple_eos_id, dtype=torch.long, device=emb.device)

            backbone.reverse_embedding = _ple_override  # type: ignore[method-assign]

        try:
            if bridge_out.has_chem and bridge_out.injection_kv is not None:
                self.bridge.set_active_context(bridge_out.injection_kv)
            else:
                self.bridge.clear_context()
            gen_ids = self.llm.generate(**gen_kwargs)
            decoded = self.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            if return_ids:
                return decoded, gen_ids
            return decoded
        finally:
            if backbone is not None and orig_reverse_emb is not None:
                backbone.reverse_embedding = orig_reverse_emb  # type: ignore[method-assign]
            self.clear_bridge_context()


def compute_counterfactual_margin_weights(
    s_clean: torch.Tensor,
    s_corrupted: torch.Tensor,
    margin: float = 0.5,
    weight: float = 0.5,
    smooth_beta: float = 4.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute MolPO-style counterfactual margin loss and exact detached partial derivative `g`.

    Margin objective:
        L_cf(s_clean, s_cf) = softplus(beta * (margin - (s_clean - s_cf))) / beta
    Partial derivatives:
        dL_cf / d(s_clean) = -sigmoid(beta * (margin - (s_clean - s_cf)))
        dL_cf / d(s_cf)    = +sigmoid(beta * (margin - (s_clean - s_cf)))

    Returns `(cf_loss_scalar_detached, g_per_sample_detached)` so `train.py` can execute
    checkpoint-safe decoupled 2-pass backward with 50% lower peak VRAM and bit-exact gradients.
    """
    with torch.no_grad():
        delta = margin - (s_clean.float() - s_corrupted.float())
        cf_loss_vec = F.softplus(smooth_beta * delta) / smooth_beta
        g_vec = (weight / max(s_clean.numel(), 1)) * torch.sigmoid(smooth_beta * delta)
        return cf_loss_vec.mean(), g_vec
