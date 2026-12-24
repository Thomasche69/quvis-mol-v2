"""Differentiable Chiral SE(3) Scalarization & Mathematical Symmetry Test Suite.

Implements `ChiralSE3Scalarizer`, which maps O(3)-equivariant quantum/electronic
irreps (h_l0: 0e, h_l1: 1o, optional h_l2: 2e) and 3D atomic coordinates into
strictly SO(3)-invariant, reflection-sensitive (chiral SE(3)) atomic features
without any stereocenter-detector heuristics.

Mathematical Guarantees (verified analytically & numerically by
`verify_chiral_symmetry`):
  - Under proper rotations R in SO(3) (det(R) = +1):
      Every output block is strictly invariant: f(R * X) == f(X).
  - Under improper reflections Q in O(3) \\ SO(3) (det(Q) = -1, e.g. P = -I or
    mirror plane M_z = diag(1, 1, -1)):
      (a) Parity-even block (0e) is strictly invariant: f_0e(Q * X) == +f_0e(X).
      (b) Parity-odd pseudoscalar block (0o) flips sign exactly:
          f_0o(Q * X) == -f_0o(X).
      (c) Right-handed local Gram-Schmidt frame F_i = [e_1, e_2, e_1 x e_2] in SO(3)
          yields lossless SE(3)-invariant directional coordinates where the third
          (axial) axis flips sign under reflection.
      (d) Pairwise non-local frame transitions F_i F_j^T, relative displacements
          F_i r_ij, and signed neighbor triple products (e_{i,a} x e_{j,a}) . r_hat_ij
          capture axial biaryl twist, non-local sterics, and pi-stacking geometry.
"""

from __future__ import annotations

import argparse
import json
import math
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root-mean-square normalization without mean subtraction.

    Crucially, RMSNorm(-x) == -RMSNorm(x) (strictly odd function), so applying it
    to parity-odd pseudoscalars preserves exact reflection antisymmetry.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] == 0:
            return x
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight


class GaussianRBF(nn.Module):
    """Smooth Gaussian radial basis expansion over interatomic distances (0e)."""

    def __init__(self, num_rbf: int = 8, r_min: float = 0.5, r_max: float = 5.0) -> None:
        super().__init__()
        centers = torch.linspace(r_min, r_max, num_rbf)
        width = (r_max - r_min) / max(num_rbf - 1, 1)
        gamma = 1.0 / max(width * width, 1e-6)
        self.register_buffer("centers", centers)
        self.register_buffer("gamma", torch.tensor(gamma, dtype=torch.float32))

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        diff = dist.unsqueeze(-1) - self.centers
        return torch.exp(-self.gamma * diff.pow(2))


def _smooth_norm(v: torch.Tensor, dim: int = -1, eps: float = 1e-6, keepdim: bool = False) -> torch.Tensor:
    """C^infty smooth Euclidean norm: sqrt(||v||^2 + eps^2) - eps.

    Strictly O(3)-invariant, zero at v=0, and differentiable everywhere.
    """
    return torch.sqrt(v.pow(2).sum(dim=dim, keepdim=keepdim) + eps * eps) - eps


def _safe_normalize(v: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    """O(3)-equivariant smooth unit normalization safe at v == 0."""
    denom = torch.sqrt(v.pow(2).sum(dim=dim, keepdim=True) + eps * eps)
    return v / denom


def _cosine_cutoff(dist: torch.Tensor, cutoff: float) -> torch.Tensor:
    """Smooth C^1 Behler-Parrinello cosine cutoff envelope in [0, 1]."""
    u = torch.clamp(dist / cutoff, min=0.0, max=1.0)
    env = 0.5 * (1.0 + torch.cos(math.pi * u))
    return torch.where(dist < cutoff, env, torch.zeros_like(env))


def _build_batched_knn(
    coords: torch.Tensor,
    batch: Optional[torch.Tensor],
    knn: int,
    cutoff: float,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute strictly intra-molecule k-NN graph for batched variable-size molecules.

    Never allows cross-molecule neighbors, handles single-atom molecules cleanly,
    and avoids O(N_total^2) memory by packing per-molecule into (B, N_max, 3).

    Returns:
        nbr_idx:  (N, K) global atom indices of neighbors (clamped to valid range).
        nbr_mask: (N, K) boolean mask of valid intra-molecule neighbors within cutoff.
        nbr_dist: (N, K) Euclidean distances d_ij (0.0 for masked entries).
        nbr_vec:  (N, K, 3) raw displacement vectors r_ij = x_j - x_i (0 for masked).
        nbr_unit: (N, K, 3) unit displacement vectors r_hat_ij (0 for masked).
    """
    n_atoms = coords.shape[0]
    device = coords.device
    dtype = coords.dtype

    if n_atoms == 0 or knn <= 0:
        return (
            torch.zeros((n_atoms, knn), dtype=torch.long, device=device),
            torch.zeros((n_atoms, knn), dtype=torch.bool, device=device),
            torch.zeros((n_atoms, knn), dtype=dtype, device=device),
            torch.zeros((n_atoms, knn, 3), dtype=dtype, device=device),
            torch.zeros((n_atoms, knn, 3), dtype=dtype, device=device),
        )

    if batch is None:
        inv_batch = torch.zeros(n_atoms, dtype=torch.long, device=device)
        counts = torch.tensor([n_atoms], dtype=torch.long, device=device)
        n_mols = 1
    else:
        _, inv_batch, counts = torch.unique(
            batch.to(device=device, dtype=torch.long),
            sorted=True,
            return_inverse=True,
            return_counts=True,
        )
        n_mols = int(counts.shape[0])

    max_n = int(counts.max().item())

    # Map each atom to its local position (0..count_b-1) inside its molecule.
    order = torch.argsort(inv_batch, stable=True)
    sorted_batch = inv_batch[order]
    mol_offsets = torch.zeros(n_mols, dtype=torch.long, device=device)
    if n_mols > 1:
        mol_offsets[1:] = torch.cumsum(counts[:-1], dim=0)
    local_pos_sorted = torch.arange(n_atoms, device=device) - mol_offsets[sorted_batch]

    # Pack into (B, N_max, 3) dense tensor.
    coords_pad = torch.zeros((n_mols, max_n, 3), dtype=dtype, device=device)
    valid_pad = torch.zeros((n_mols, max_n), dtype=torch.bool, device=device)
    global_idx_pad = torch.zeros((n_mols, max_n), dtype=torch.long, device=device)

    coords_pad[sorted_batch, local_pos_sorted] = coords[order]
    valid_pad[sorted_batch, local_pos_sorted] = True
    global_idx_pad[sorted_batch, local_pos_sorted] = order

    # Pairwise displacement r_ij = x_j - x_i & distance within each molecule: (B, N_max, N_max, 3)
    diff = coords_pad.unsqueeze(1) - coords_pad.unsqueeze(2)
    dist_sq = diff.pow(2).sum(dim=-1)
    dist = torch.sqrt(dist_sq + eps * eps) - eps  # smooth, 0 on diagonal

    # Mask invalid atoms and self edges.
    eye = torch.eye(max_n, dtype=torch.bool, device=device).unsqueeze(0)
    pair_valid = valid_pad.unsqueeze(1) & valid_pad.unsqueeze(2) & (~eye)

    inf_dist = torch.full_like(dist, 1e9)
    dist_masked = torch.where(pair_valid, dist, inf_dist)

    k_eff = min(knn, max_n)
    topk_dist, topk_local = torch.topk(dist_masked, k=k_eff, dim=-1, largest=False, sorted=True)

    # Gather global indices & displacement vectors for top-k neighbors.
    # topk_local: (B, N_max, k_eff)
    b_idx = torch.arange(n_mols, device=device).view(n_mols, 1, 1).expand(n_mols, max_n, k_eff)
    i_idx = torch.arange(max_n, device=device).view(1, max_n, 1).expand(n_mols, max_n, k_eff)

    topk_global = global_idx_pad[b_idx, topk_local]
    topk_vec = diff[b_idx, i_idx, topk_local]
    topk_valid = pair_valid[b_idx, i_idx, topk_local] & (topk_dist < cutoff)

    # Pad to knn if max_n < knn.
    if k_eff < knn:
        pad_k = knn - k_eff
        topk_global = F.pad(topk_global, (0, pad_k), value=0)
        topk_dist = F.pad(topk_dist, (0, pad_k), value=cutoff)
        topk_vec = F.pad(topk_vec, (0, 0, 0, pad_k), value=0.0)
        topk_valid = F.pad(topk_valid, (0, pad_k), value=False)

    # Scatter back to original atom order (N, K, ...).
    nbr_idx = torch.zeros((n_atoms, knn), dtype=torch.long, device=device)
    nbr_mask = torch.zeros((n_atoms, knn), dtype=torch.bool, device=device)
    nbr_dist = torch.zeros((n_atoms, knn), dtype=dtype, device=device)
    nbr_vec = torch.zeros((n_atoms, knn, 3), dtype=dtype, device=device)

    nbr_idx[order] = topk_global[sorted_batch, local_pos_sorted]
    nbr_mask[order] = topk_valid[sorted_batch, local_pos_sorted]
    nbr_dist[order] = torch.where(
        topk_valid[sorted_batch, local_pos_sorted],
        topk_dist[sorted_batch, local_pos_sorted],
        torch.zeros_like(topk_dist[sorted_batch, local_pos_sorted]),
    )
    nbr_vec[order] = torch.where(
        topk_valid[sorted_batch, local_pos_sorted].unsqueeze(-1),
        topk_vec[sorted_batch, local_pos_sorted],
        torch.zeros_like(topk_vec[sorted_batch, local_pos_sorted]),
    )

    nbr_unit = torch.where(
        nbr_mask.unsqueeze(-1),
        _safe_normalize(nbr_vec, dim=-1, eps=eps),
        torch.zeros_like(nbr_vec),
    )
    return nbr_idx, nbr_mask, nbr_dist, nbr_vec, nbr_unit


class ChiralSE3Scalarizer(nn.Module):
    """Differentiable Chiral SE(3) Scalarizer for O(3)-equivariant irreps.

    Works seamlessly with both MACE atomic irreps (0e, 1o, 2e) and PET-rho-OMol25
    atom-centered electron-density multipoles (rho_l0, rho_l1, rho_l2), as well as
    scalar-only baselines when `scalar_only=True`.

    Computes four strictly SO(3)-invariant feature blocks:
      (a) Parity-Even Invariants (0e):
            h_l0, ||h_l1||, <W_a h_l1, W_b h_l1>, ||h_l2||, <W_2a h_l2, W_2b h_l2>.
      (b) Parity-Odd Pseudoscalars (0o):
            Learned triple products det([u_k, v_k, w_k]) = u_k . (v_k x w_k) from
            projected l=1 irreps AND mixed l=1 x neighbor displacement vectors r_ij.
      (c) Right-Handed Local Gram-Schmidt Frame Scalarization (F_i in SO(3)):
            Smooth differentiable orthonormal frame F_i = [e_1, e_2, e_1 x e_2]
            per atom (with smooth neighbor-vector degenerate-frame fallback),
            projecting l=1 irreps via einsum("ncj,nkj->nck", h_l1_proj, F_i).
      (d) Pairwise Non-Local Frame Transitions & Signed Geometry (F_i F_j^T):
            Over k-NN spatial neighbors within cutoff, aggregates tr(F_i F_j^T),
            full frame transition matrix F_i F_j^T, relative displacements F_i r_ij,
            and signed neighbor dihedral triple products (e_{i,a} x e_{j,a}) . r_hat_ij.
    """

    def __init__(
        self,
        c0: int,
        c1: int = 0,
        c2: int = 0,
        out_dim: int = 256,
        n_dot_pairs: int = 64,
        n_pseudoscalars: int = 64,
        n_geo_pseudoscalars: int = 32,
        frame_proj_channels: int = 64,
        transition_hidden_dim: int = 64,
        knn: int = 8,
        cutoff: float = 5.0,
        num_rbf: int = 8,
        use_pseudoscalars: bool = True,
        use_local_frames: bool = True,
        use_frame_transitions: bool = True,
        scalar_only: bool = False,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.c0 = int(c0)
        self.c1 = int(c1)
        self.c2 = int(c2)
        self.out_dim = int(out_dim)
        self.knn = int(knn)
        self.cutoff = float(cutoff)
        self.num_rbf = int(num_rbf)
        self.eps = float(eps)

        self.scalar_only = bool(scalar_only) or (self.c1 == 0)
        self.use_pseudoscalars = (not self.scalar_only) and bool(use_pseudoscalars)
        self.use_local_frames = (not self.scalar_only) and bool(use_local_frames)
        self.use_frame_transitions = (not self.scalar_only) and bool(use_frame_transitions)
        self._needs_frames = self.use_local_frames or self.use_frame_transitions
        self._needs_knn = self.use_pseudoscalars or self._needs_frames

        self.n_dot_pairs = 0 if self.scalar_only else int(n_dot_pairs)
        self.n_l2_dot_pairs = 0 if (self.scalar_only or self.c2 == 0) else min(32, self.c2)
        self.n_pseudoscalars = int(n_pseudoscalars) if self.use_pseudoscalars else 0
        self.n_geo_pseudoscalars = int(n_geo_pseudoscalars) if self.use_pseudoscalars else 0
        self.frame_proj_channels = int(frame_proj_channels) if self.use_local_frames else 0
        self.transition_hidden_dim = int(transition_hidden_dim) if self.use_frame_transitions else 0

        # ------------------------------------------------------------------
        # Block (a): Parity-Even (0e) Invariant Parameters
        # ------------------------------------------------------------------
        if not self.scalar_only:
            # Bias-free channel projections strictly preserve 1o equivariance.
            self.dot_a = nn.Linear(self.c1, self.n_dot_pairs, bias=False)
            self.dot_b = nn.Linear(self.c1, self.n_dot_pairs, bias=False)
            if self.c2 > 0:
                self.l2_dot_a = nn.Linear(self.c2, self.n_l2_dot_pairs, bias=False)
                self.l2_dot_b = nn.Linear(self.c2, self.n_l2_dot_pairs, bias=False)
            else:
                self.l2_dot_a = None
                self.l2_dot_b = None
        else:
            self.dot_a = None
            self.dot_b = None
            self.l2_dot_a = None
            self.l2_dot_b = None

        self.even_dim = self.c0
        if not self.scalar_only:
            self.even_dim += self.c1 + self.n_dot_pairs
            if self.c2 > 0:
                self.even_dim += self.c2 + self.n_l2_dot_pairs

        # ------------------------------------------------------------------
        # Shared Neighbor Radial Basis & Learned O(3)-Invariant Neighbor Gates
        # ------------------------------------------------------------------
        if self._needs_knn:
            self.rbf = GaussianRBF(num_rbf=self.num_rbf, r_min=0.5, r_max=self.cutoff)
            # Number of learned polar neighbor summary vectors needed:
            #   - 2 for local frame fallback (a_nbr, b_nbr) if frames are active
            #   - 2 * n_geo_pseudoscalars for mixed l=1 x r_ij pseudoscalars
            self._n_nbr_frame_vecs = 2 if self._needs_frames else 0
            self._n_nbr_geo_vecs = 2 * self.n_geo_pseudoscalars if self.use_pseudoscalars else 0
            self._n_nbr_vecs = self._n_nbr_frame_vecs + self._n_nbr_geo_vecs

            # Strictly 0e scalar edge gate: maps (h_l0_j, RBF(d_ij)) -> scalar weights
            gate_in = self.c0 + self.num_rbf
            gate_hid = min(128, max(32, self._n_nbr_vecs))
            self.nbr_gate_mlp = nn.Sequential(
                nn.LayerNorm(gate_in),
                nn.Linear(gate_in, gate_hid),
                nn.SiLU(),
                nn.Linear(gate_hid, self._n_nbr_vecs),
            )
        else:
            self.rbf = None
            self._n_nbr_frame_vecs = 0
            self._n_nbr_geo_vecs = 0
            self._n_nbr_vecs = 0
            self.nbr_gate_mlp = None

        # ------------------------------------------------------------------
        # Block (b): Parity-Odd Pseudoscalars (0o) Parameters
        # ------------------------------------------------------------------
        if self.use_pseudoscalars:
            # Pure l=1 irrep triple products: det([u_k, v_k, w_k])
            self.ps_u = nn.Linear(self.c1, self.n_pseudoscalars, bias=False)
            self.ps_v = nn.Linear(self.c1, self.n_pseudoscalars, bias=False)
            self.ps_w = nn.Linear(self.c1, self.n_pseudoscalars, bias=False)
            # Mixed l=1 x neighbor displacement triple products:
            #   mix1: det([irrep_1, nbr_a, nbr_b])
            #   mix2: det([irrep_2, irrep_3, nbr_a])
            self.geo_u1 = nn.Linear(self.c1, self.n_geo_pseudoscalars, bias=False)
            self.geo_u2 = nn.Linear(self.c1, self.n_geo_pseudoscalars, bias=False)
            self.geo_u3 = nn.Linear(self.c1, self.n_geo_pseudoscalars, bias=False)
            # Each triple product emits BOTH angular normalized in [-1, 1] and
            # asinh-stabilized raw signed volume -> 2x channels.
            self.pseudoscalar_dim = 2 * self.n_pseudoscalars + 4 * self.n_geo_pseudoscalars
        else:
            self.ps_u = self.ps_v = self.ps_w = None
            self.geo_u1 = self.geo_u2 = self.geo_u3 = None
            self.pseudoscalar_dim = 0

        # ------------------------------------------------------------------
        # Block (c): Right-Handed Local Gram-Schmidt Frame Scalarization
        # ------------------------------------------------------------------
        if self._needs_frames:
            # Learned primary & secondary polar vectors (bias=False for exact 1o)
            self.frame_a = nn.Linear(self.c1, 1, bias=False)
            self.frame_b = nn.Linear(self.c1, 1, bias=False)
            # Smooth degeneracy-fallback scale threshold tau (strictly positive)
            self.frame_fallback_tau = 0.05
        else:
            self.frame_a = None
            self.frame_b = None

        if self.use_local_frames:
            self.frame_val_proj = nn.Linear(self.c1, self.frame_proj_channels, bias=False)
            self.frame_dim = self.frame_proj_channels * 3
        else:
            self.frame_val_proj = None
            self.frame_dim = 0

        # ------------------------------------------------------------------
        # Block (d): Pairwise Non-Local Frame Transitions & Signed Geometry
        # ------------------------------------------------------------------
        if self.use_frame_transitions:
            # Per-edge SO(3)-invariant features:
            #   RBF(d_ij) [num_rbf]
            #   + tr(F_i F_j^T) [1]
            #   + flat(F_i F_j^T) [9]
            #   + F_i @ r_hat_ij [3]
            #   + F_i @ (r_ij / cutoff) [3]
            #   + signed dihedral triple products (e_{i,1} x e_{j,1}) . r_hat_ij
            #     and (e_{i,2} x e_{j,2}) . r_hat_ij [2]
            edge_feat_dim = self.num_rbf + 1 + 9 + 3 + 3 + 2
            self.transition_edge_mlp = nn.Sequential(
                nn.Linear(edge_feat_dim, self.transition_hidden_dim),
                nn.SiLU(),
                nn.Linear(self.transition_hidden_dim, self.transition_hidden_dim),
            )
            # Both weighted-mean and weighted-sum pooling -> 2 * transition_hidden_dim
            self.transition_dim = 2 * self.transition_hidden_dim
        else:
            self.transition_edge_mlp = None
            self.transition_dim = 0

        # ------------------------------------------------------------------
        # Per-Block Parity-Safe Normalizers & Final Fusion Head
        # ------------------------------------------------------------------
        # Use smooth Lipschitz floor (>= 1e-2) on parity-odd RMSNorms so planar
        # achiral atoms (where 0o == 0) never trigger 1/eps = 1e6 gradient spikes.
        rms_eps = max(self.eps, 1e-2)
        self.even_norm = nn.LayerNorm(self.even_dim) if self.even_dim > 0 else None
        self.pseudo_norm = RMSNorm(self.pseudoscalar_dim, eps=rms_eps) if self.pseudoscalar_dim > 0 else None
        self.frame_norm = RMSNorm(self.frame_dim, eps=rms_eps) if self.frame_dim > 0 else None
        self.trans_norm = RMSNorm(self.transition_dim, eps=rms_eps) if self.transition_dim > 0 else None

        self.raw_dim = self.even_dim + self.pseudoscalar_dim + self.frame_dim + self.transition_dim
        fuse_hid = max(self.out_dim, min(512, self.raw_dim))
        self.fusion_head = nn.Sequential(
            nn.Linear(self.raw_dim, fuse_hid),
            nn.SiLU(),
            nn.LayerNorm(fuse_hid),
            nn.Linear(fuse_hid, self.out_dim),
        )

    @property
    def component_dims(self) -> Dict[str, int]:
        return {
            "even_0e": self.even_dim,
            "pseudoscalars_0o": self.pseudoscalar_dim,
            "frame_proj": self.frame_dim,
            "frame_transitions": self.transition_dim,
            "raw_total": self.raw_dim,
            "out": self.out_dim,
        }

    @staticmethod
    def _linear_on_channels(x: torch.Tensor, linear: nn.Linear) -> torch.Tensor:
        """Apply a bias-free nn.Linear along channel dim 1 of shape (N, C, M).

        Preserves exact O(3) equivariance along the last (spatial/magnetic) dim M.
        """
        # x: (N, C, M) -> (N, M, C) -> linear -> (N, M, K) -> (N, K, M)
        return linear(x.transpose(1, 2)).transpose(1, 2)

    @staticmethod
    def _triple_product_pair(
        u: torch.Tensor,
        v: torch.Tensor,
        w: torch.Tensor,
        eps: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute exact parity-odd scalar triple products det([u, v, w]).

        Args:
            u, v, w: (N, K, 3) polar vectors (1o).
        Returns:
            ang: (N, K) scale-free angular triple product in [-1, 1] (0o).
            raw: (N, K) asinh-stabilized signed volume (0o).
        """
        vol = (u * torch.cross(v, w, dim=-1)).sum(dim=-1)
        # Smooth Lipschitz floor (>= 1e-2) prevents 1/eps = 1e6 gradient spikes on
        # symmetric/terminal atoms while preserving exact SO(3) invariance & 0o odd parity.
        n_eps = max(float(eps), 1e-2)
        denom = (
            torch.sqrt(u.pow(2).sum(dim=-1) + n_eps * n_eps)
            * torch.sqrt(v.pow(2).sum(dim=-1) + n_eps * n_eps)
            * torch.sqrt(w.pow(2).sum(dim=-1) + n_eps * n_eps)
        )
        ang = vol / denom
        raw = torch.asinh(vol)
        return ang, raw

    def _compute_neighbor_vectors(
        self,
        h_l0: torch.Tensor,
        nbr_idx: torch.Tensor,
        nbr_mask: torch.Tensor,
        nbr_dist: torch.Tensor,
        nbr_unit: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Aggregate O(3)-equivariant polar neighbor vectors (1o) per atom."""
        assert self.rbf is not None and self.nbr_gate_mlp is not None
        cutoff_w = _cosine_cutoff(nbr_dist, self.cutoff) * nbr_mask.to(h_l0.dtype)  # (N, K)
        rbf_ij = self.rbf(nbr_dist)  # (N, K, num_rbf)
        h0_j = h_l0[nbr_idx]  # (N, K, C0)
        gate_in = torch.cat([h0_j, rbf_ij], dim=-1)
        # Strictly 0e scalar weights modulated by smooth cutoff
        alpha = self.nbr_gate_mlp(gate_in) * cutoff_w.unsqueeze(-1)  # (N, K, M)
        # Weighted sum of unit displacement vectors -> strictly 1o polar vectors (N, M, 3)
        denom = cutoff_w.sum(dim=-1, keepdim=True).unsqueeze(-1) + self.eps
        nbr_vecs = torch.einsum("nkm,nkj->nmj", alpha, nbr_unit) / denom
        return nbr_vecs, cutoff_w

    def _build_local_frames(
        self,
        h_l1: torch.Tensor,
        nbr_frame_vecs: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Construct smooth right-handed orthonormal local frames F_i in SO(3).

        Returns:
            F: (N, 3, 3) where row k is basis vector e_{i,k} in R^3:
                 F[:, 0, :] = e_1 (polar, 1o)
                 F[:, 1, :] = e_2 (polar, 1o)
                 F[:, 2, :] = e_3 = e_1 x e_2 (axial, 1e)
        """
        assert self.frame_a is not None and self.frame_b is not None
        a_irrep = self._linear_on_channels(h_l1, self.frame_a).squeeze(1)  # (N, 3)
        b_irrep = self._linear_on_channels(h_l1, self.frame_b).squeeze(1)  # (N, 3)

        tau_sq = self.frame_fallback_tau * self.frame_fallback_tau

        if nbr_frame_vecs is not None:
            a_nbr = nbr_frame_vecs[:, 0, :]
            b_nbr = nbr_frame_vecs[:, 1, :]
            # Strictly O(3)-invariant smooth degeneracy gate
            g1 = tau_sq / (a_irrep.pow(2).sum(dim=-1, keepdim=True) + tau_sq)
            a_vec = a_irrep + g1 * a_nbr
        else:
            a_vec = a_irrep

        f_eps = max(self.eps, 1e-2)
        e1 = _safe_normalize(a_vec, dim=-1, eps=f_eps)

        # Gram-Schmidt orthogonalization of b against e1
        b_perp_irrep = b_irrep - (b_irrep * e1).sum(dim=-1, keepdim=True) * e1
        if nbr_frame_vecs is not None:
            b_perp_nbr = b_nbr - (b_nbr * e1).sum(dim=-1, keepdim=True) * e1
            g2 = tau_sq / (b_perp_irrep.pow(2).sum(dim=-1, keepdim=True) + tau_sq)
            b_perp = b_perp_irrep + g2 * b_perp_nbr
        else:
            b_perp = b_perp_irrep

        e2 = _safe_normalize(b_perp, dim=-1, eps=f_eps)
        e3 = torch.cross(e1, e2, dim=-1)
        return torch.stack([e1, e2, e3], dim=1)  # (N, 3, 3)

    def forward(
        self,
        h_l0: torch.Tensor,
        h_l1: Optional[torch.Tensor] = None,
        h_l2: Optional[torch.Tensor] = None,
        coords: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
        return_components: bool = False,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """Forward pass computing chiral SE(3)-invariant atomic representations.

        Args:
            h_l0: (N, C0) even-parity scalar irreps (0e).
            h_l1: Optional (N, C1, 3) odd-parity vector irreps (1o) in Cartesian (x, y, z).
            h_l2: Optional (N, C2, 5) even-parity rank-2 spherical tensors (2e).
            coords: Optional (N, 3) atomic coordinates in Angstroms.
            batch: Optional (N,) integer molecule index tensor.
            return_components: If True, return a dict containing `"out"` and every
                intermediate symmetry block (`"even_0e"`, `"pseudoscalars_0o"`,
                `"frame_proj"`, `"frame_transitions"`, `"frames"`).
        """
        # Disable outer AMP autocast (fp16/bf16) so all geometric/chiral contractions,
        # eps^2=1e-12 smooth norms, Gram-Schmidt frames, and triple products run in true float32.
        # Under fp16 autocast (e.g. T4), nn.Linear outputs fp16 where eps^2=1e-12 underflows to 0 -> NaN.
        autocast_dev = "cuda" if h_l0.device.type == "cuda" else "cpu"
        with torch.amp.autocast(device_type=autocast_dev, enabled=False):
            return self._forward_fp32(
                h_l0=h_l0,
                h_l1=h_l1,
                h_l2=h_l2,
                coords=coords,
                batch=batch,
                return_components=return_components,
            )

    def _forward_fp32(
        self,
        h_l0: torch.Tensor,
        h_l1: Optional[torch.Tensor] = None,
        h_l2: Optional[torch.Tensor] = None,
        coords: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
        return_components: bool = False,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        # Perform all geometric/chiral contractions in float32 for numerical accuracy.
        h0 = h_l0.to(torch.float32)
        n_atoms = h0.shape[0]
        device = h0.device

        if not self.scalar_only:
            if h_l1 is None:
                raise ValueError("h_l1 is required when scalar_only=False.")
            h1 = h_l1.to(torch.float32)
            if h1.ndim != 3 or h1.shape[0] != n_atoms or h1.shape[1] != self.c1 or h1.shape[2] != 3:
                raise ValueError(
                    f"Expected h_l1 shape ({n_atoms}, {self.c1}, 3), got {tuple(h1.shape)}"
                )
        else:
            h1 = None

        if (not self.scalar_only) and self.c2 > 0:
            if h_l2 is None:
                h2 = torch.zeros((n_atoms, self.c2, 5), dtype=torch.float32, device=device)
            else:
                h2 = h_l2.to(torch.float32)
                if h2.ndim != 3 or h2.shape[0] != n_atoms or h2.shape[1] != self.c2 or h2.shape[2] != 5:
                    raise ValueError(
                        f"Expected h_l2 shape ({n_atoms}, {self.c2}, 5), got {tuple(h2.shape)}"
                    )
        else:
            h2 = None

        # ==================================================================
        # Block (a): Parity-Even Invariants (0e — strictly O(3)-invariant)
        # ==================================================================
        even_parts: List[torch.Tensor] = [h0]
        if not self.scalar_only:
            assert h1 is not None and self.dot_a is not None and self.dot_b is not None
            l1_norms = _smooth_norm(h1, dim=-1, eps=self.eps)  # (N, C1)
            va = self._linear_on_channels(h1, self.dot_a)  # (N, K_dot, 3)
            vb = self._linear_on_channels(h1, self.dot_b)  # (N, K_dot, 3)
            l1_dots = torch.asinh((va * vb).sum(dim=-1))  # (N, K_dot), strictly 0e
            even_parts.extend([l1_norms, l1_dots])

            if h2 is not None and self.l2_dot_a is not None and self.l2_dot_b is not None:
                l2_norms = _smooth_norm(h2, dim=-1, eps=self.eps)  # (N, C2)
                t2a = self._linear_on_channels(h2, self.l2_dot_a)  # (N, K2, 5)
                t2b = self._linear_on_channels(h2, self.l2_dot_b)  # (N, K2, 5)
                l2_dots = torch.asinh((t2a * t2b).sum(dim=-1))  # (N, K2), strictly 0e
                even_parts.extend([l2_norms, l2_dots])

        even_0e = torch.cat(even_parts, dim=-1)  # (N, even_dim)

        # ==================================================================
        # Intra-Molecule k-NN Graph & Polar Neighbor Summary Vectors
        # ==================================================================
        nbr_idx = nbr_mask = nbr_dist = nbr_vec = nbr_unit = cutoff_w = None
        nbr_frame_vecs = nbr_geo_vecs = None

        if self._needs_knn and coords is not None:
            coords_f32 = coords.to(device=device, dtype=torch.float32)
            nbr_idx, nbr_mask, nbr_dist, nbr_vec, nbr_unit = _build_batched_knn(
                coords_f32, batch=batch, knn=self.knn, cutoff=self.cutoff, eps=self.eps
            )
            nbr_vecs, cutoff_w = self._compute_neighbor_vectors(
                h0, nbr_idx, nbr_mask, nbr_dist, nbr_unit
            )
            offset = 0
            if self._n_nbr_frame_vecs > 0:
                nbr_frame_vecs = nbr_vecs[:, offset : offset + self._n_nbr_frame_vecs, :]
                offset += self._n_nbr_frame_vecs
            if self._n_nbr_geo_vecs > 0:
                nbr_geo_vecs = nbr_vecs[:, offset : offset + self._n_nbr_geo_vecs, :]

        # ==================================================================
        # Block (b): Parity-Odd Pseudoscalars (0o — Chirality Core)
        # ==================================================================
        if self.use_pseudoscalars:
            assert (
                h1 is not None
                and self.ps_u is not None
                and self.ps_v is not None
                and self.ps_w is not None
                and self.geo_u1 is not None
                and self.geo_u2 is not None
                and self.geo_u3 is not None
            )
            u = self._linear_on_channels(h1, self.ps_u)
            v = self._linear_on_channels(h1, self.ps_v)
            w = self._linear_on_channels(h1, self.ps_w)
            ang_irrep, raw_irrep = self._triple_product_pair(u, v, w, eps=self.eps)

            if nbr_geo_vecs is not None:
                ng = self.n_geo_pseudoscalars
                nbr_a = nbr_geo_vecs[:, :ng, :]
                nbr_b = nbr_geo_vecs[:, ng : 2 * ng, :]
                gu1 = self._linear_on_channels(h1, self.geo_u1)
                gu2 = self._linear_on_channels(h1, self.geo_u2)
                gu3 = self._linear_on_channels(h1, self.geo_u3)
                ang_m1, raw_m1 = self._triple_product_pair(gu1, nbr_a, nbr_b, eps=self.eps)
                ang_m2, raw_m2 = self._triple_product_pair(gu2, gu3, nbr_a, eps=self.eps)
                pseudoscalars_0o = torch.cat(
                    [ang_irrep, raw_irrep, ang_m1, raw_m1, ang_m2, raw_m2], dim=-1
                )
            else:
                zeros_geo = torch.zeros(
                    (n_atoms, 4 * self.n_geo_pseudoscalars), dtype=torch.float32, device=device
                )
                pseudoscalars_0o = torch.cat([ang_irrep, raw_irrep, zeros_geo], dim=-1)
        else:
            pseudoscalars_0o = torch.zeros((n_atoms, 0), dtype=torch.float32, device=device)

        # ==================================================================
        # Block (c): Right-Handed Local Gram-Schmidt Frame Scalarization
        # ==================================================================
        frames: Optional[torch.Tensor] = None
        if self._needs_frames:
            assert h1 is not None
            frames = self._build_local_frames(h1, nbr_frame_vecs)  # (N, 3, 3)

        if self.use_local_frames:
            assert h1 is not None and frames is not None and self.frame_val_proj is not None
            h1_proj = self._linear_on_channels(h1, self.frame_val_proj)  # (N, C_proj, 3)
            # Project polar vectors into right-handed frame F_i:
            #   k=0, 1: parity-even directional coordinates
            #   k=2:    parity-odd axial coordinate (flips sign under reflection!)
            local_coords = torch.einsum("ncj,nkj->nck", h1_proj, frames)  # (N, C_proj, 3)
            frame_proj = local_coords.reshape(n_atoms, self.frame_dim)
        else:
            frame_proj = torch.zeros((n_atoms, 0), dtype=torch.float32, device=device)

        # ==================================================================
        # Block (d): Pairwise Non-Local Frame Transitions & Signed Geometry
        # ==================================================================
        if self.use_frame_transitions:
            assert frames is not None and self.transition_edge_mlp is not None
            if (
                nbr_idx is not None
                and nbr_mask is not None
                and nbr_dist is not None
                and nbr_vec is not None
                and nbr_unit is not None
                and cutoff_w is not None
                and self.rbf is not None
            ):
                # F_i: (N, 3, 3), F_j: (N, K, 3, 3)
                F_j = frames[nbr_idx]
                # Relative frame transition T_ij = F_i F_j^T (entries: <e_{i,a}, e_{j,b}>)
                # Under R in SO(3): invariant. Under reflection: (0,2),(1,2),(2,0),(2,1) flip sign.
                T_ij = torch.einsum("naj,nkbj->nkab", frames, F_j)  # (N, K, 3, 3)
                tr_T = T_ij[:, :, 0, 0] + T_ij[:, :, 1, 1] + T_ij[:, :, 2, 2]  # (N, K)
                flat_T = T_ij.reshape(n_atoms, self.knn, 9)

                # Relative displacement in frame F_i: F_i @ r_hat_ij and F_i @ (r_ij / cutoff)
                r_unit_in_Fi = torch.einsum("naj,nkj->nka", frames, nbr_unit)  # (N, K, 3)
                r_scaled_in_Fi = torch.einsum("naj,nkj->nka", frames, nbr_vec / self.cutoff)  # (N, K, 3)

                # Signed neighbor dihedral triple products: (e_{i,a} x e_{j,a}) . r_hat_ij
                # Strictly SO(3)-invariant and exact mirror-antisymmetric (captures biaryl twist!)
                e1_i = frames[:, 0, :].unsqueeze(1).expand(-1, self.knn, -1)
                e1_j = F_j[:, :, 0, :]
                tau_1 = (torch.cross(e1_i, e1_j, dim=-1) * nbr_unit).sum(dim=-1, keepdim=True)

                e2_i = frames[:, 1, :].unsqueeze(1).expand(-1, self.knn, -1)
                e2_j = F_j[:, :, 1, :]
                tau_2 = (torch.cross(e2_i, e2_j, dim=-1) * nbr_unit).sum(dim=-1, keepdim=True)

                rbf_ij = self.rbf(nbr_dist)
                edge_feats = torch.cat(
                    [
                        rbf_ij,
                        tr_T.unsqueeze(-1),
                        flat_T,
                        r_unit_in_Fi,
                        r_scaled_in_Fi,
                        tau_1,
                        tau_2,
                    ],
                    dim=-1,
                )
                edge_msg = self.transition_edge_mlp(edge_feats) * cutoff_w.unsqueeze(-1)  # (N, K, H)
                w_sum = cutoff_w.sum(dim=-1, keepdim=True) + self.eps
                pooled_sum = edge_msg.sum(dim=1)
                pooled_mean = pooled_sum / w_sum
                frame_transitions = torch.cat([pooled_mean, pooled_sum], dim=-1)
            else:
                frame_transitions = torch.zeros(
                    (n_atoms, self.transition_dim), dtype=torch.float32, device=device
                )
        else:
            frame_transitions = torch.zeros((n_atoms, 0), dtype=torch.float32, device=device)

        # ==================================================================
        # Parity-Safe Normalization & Fusion
        # ==================================================================
        fused_parts: List[torch.Tensor] = []
        if self.even_norm is not None:
            fused_parts.append(self.even_norm(even_0e))
        ps_normed = (
            self.pseudo_norm(pseudoscalars_0o)
            if self.pseudo_norm is not None
            else pseudoscalars_0o
        )
        if self.pseudo_norm is not None:
            fused_parts.append(ps_normed)
        if self.frame_norm is not None:
            fused_parts.append(self.frame_norm(frame_proj))
        if self.trans_norm is not None:
            fused_parts.append(self.trans_norm(frame_transitions))

        fused_in = torch.cat(fused_parts, dim=-1)
        out = self.fusion_head(fused_in)

        if return_components:
            result: Dict[str, torch.Tensor] = {
                "out": out,
                "even_0e": even_0e,
                "pseudoscalars_0o": ps_normed,
                "frame_proj": frame_proj,
                "frame_transitions": frame_transitions,
            }
            if frames is not None:
                result["frames"] = frames
            return result
        return out


# ==============================================================================
# Analytical O(3) Representation Helpers & Symmetry Verification Suite
# ==============================================================================


def _random_so3_matrix(generator: torch.Generator, device: torch.device) -> torch.Tensor:
    """Sample a random proper rotation matrix R in SO(3) with det(R) == +1."""
    a = torch.randn((3, 3), generator=generator, device=device, dtype=torch.float32)
    q, r = torch.linalg.qr(a)
    # Canonicalize QR diagonal signs for Haar uniformity
    diag_sign = torch.sign(torch.diag(r))
    diag_sign = torch.where(diag_sign == 0, torch.ones_like(diag_sign), diag_sign)
    q = q * diag_sign.unsqueeze(0)
    if torch.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def _wigner_d2_from_o3(q: torch.Tensor) -> torch.Tensor:
    """Exact 5x5 orthogonal Wigner-D^(2)(Q) matrix for 2e irreps from any Q in O(3).

    Constructed via the orthonormal traceless symmetric 3x3 matrix basis so that
    D^(2)(-I) == +I_5 (even parity 2e) and D^(2)(Q)^T D^(2)(Q) == I_5, with zero
    external library dependencies.
    """
    device = q.device
    dtype = q.dtype
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    inv_sqrt6 = 1.0 / math.sqrt(6.0)

    basis = torch.zeros((5, 3, 3), dtype=dtype, device=device)
    # B0: xy
    basis[0, 0, 1] = inv_sqrt2
    basis[0, 1, 0] = inv_sqrt2
    # B1: yz
    basis[1, 1, 2] = inv_sqrt2
    basis[1, 2, 1] = inv_sqrt2
    # B2: 3z^2 - r^2
    basis[2, 0, 0] = -inv_sqrt6
    basis[2, 1, 1] = -inv_sqrt6
    basis[2, 2, 2] = 2.0 * inv_sqrt6
    # B3: xz
    basis[3, 0, 2] = inv_sqrt2
    basis[3, 2, 0] = inv_sqrt2
    # B4: x^2 - y^2
    basis[4, 0, 0] = inv_sqrt2
    basis[4, 1, 1] = -inv_sqrt2

    # Transformed basis: Q B_b Q^T -> shape (5, 3, 3)
    transformed = torch.einsum("ij,bjk,lk->bil", q, basis, q)
    # D2[a, b] = tr(B_a^T (Q B_b Q^T)) = sum_{i,l} B_a[i,l] * transformed[b,i,l]
    d2 = torch.einsum("ail,bil->ab", basis, transformed)
    return d2


def verify_chiral_symmetry(
    device: str = "cpu",
    tol: float = 1e-4,
    seed: int = 42,
    verbose: bool = True,
) -> Dict[str, object]:
    """Self-contained mathematical unit test proving ChiralSE3Scalarizer symmetries.

    Verifies:
      1. Strict SO(3) rotation invariance (det(R) = +1) across all 4 blocks and fused output
         on batched variable-size chiral 3D point clouds with l=0, 1, 2 irreps.
      2. Strict O(3) mirror invariance of the parity-even block (0e) under BOTH
         point inversion P = -I and mirror plane reflection M_z = diag(1, 1, -1).
      3. Exact mirror antisymmetry of the parity-odd pseudoscalar block (0o):
         max |f_pseudo(Q * X) + f_pseudo(X)| < tol, with strictly non-zero magnitude.
      4. Exact reflection parity of local Gram-Schmidt frame projections (k=0,1 even; k=2 odd).
      5. Strict non-zero enantiomer separation of full SE(3) output under reflection,
         AND exact mirror collapse (residual < tol) under `scalar_only=True` and even-only
         ablations (proving the E(3) Chiral Parity Wall and its controlled break).
      6. Smooth differentiability & finite gradients on both chiral and degenerate
         (collinear / zero-vector / isolated-atom) inputs.

    Returns:
        JSON-serializable dict of exact numerical verification residuals.
    """
    dev = torch.device(device)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    torch.manual_seed(seed)
    c0, c1, c2 = 32, 24, 12
    # Variable-size batch: 3 chiral molecules of sizes 7, 11, 5 (total 23 atoms)
    mol_sizes = [7, 11, 5]
    n_total = sum(mol_sizes)
    batch = torch.cat(
        [torch.full((sz,), i, dtype=torch.long, device=dev) for i, sz in enumerate(mol_sizes)]
    )

    coords = torch.randn((n_total, 3), generator=gen, device=dev, dtype=torch.float32) * 1.8
    h_l0 = torch.randn((n_total, c0), generator=gen, device=dev, dtype=torch.float32)
    h_l1 = torch.randn((n_total, c1, 3), generator=gen, device=dev, dtype=torch.float32)
    h_l2 = torch.randn((n_total, c2, 5), generator=gen, device=dev, dtype=torch.float32)

    model = ChiralSE3Scalarizer(
        c0=c0,
        c1=c1,
        c2=c2,
        out_dim=128,
        n_dot_pairs=32,
        n_pseudoscalars=32,
        n_geo_pseudoscalars=16,
        frame_proj_channels=24,
        transition_hidden_dim=32,
        knn=6,
        cutoff=5.0,
    ).to(dev)
    model.eval()

    with torch.no_grad():
        base = model(h_l0, h_l1, h_l2, coords=coords, batch=batch, return_components=True)

        # ------------------------------------------------------------------
        # 1. Multi-rotation SO(3) invariance check (3 random rotations)
        # ------------------------------------------------------------------
        rot_errs = {k: 0.0 for k in ("out", "even_0e", "pseudoscalars_0o", "frame_proj", "frame_transitions")}
        for _ in range(3):
            R = _random_so3_matrix(gen, dev)
            assert abs(float(torch.det(R).item()) - 1.0) < 1e-5
            D2_R = _wigner_d2_from_o3(R)
            coords_r = coords @ R.T
            h1_r = torch.einsum("ncj,kj->nck", h_l1, R)
            h2_r = torch.einsum("ncm,km->nck", h_l2, D2_R)
            out_r = model(h_l0, h1_r, h2_r, coords=coords_r, batch=batch, return_components=True)
            for k in rot_errs:
                err = float((out_r[k] - base[k]).abs().max().item())
                rot_errs[k] = max(rot_errs[k], err)

        # ------------------------------------------------------------------
        # 2. Point inversion P = -I (0e -> +0e, 1o -> -1o, 2e -> +2e, X -> -X)
        # ------------------------------------------------------------------
        inv = model(h_l0, -h_l1, h_l2, coords=-coords, batch=batch, return_components=True)
        inv_even_err = float((inv["even_0e"] - base["even_0e"]).abs().max().item())
        inv_pseudo_antisym_err = float((inv["pseudoscalars_0o"] + base["pseudoscalars_0o"]).abs().max().item())
        inv_pseudo_mag = float(base["pseudoscalars_0o"].abs().max().item())
        inv_out_separation = float((inv["out"] - base["out"]).abs().max().item())

        # Frame projection exact parity check: k=0,1 even; k=2 odd
        fp_base = base["frame_proj"].view(n_total, model.frame_proj_channels, 3)
        fp_inv = inv["frame_proj"].view(n_total, model.frame_proj_channels, 3)
        frame_k01_even_err = float((fp_inv[:, :, :2] - fp_base[:, :, :2]).abs().max().item())
        frame_k2_odd_err = float((fp_inv[:, :, 2] + fp_base[:, :, 2]).abs().max().item())

        # ------------------------------------------------------------------
        # 3. Mirror plane reflection M_z = diag(1, 1, -1) (chiral_mirror op)
        # ------------------------------------------------------------------
        Mz = torch.diag(torch.tensor([1.0, 1.0, -1.0], dtype=torch.float32, device=dev))
        D2_Mz = _wigner_d2_from_o3(Mz)
        coords_mz = coords @ Mz.T
        h1_mz = torch.einsum("ncj,kj->nck", h_l1, Mz)
        h2_mz = torch.einsum("ncm,km->nck", h_l2, D2_Mz)
        mz = model(h_l0, h1_mz, h2_mz, coords=coords_mz, batch=batch, return_components=True)

        mz_even_err = float((mz["even_0e"] - base["even_0e"]).abs().max().item())
        mz_pseudo_antisym_err = float((mz["pseudoscalars_0o"] + base["pseudoscalars_0o"]).abs().max().item())
        mz_out_separation = float((mz["out"] - base["out"]).abs().max().item())

        # ------------------------------------------------------------------
        # 4. Ablation parity-wall check: scalar_only & even-only MUST collapse
        # ------------------------------------------------------------------
        m_scalar = ChiralSE3Scalarizer(c0=c0, c1=c1, c2=c2, out_dim=64, scalar_only=True).to(dev).eval()
        sc_a = m_scalar(h_l0, h_l1, h_l2, coords=coords, batch=batch)
        sc_b = m_scalar(h_l0, -h_l1, h_l2, coords=-coords, batch=batch)
        scalar_only_mirror_diff = float((sc_a - sc_b).abs().max().item())

        m_even = ChiralSE3Scalarizer(
            c0=c0,
            c1=c1,
            c2=c2,
            out_dim=64,
            use_pseudoscalars=False,
            use_local_frames=False,
            use_frame_transitions=False,
        ).to(dev).eval()
        ev_a = m_even(h_l0, h_l1, h_l2, coords=coords, batch=batch)
        ev_b = m_even(h_l0, -h_l1, h_l2, coords=-coords, batch=batch)
        even_only_mirror_diff = float((ev_a - ev_b).abs().max().item())

    # ----------------------------------------------------------------------
    # 5. Gradient finiteness on normal + degenerate (collinear/zero/1-atom)
    # ----------------------------------------------------------------------
    model.train()
    h0_g = h_l0.clone().requires_grad_(True)
    h1_g = h_l1.clone().requires_grad_(True)
    h2_g = h_l2.clone().requires_grad_(True)
    coords_g = coords.clone().requires_grad_(True)
    out_g = model(h0_g, h1_g, h2_g, coords=coords_g, batch=batch)
    out_g.pow(2).mean().backward()
    grad_finite_normal = bool(
        torch.isfinite(h0_g.grad).all()
        and torch.isfinite(h1_g.grad).all()
        and torch.isfinite(h2_g.grad).all()
        and torch.isfinite(coords_g.grad).all()
    )

    # Degenerate test: isolated 1-atom + collinear 3-atom molecules with zero h_l1
    deg_batch = torch.tensor([0, 1, 1, 1], dtype=torch.long, device=dev)
    deg_coords = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [2.4, 0.0, 0.0]],
        dtype=torch.float32,
        device=dev,
        requires_grad=True,
    )
    deg_h0 = torch.randn((4, c0), generator=gen, device=dev, dtype=torch.float32, requires_grad=True)
    deg_h1 = torch.zeros((4, c1, 3), device=dev, dtype=torch.float32, requires_grad=True)
    deg_h2 = torch.zeros((4, c2, 5), device=dev, dtype=torch.float32, requires_grad=True)
    model.zero_grad()
    deg_out = model(deg_h0, deg_h1, deg_h2, coords=deg_coords, batch=deg_batch)
    deg_out.pow(2).mean().backward()
    grad_finite_degenerate = bool(
        torch.isfinite(deg_out).all()
        and torch.isfinite(deg_h0.grad).all()
        and torch.isfinite(deg_h1.grad).all()
        and torch.isfinite(deg_coords.grad).all()
    )

    # ----------------------------------------------------------------------
    # Strict Mathematical Assertions
    # ----------------------------------------------------------------------
    assert rot_errs["out"] < tol, f"SO(3) rotation invariance violated on out: {rot_errs['out']}"
    assert rot_errs["even_0e"] < tol, f"SO(3) invariance violated on even_0e: {rot_errs['even_0e']}"
    assert rot_errs["pseudoscalars_0o"] < tol, f"SO(3) invariance violated on pseudoscalars: {rot_errs['pseudoscalars_0o']}"
    assert rot_errs["frame_proj"] < tol, f"SO(3) invariance violated on frame_proj: {rot_errs['frame_proj']}"
    assert rot_errs["frame_transitions"] < tol, f"SO(3) invariance violated on frame_transitions: {rot_errs['frame_transitions']}"

    assert inv_even_err < tol, f"P=-I mirror invariance violated on even_0e: {inv_even_err}"
    assert inv_pseudo_antisym_err < tol, f"P=-I pseudoscalar antisymmetry violated: {inv_pseudo_antisym_err}"
    assert inv_pseudo_mag > 1e-3, f"Pseudoscalars vanished unexpectedly: {inv_pseudo_mag}"
    assert inv_out_separation > 1e-2, f"SE(3) output failed to separate enantiomers under P=-I: {inv_out_separation}"

    assert frame_k01_even_err < tol, f"Frame k=0,1 parity-even check failed: {frame_k01_even_err}"
    assert frame_k2_odd_err < tol, f"Frame k=2 parity-odd check failed: {frame_k2_odd_err}"

    assert mz_even_err < tol, f"M_z mirror invariance violated on even_0e: {mz_even_err}"
    assert mz_pseudo_antisym_err < tol, f"M_z pseudoscalar antisymmetry violated: {mz_pseudo_antisym_err}"
    assert mz_out_separation > 1e-2, f"SE(3) output failed to separate enantiomers under M_z: {mz_out_separation}"

    assert scalar_only_mirror_diff < tol, f"scalar_only should be strictly mirror-invariant: {scalar_only_mirror_diff}"
    assert even_only_mirror_diff < tol, f"even-only ablation should be strictly mirror-invariant: {even_only_mirror_diff}"
    assert grad_finite_normal, "Non-finite gradients detected on normal chiral batch"
    assert grad_finite_degenerate, "Non-finite gradients detected on degenerate collinear/zero batch"

    report: Dict[str, object] = {
        "passed": True,
        "device": str(dev),
        "tol": tol,
        "so3_rotation_max_err": rot_errs,
        "inversion_P_minus_I": {
            "even_0e_invariance_err": inv_even_err,
            "pseudoscalar_antisymmetry_err": inv_pseudo_antisym_err,
            "pseudoscalar_max_magnitude": inv_pseudo_mag,
            "frame_k01_even_err": frame_k01_even_err,
            "frame_k2_odd_err": frame_k2_odd_err,
            "full_se3_out_separation": inv_out_separation,
        },
        "mirror_plane_Mz": {
            "even_0e_invariance_err": mz_even_err,
            "pseudoscalar_antisymmetry_err": mz_pseudo_antisym_err,
            "full_se3_out_separation": mz_out_separation,
        },
        "e3_parity_wall_ablations": {
            "scalar_only_mirror_diff": scalar_only_mirror_diff,
            "even_only_mirror_diff": even_only_mirror_diff,
        },
        "gradients": {
            "normal_chiral_finite": grad_finite_normal,
            "degenerate_collinear_finite": grad_finite_degenerate,
        },
    }
    if verbose:
        print(json.dumps(report, indent=2))
    return report


def _main() -> None:
    parser = argparse.ArgumentParser(description="Verify ChiralSE3Scalarizer mathematical symmetries.")
    parser.add_argument("--device", type=str, default="cpu", help="Torch device (cpu or cuda).")
    parser.add_argument("--tol", type=float, default=1e-4, help="Maximum invariance/antisymmetry residual.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()
    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    verify_chiral_symmetry(device=device, tol=args.tol, seed=args.seed, verbose=True)


if __name__ == "__main__":
    _main()
