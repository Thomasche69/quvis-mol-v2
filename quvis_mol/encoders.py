"""Unified Modular Precomputation & Caching for Quantum / 3D Molecular Encoders.

Reads canonical `molecules.jsonl` files and writes compact `.pt` caches storing:
  - `float16` for large even/rank-2 tensors (`h_l0`, `h_l2`, `h_final_l0`, `cls`,
    `aim`, `rho_l0`, `rho_l2`, `rho_power`), clamped safely against overflow.
  - `float32` for chiral-sensitive vectors, coordinates, electrostatics, and
    energies (`coords`, `h_l1`, `rho_l1`, `rho_pseudoscalars`, `charges`,
    `local_dipole`, `dipole`, `energy`, `forces_norm`).

Supported Encoders:
  1. `unimol2`         — Uni-Mol2-84M (E(3)-invariant baseline, exact 3D coords)
  2. `mace_off_large`  — MACE-OFF23-large (192x0e + 192x1o + 192x2e + 192x0e)
     `mace_off_medium` — MACE-OFF23-medium (128x0e + 128x1o + 128x0e)
     `mace_omol`       — MACE-OMOL-0-XL (1024x0e + 1024x1o + 1024x2e, charge & spin)
  3. `aimnet2`         — AIMNet2-2025 (equilibrated charges, AIM-256, dipole, energy)
  4. `pet_rho`         — PET-rho-OMol25 via `qpet` (standalone Python 3.12 CLI compatible!)
  5. `verify_symmetry` — Runs `ChiralSE3Scalarizer` mathematical symmetry proof suite

CLI Usage:
  python -m quvis_mol.encoders \\
    --encoder <unimol2|mace_off_large|mace_off_medium|mace_omol|aimnet2|pet_rho|verify_symmetry> \\
    --molecules data/molecules.jsonl \\
    --out cache/mace_off_large.pt \\
    --device cuda
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

# ==============================================================================
# Periodic Table & Constants
# ==============================================================================

_PERIODIC_SYMBOLS: Tuple[str, ...] = (
    "",  # 0 (dummy)
    "H", "He",
    "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
    "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr",
    "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe",
    "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy",
    "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt",
    "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn",
    "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf",
    "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
)

SYMBOL_TO_Z: Dict[str, int] = {sym: z for z, sym in enumerate(_PERIODIC_SYMBOLS) if z > 0}
Z_TO_SYMBOL: Dict[int, str] = {z: sym for z, sym in enumerate(_PERIODIC_SYMBOLS) if z > 0}

# AIMNet2-2025 supported 14-element set: H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I
AIMNET2_SUPPORTED_Z = frozenset({1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 53})

_FP16_CLAMP = 65500.0


# ==============================================================================
# Shared I/O, Tensor Precision, and Chiral Mirror Verification Helpers
# ==============================================================================


def _to_fp16(tensor: torch.Tensor) -> torch.Tensor:
    """Safely clamp and cast tensor to CPU contiguous float16."""
    t = tensor.detach().to(device="cpu", dtype=torch.float32)
    t = torch.nan_to_num(t, nan=0.0, posinf=_FP16_CLAMP, neginf=-_FP16_CLAMP)
    t = torch.clamp(t, min=-_FP16_CLAMP, max=_FP16_CLAMP)
    return t.to(torch.float16).contiguous()


def _to_fp32(tensor: torch.Tensor) -> torch.Tensor:
    """Detach and cast tensor to CPU contiguous float32."""
    t = tensor.detach().to(device="cpu", dtype=torch.float32)
    t = torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)
    return t.contiguous()


def _resolve_device(device: str) -> str:
    if device.startswith("cuda") and not torch.cuda.is_available():
        print(
            f"[encoders] WARNING: Requested device '{device}' but CUDA is unavailable; falling back to 'cpu'.",
            file=sys.stderr,
        )
        return "cpu"
    return device


def _normalize_molecule_record(raw: Dict[str, Any], index: int = 0) -> Dict[str, Any]:
    """Normalize diverse molecules.jsonl schemas into a single canonical record."""
    mol_id = raw.get("mol_id") or raw.get("id") or raw.get("uid") or raw.get("name") or f"mol_{index}"
    mol_id = str(mol_id)

    raw_coords = raw.get("coords")
    if raw_coords is None:
        raw_coords = raw.get("coordinates")
    if raw_coords is None:
        raw_coords = raw.get("positions")
    if raw_coords is None:
        raw_coords = raw.get("pos")
    if raw_coords is None:
        raise ValueError(f"Molecule '{mol_id}' is missing 3D coordinates ('coords'/'coordinates'/'positions').")

    coords = np.asarray(raw_coords, dtype=np.float32)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"Molecule '{mol_id}' has invalid coords shape {coords.shape}; expected (N, 3).")

    raw_symbols = raw.get("symbols") or raw.get("atoms")
    raw_z = raw.get("atomic_numbers")
    if raw_z is None:
        raw_z = raw.get("numbers")
    if raw_z is None:
        raw_z = raw.get("z")

    if raw_symbols is not None:
        symbols = [str(s).strip() for s in raw_symbols]
        if raw_z is None:
            z_nums = []
            for s in symbols:
                if s not in SYMBOL_TO_Z:
                    raise ValueError(f"Unknown atomic symbol '{s}' in molecule '{mol_id}'.")
                z_nums.append(SYMBOL_TO_Z[s])
        else:
            z_nums = [int(z) for z in raw_z]
    elif raw_z is not None:
        z_nums = [int(z) for z in raw_z]
        symbols = []
        for z in z_nums:
            if z not in Z_TO_SYMBOL:
                raise ValueError(f"Unknown atomic number '{z}' in molecule '{mol_id}'.")
            symbols.append(Z_TO_SYMBOL[z])
    else:
        raise ValueError(f"Molecule '{mol_id}' is missing 'symbols'/'atoms' and 'atomic_numbers'/'numbers'.")

    n_atoms = coords.shape[0]
    if len(symbols) != n_atoms or len(z_nums) != n_atoms:
        raise ValueError(
            f"Molecule '{mol_id}' length mismatch: coords={n_atoms}, symbols={len(symbols)}, z={len(z_nums)}."
        )

    charge = float(raw.get("charge", raw.get("formal_charge", raw.get("total_charge", 0.0))))
    spin = float(raw.get("spin", raw.get("multiplicity", raw.get("mult", 1.0))))
    if spin < 1.0:
        # Handle 2S convention (0 = singlet) if encountered in metadata
        spin = 1.0

    rec: Dict[str, Any] = {
        "mol_id": mol_id,
        "symbols": symbols,
        "atomic_numbers": z_nums,
        "coords": coords,
        "charge": charge,
        "spin": spin,
    }
    for meta_key in ("mirror_of", "enantiomer_of", "mirror_partner_id", "parent_id", "pair_id", "group_id", "benchmark", "smiles"):
        if meta_key in raw:
            rec[meta_key] = raw[meta_key]
    raw_meta = raw.get("metadata")
    if isinstance(raw_meta, dict) and "mirror_of" not in rec:
        partner_id = raw_meta.get("mirror_partner_id") or raw_meta.get("mirror_of")
        if partner_id:
            rec["mirror_of"] = str(partner_id)
    return rec


def load_molecules(
    molecules: Union[str, Path, Sequence[Dict[str, Any]]],
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Load and canonicalize molecules from a JSONL path or in-memory sequence."""
    records: List[Dict[str, Any]] = []
    if isinstance(molecules, (str, Path)):
        path = Path(molecules)
        with path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                records.append(_normalize_molecule_record(json.loads(line), index=idx))
                if limit is not None and len(records) >= limit:
                    break
    else:
        for idx, item in enumerate(molecules):
            records.append(_normalize_molecule_record(item, index=idx))
            if limit is not None and len(records) >= limit:
                break
    return records


def _load_existing_cache(out_path: Union[str, Path], resume: bool) -> Dict[str, Dict[str, Any]]:
    path = Path(out_path)
    if resume and path.exists():
        print(f"[encoders] Resuming from existing cache: {path}")
        loaded = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(loaded, dict):
            return loaded
    return {}


def _save_cache_atomic(
    cache: Dict[str, Dict[str, Any]],
    out_path: Union[str, Path],
    meta: Dict[str, Any],
) -> None:
    """Atomically write `.pt` tensor cache and sibling `.meta.json` summary."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    torch.save(cache, tmp_path)
    os.replace(tmp_path, path)

    meta_path = Path(f"{path}.meta.json")
    tmp_meta = meta_path.with_name(f"{meta_path.name}.tmp.{os.getpid()}")
    with tmp_meta.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    os.replace(tmp_meta, meta_path)
    print(f"[encoders] Saved {len(cache)} molecules -> {path} (meta -> {meta_path})")


def _find_first_mirror_pair(
    molecules: Sequence[Dict[str, Any]],
    max_scan: int = 1000,
) -> Optional[Tuple[str, str, np.ndarray]]:
    """Find the first exact 3D mirror-image pair (A, B, Q) with det(Q) == -1.

    Checks explicit `mirror_of`/`enantiomer_of` links first, then scans centered
    geometries sharing the same atomic-number sequence against reflection matrices
    M_z = diag(1, 1, -1), P = -I, M_x = diag(-1, 1, 1), M_y = diag(1, -1, 1).
    """
    reflections = (
        np.diag([1.0, 1.0, -1.0]).astype(np.float32),
        np.diag([-1.0, -1.0, -1.0]).astype(np.float32),
        np.diag([-1.0, 1.0, 1.0]).astype(np.float32),
        np.diag([1.0, -1.0, 1.0]).astype(np.float32),
    )

    def _detect_reflection(xa: np.ndarray, xb: np.ndarray) -> Optional[np.ndarray]:
        if xa.shape != xb.shape or xa.shape[0] < 4:
            return None
        ca = xa - xa.mean(axis=0, keepdims=True)
        cb = xb - xb.mean(axis=0, keepdims=True)
        # Skip strictly planar molecules where reflection equals identity/rotation
        svals = np.linalg.svd(ca, compute_uv=False)
        if svals.shape[0] < 3 or svals[2] < 1e-2:
            return None
        for q in reflections:
            if float(np.abs(cb - (ca @ q.T)).max()) < 1e-2:
                return q
        return None

    by_id = {m["mol_id"]: m for m in molecules}
    for m in molecules:
        ref_id = m.get("mirror_of") or m.get("enantiomer_of")
        if ref_id and ref_id in by_id:
            other = by_id[ref_id]
            if m["atomic_numbers"] == other["atomic_numbers"]:
                q = _detect_reflection(other["coords"], m["coords"])
                if q is not None:
                    return other["mol_id"], m["mol_id"], q

    # Fallback: geometric scan grouped by atomic-number tuple
    buckets: Dict[Tuple[int, ...], List[Dict[str, Any]]] = {}
    for m in molecules[:max_scan]:
        key = tuple(m["atomic_numbers"])
        prev_list = buckets.setdefault(key, [])
        for prev in prev_list:
            q = _detect_reflection(prev["coords"], m["coords"])
            if q is not None:
                return prev["mol_id"], m["mol_id"], q
        prev_list.append(m)
    return None


def _verify_mirror_pair_vectors(
    cache: Dict[str, Dict[str, Any]],
    pair: Optional[Tuple[str, str, np.ndarray]],
    l0_key: str = "h_l0",
    l1_key: Optional[str] = "h_l1",
) -> Dict[str, Any]:
    """Verify mirror invariance of l=0 scalars and equivariance/chirality of l=1 vectors."""
    if pair is None:
        return {"checked": False, "reason": "no_mirror_pair_detected"}
    id_a, id_b, q_np = pair
    if id_a not in cache or id_b not in cache:
        return {"checked": False, "reason": "pair_missing_from_cache"}
    ea, eb = cache[id_a], cache[id_b]
    if not (ea.get("valid", True) and eb.get("valid", True)):
        return {"checked": False, "reason": "pair_marked_invalid"}

    h0_a = ea[l0_key].to(torch.float32)
    h0_b = eb[l0_key].to(torch.float32)
    l0_diff = float((h0_a - h0_b).abs().max().item())

    report: Dict[str, Any] = {
        "checked": True,
        "mol_id_a": id_a,
        "mol_id_b": id_b,
        "reflection_diag": [float(q_np[0, 0]), float(q_np[1, 1]), float(q_np[2, 2])],
        "mirror_l0_max_diff": l0_diff,
    }

    if l1_key is not None and l1_key in ea and l1_key in eb and ea[l1_key].shape[1] > 0:
        q_t = torch.from_numpy(q_np).to(torch.float32)
        h1_a = ea[l1_key].to(torch.float32)  # (N, C1, 3)
        h1_b = eb[l1_key].to(torch.float32)
        h1_a_ref = torch.einsum("ncj,kj->nck", h1_a, q_t)
        l1_equiv_err = float((h1_b - h1_a_ref).abs().max().item())
        l1_raw_diff = float((h1_b - h1_a).abs().max().item())
        report["mirror_l1_equiv_err"] = l1_equiv_err
        report["mirror_l1_raw_diff"] = l1_raw_diff

        if h1_a.shape[1] >= 3:
            # Triple-product pseudoscalar across first 3 vector channels
            ps_a = (h1_a[:, 0] * torch.cross(h1_a[:, 1], h1_a[:, 2], dim=-1)).sum(dim=-1)
            ps_b = (h1_b[:, 0] * torch.cross(h1_b[:, 1], h1_b[:, 2], dim=-1)).sum(dim=-1)
            report["mirror_pseudoscalar_mag"] = float(ps_a.abs().max().item())
            report["mirror_pseudoscalar_antisym_err"] = float((ps_a + ps_b).abs().max().item())
    return report


# ==============================================================================
# 1. Uni-Mol2 Extractor (E(3)-Invariant Baseline)
# ==============================================================================


def extract_unimol2(
    molecules: Union[str, Path, Sequence[Dict[str, Any]]],
    out_path: Union[str, Path],
    model_size: str = "84m",
    device: str = "cuda",
    batch_size: int = 64,
    resume: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Extract Uni-Mol2 per-atom (`h_l0`) and molecular (`cls`) embeddings.

    Strictly feeds exact 3D coordinates `{"atoms": ..., "coordinates": ...}`
    (never regenerates conformers from SMILES).

    Cache format per `mol_id`:
      `{"h_l0": Tensor(N, D, fp16), "cls": Tensor(D, fp16), "coords": Tensor(N, 3, fp32), "valid": bool}`
    """
    t0 = time.time()
    dev = _resolve_device(device)
    mols = load_molecules(molecules)
    cache = _load_existing_cache(out_path, resume=resume)

    from unimol_tools import UniMolRepr

    # Test if unimolv2 accepts float64 custom 3D coords cleanly; otherwise fall back to unimolv1 (exact E(3) 3D-MoLM baseline)
    active_model_name = "unimolv2"
    init_kwargs: Dict[str, Any] = {
        "data_type": "molecule",
        "remove_hs": False,
        "model_name": active_model_name,
        "model_size": model_size,
    }
    sig = inspect.signature(UniMolRepr.__init__)
    if "use_gpu" in sig.parameters:
        init_kwargs["use_gpu"] = dev.startswith("cuda")

    urepr = UniMolRepr(**init_kwargs)
    if mols:
        probe_m = mols[0]
        try:
            urepr.get_repr(
                data={"atoms": [probe_m["symbols"]], "coordinates": [probe_m["coords"].astype(np.float64)]},
                return_atomic_reprs=True,
            )
        except Exception as v2_err:
            print(
                f"[unimol2] unimolv2 failed on custom 3D coords ({type(v2_err).__name__}: {v2_err}); "
                "falling back cleanly to unimolv1 (exact E(3) 3D-MoLM / Mol-LLaMA baseline, 512-d).",
                file=sys.stderr,
            )
            active_model_name = "unimolv1"
            init_kwargs["model_name"] = active_model_name
            urepr = UniMolRepr(**init_kwargs)

    todo = [m for m in mols if m["mol_id"] not in cache]
    inferred_dim: Optional[int] = None
    for entry in cache.values():
        if entry.get("valid", True) and "h_l0" in entry:
            inferred_dim = int(entry["h_l0"].shape[-1])
            break

    n_ok = 0
    n_fail = 0

    def _parse_single_output(
        mol: Dict[str, Any],
        atomic_arr: Any,
        cls_arr: Any,
    ) -> Dict[str, Any]:
        nonlocal inferred_dim
        a_np = np.asarray(atomic_arr, dtype=np.float32)
        c_np = np.asarray(cls_arr, dtype=np.float32).reshape(-1)
        n_atoms = len(mol["symbols"])
        heavy_idx = [i for i, z in enumerate(mol["atomic_numbers"]) if int(z) > 1]
        n_heavy = len(heavy_idx)
        # Handle BOS/EOS wrapping or heavy-atom-only output (Uni-Mol2 strips hydrogens internally)
        if a_np.shape[0] == n_atoms + 2:
            a_np = a_np[1:-1]
        elif a_np.shape[0] == n_atoms + 1:
            a_np = a_np[1:]
        elif a_np.shape[0] == n_heavy and n_heavy != n_atoms:
            full_arr = np.zeros((n_atoms, a_np.shape[-1]), dtype=np.float32)
            full_arr[heavy_idx] = a_np
            a_np = full_arr
        elif a_np.shape[0] == n_heavy + 2 and n_heavy != n_atoms:
            full_arr = np.zeros((n_atoms, a_np.shape[-1]), dtype=np.float32)
            full_arr[heavy_idx] = a_np[1:-1]
            a_np = full_arr
        elif a_np.shape[0] != n_atoms:
            raise RuntimeError(
                f"Uni-Mol2 atom count mismatch for '{mol['mol_id']}': got {a_np.shape[0]}, expected {n_atoms} (or {n_heavy} heavy)."
            )
        inferred_dim = int(a_np.shape[-1])
        return {
            "h_l0": _to_fp16(torch.from_numpy(a_np)),
            "cls": _to_fp16(torch.from_numpy(c_np)),
            "coords": _to_fp32(torch.from_numpy(mol["coords"])),
            "valid": True,
        }

    def _run_chunk(chunk: List[Dict[str, Any]]) -> None:
        nonlocal n_ok, n_fail
        payload = {
            "atoms": [m["symbols"] for m in chunk],
            "coordinates": [m["coords"].astype(np.float64) for m in chunk],
        }
        try:
            out = urepr.get_repr(data=payload, return_atomic_reprs=True)
            atomic_list = out["atomic_reprs"]
            cls_list = out["cls_repr"]
            for m, a_arr, c_arr in zip(chunk, atomic_list, cls_list):
                cache[m["mol_id"]] = _parse_single_output(m, a_arr, c_arr)
                n_ok += 1
        except Exception as batch_err:
            if len(chunk) > 1:
                print(
                    f"[unimol2] Batch of {len(chunk)} failed ({type(batch_err).__name__}: {batch_err}); "
                    "retrying per-molecule.",
                    file=sys.stderr,
                )
                for m in chunk:
                    _run_chunk([m])
            else:
                m = chunk[0]
                n_fail += 1
                dim = inferred_dim if inferred_dim is not None else 768
                print(
                    f"[unimol2] Molecule '{m['mol_id']}' failed ({type(batch_err).__name__}: {batch_err}); "
                    "storing masked zeros.",
                    file=sys.stderr,
                )
                cache[m["mol_id"]] = {
                    "h_l0": torch.zeros((len(m["symbols"]), dim), dtype=torch.float16),
                    "cls": torch.zeros((dim,), dtype=torch.float16),
                    "coords": _to_fp32(torch.from_numpy(m["coords"])),
                    "valid": False,
                }

    for start in range(0, len(todo), max(1, batch_size)):
        _run_chunk(todo[start : start + batch_size])
        if (start // max(1, batch_size)) % 20 == 0:
            done = min(start + batch_size, len(todo))
            print(f"[unimol2-{model_size}] Processed {done}/{len(todo)} molecules ({time.time() - t0:.1f}s)")

    # Fix any early failed entries if inferred_dim was learned later
    if inferred_dim is not None:
        for entry in cache.values():
            if not entry.get("valid", True) and entry["h_l0"].shape[-1] != inferred_dim:
                n_at = entry["coords"].shape[0]
                entry["h_l0"] = torch.zeros((n_at, inferred_dim), dtype=torch.float16)
                entry["cls"] = torch.zeros((inferred_dim,), dtype=torch.float16)

    mirror_pair = _find_first_mirror_pair(mols)
    mirror_report = _verify_mirror_pair_vectors(cache, mirror_pair, l0_key="h_l0", l1_key=None)
    if mirror_report.get("checked"):
        print(f"[unimol2] Mirror invariance check: {json.dumps(mirror_report)}")

    meta = {
        "encoder": f"{active_model_name}_{model_size}",
        "model_name": active_model_name,
        "model_size": model_size,
        "device": dev,
        "total_molecules": len(mols),
        "newly_extracted_ok": n_ok,
        "newly_extracted_failed": n_fail,
        "embed_dim": inferred_dim,
        "elapsed_sec": round(time.time() - t0, 2),
        "mirror_check": mirror_report,
    }
    _save_cache_atomic(cache, out_path, meta)
    return cache


# ==============================================================================
# 2. MACE Equivariant Irrep Extractor (OFF23-large / OFF23-medium / OMOL-0-XL)
# ==============================================================================


def _parse_mace_irrep_layout(model: torch.nn.Module) -> Dict[str, Any]:
    """Parse exact e3nn.o3.Irreps slices for Layer-0 (0e, 1o, 2e) and Final-Layer (0e)."""
    from e3nn import o3

    products = getattr(model, "products", None)
    if products is None or len(products) == 0:
        raise RuntimeError("MACE model does not expose `products` layers for irrep parsing.")

    layer_irreps: List[o3.Irreps] = []
    for prod in products:
        if hasattr(prod, "linear") and hasattr(prod.linear, "irreps_out"):
            ir = o3.Irreps(str(prod.linear.irreps_out))
        elif hasattr(prod, "irreps_out"):
            ir = o3.Irreps(str(prod.irreps_out))
        else:
            raise RuntimeError(f"Unable to inspect irreps_out on MACE product block {type(prod)}.")
        layer_irreps.append(ir)

    def _collect_layer_slices(irreps: o3.Irreps, base_offset: int) -> Dict[str, List[Tuple[int, int, int]]]:
        """Return dict mapping irrep label ('0e','1o','2e') -> list of (start, end, mul)."""
        by_ir: Dict[str, List[Tuple[int, int, int]]] = {"0e": [], "1o": [], "2e": []}
        cursor = base_offset
        for mul, ir in irreps:
            width = mul * ir.dim
            label = str(ir)
            if label in by_ir:
                by_ir[label].append((cursor, cursor + width, int(mul)))
            cursor += width
        return by_ir

    layer0_slices = _collect_layer_slices(layer_irreps[0], base_offset=0)
    layer_offsets: List[int] = []
    running = 0
    for ir in layer_irreps:
        layer_offsets.append(running)
        running += ir.dim

    final_layer_idx = len(layer_irreps) - 1
    final_slices = _collect_layer_slices(layer_irreps[final_layer_idx], base_offset=layer_offsets[final_layer_idx])

    c0 = sum(m for _, _, m in layer0_slices["0e"])
    c1 = sum(m for _, _, m in layer0_slices["1o"])
    c2 = sum(m for _, _, m in layer0_slices["2e"])
    c_final = sum(m for _, _, m in final_slices["0e"])

    return {
        "layer_irreps_str": [str(ir) for ir in layer_irreps],
        "total_dim": running,
        "layer0_dim": layer_irreps[0].dim,
        "layer0_slices": layer0_slices,
        "final_slices": final_slices,
        "c0": c0,
        "c1": c1,
        "c2": c2,
        "c_final": c_final,
    }


def _slice_mace_node_feats(
    node_feats: torch.Tensor,
    layout: Dict[str, Any],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice raw PyTorch `node_feats` directly into (h_l0, h_l1, h_l2, h_final_l0)."""
    n_atoms = node_feats.shape[0]
    feat_dim = node_feats.shape[-1]
    device = node_feats.device
    dtype = node_feats.dtype

    def _gather(slices: List[Tuple[int, int, int]], ir_dim: int) -> torch.Tensor:
        if not slices:
            if ir_dim == 1:
                return torch.zeros((n_atoms, 0), dtype=dtype, device=device)
            return torch.zeros((n_atoms, 0, ir_dim), dtype=dtype, device=device)
        parts = []
        for start, end, mul in slices:
            seg = node_feats[:, start:end]
            if ir_dim > 1:
                seg = seg.reshape(n_atoms, mul, ir_dim)
            parts.append(seg)
        return torch.cat(parts, dim=1)

    h_l0 = _gather(layout["layer0_slices"]["0e"], ir_dim=1)
    h_l1 = _gather(layout["layer0_slices"]["1o"], ir_dim=3)
    h_l2 = _gather(layout["layer0_slices"]["2e"], ir_dim=5)

    if feat_dim >= layout["total_dim"] and layout["final_slices"]["0e"]:
        h_final_l0 = _gather(layout["final_slices"]["0e"], ir_dim=1)
    else:
        # Fallback if a single-layer or non-concatenated MACE returns only layer 0
        h_final_l0 = h_l0

    return h_l0, h_l1, h_l2, h_final_l0


def extract_mace(
    molecules: Union[str, Path, Sequence[Dict[str, Any]]],
    out_path: Union[str, Path],
    model_variant: str = "off23_large",
    device: str = "cuda",
    batch_size: int = 16,
    compute_forces: bool = True,
    resume: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Extract raw PyTorch equivariant irreps + energy + force norms from MACE.

    Supports:
      - `"off23_large"`  (192x0e + 192x1o + 192x2e; fast on L4)
      - `"off23_medium"` (128x0e + 128x1o)
      - `"off23_small"`  (64x0e)
      - `"omol0_xl"`     (1024x0e + 1024x1o + 1024x2e; includes charge & spin)

    Cache format per `mol_id`:
      `{`
        `"h_l0": fp16(N, C0),`
        `"h_l1": fp32(N, C1, 3),`
        `"h_l2": fp16(N, C2, 5),`
        `"h_final_l0": fp16(N, C_out),`
        `"energy": fp32(),`
        `"forces_norm": fp32(N),`
        `"coords": fp32(N, 3),`
        `"valid": bool,`
      `}`
    """
    t0 = time.time()
    dev = _resolve_device(device)
    # MACE checkpoints store float64 weights; MPS rejects float64 on load/scatter, so run MACE on CPU when dev=="mps"
    if dev == "mps":
        print("[mace] MPS does not support float64 weights used by MACE checkpoints; using fast CPU float32.")
        dev = "cpu"
    mols = load_molecules(molecules)
    cache = _load_existing_cache(out_path, resume=resume)

    from ase import Atoms
    import mace.calculators as mace_calcs

    variant_norm = model_variant.lower().strip()
    if variant_norm in ("off23_large", "mace_off_large", "large"):
        calc = mace_calcs.mace_off(model="large", device=dev, default_dtype="float32")
    elif variant_norm in ("off23_medium", "mace_off_medium", "medium"):
        calc = mace_calcs.mace_off(model="medium", device=dev, default_dtype="float32")
    elif variant_norm in ("off23_small", "mace_off_small", "small"):
        calc = mace_calcs.mace_off(model="small", device=dev, default_dtype="float32")
    elif variant_norm in ("omol0_xl", "mace_omol", "extra_large", "omol"):
        mace_omol_fn = getattr(mace_calcs, "mace_omol", None)
        if mace_omol_fn is not None:
            try:
                calc = mace_omol_fn(model="extra_large", device=dev, default_dtype="float32")
            except Exception as omol_err:
                print(
                    f"[mace:omol0_xl] mace_omol('extra_large') failed ({type(omol_err).__name__}: {omol_err}); "
                    "falling back to mace_mp('large') for 83+ element equivariant coverage.",
                    file=sys.stderr,
                )
                calc = mace_calcs.mace_mp(model="large", device=dev, default_dtype="float32")
        else:
            print(
                "[mace:omol0_xl] mace_omol unavailable in installed mace-torch; "
                "falling back to mace_mp('large') for 83+ element equivariant coverage.",
                file=sys.stderr,
            )
            calc = mace_calcs.mace_mp(model="large", device=dev, default_dtype="float32")
    else:
        raise ValueError(
            f"Unsupported MACE model_variant '{model_variant}'. "
            "Expected one of: off23_large, off23_medium, off23_small, omol0_xl."
        )

    model = calc.models[0]
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    layout = _parse_mace_irrep_layout(model)
    print(
        f"[mace:{variant_norm}] Parsed irreps={layout['layer_irreps_str']} -> "
        f"C0={layout['c0']}, C1={layout['c1']}, C2={layout['c2']}, C_final={layout['c_final']}"
    )

    # Identify supported atomic numbers from z_table if exposed
    supported_zs: Optional[set] = None
    if hasattr(calc, "z_table") and hasattr(calc.z_table, "zs"):
        supported_zs = {int(z) for z in calc.z_table.zs}
    elif hasattr(model, "atomic_numbers"):
        supported_zs = {int(z) for z in model.atomic_numbers.detach().cpu().tolist()}

    # Optional PyG Batch helper for multi-molecule GPU batching
    try:
        from mace.tools.torch_geometric.batch import Batch as MaceBatch
    except Exception:
        MaceBatch = None

    charge_key = getattr(calc, "charge_key", "charge")
    spin_key = getattr(calc, "spin_key", "spin")

    def _make_atoms(mol: Dict[str, Any]) -> Atoms:
        atoms = Atoms(symbols=mol["symbols"], positions=mol["coords"])
        # Populate standard and calculator-configured charge/spin metadata
        atoms.info["charge"] = float(mol["charge"])
        atoms.info["total_charge"] = float(mol["charge"])
        atoms.info["spin"] = float(mol["spin"])
        atoms.info["total_spin"] = float(mol["spin"])
        atoms.info[charge_key] = float(mol["charge"])
        atoms.info[spin_key] = float(mol["spin"])
        return atoms

    def _empty_entry(mol: Dict[str, Any]) -> Dict[str, Any]:
        n_at = len(mol["symbols"])
        return {
            "h_l0": torch.zeros((n_at, layout["c0"]), dtype=torch.float16),
            "h_l1": torch.zeros((n_at, layout["c1"], 3), dtype=torch.float32),
            "h_l2": torch.zeros((n_at, layout["c2"], 5), dtype=torch.float16),
            "h_final_l0": torch.zeros((n_at, layout["c_final"]), dtype=torch.float16),
            "energy": torch.tensor(0.0, dtype=torch.float32),
            "forces_norm": torch.zeros((n_at,), dtype=torch.float32),
            "coords": _to_fp32(torch.from_numpy(mol["coords"])),
            "valid": False,
        }

    todo = [m for m in mols if m["mol_id"] not in cache]
    valid_todo: List[Dict[str, Any]] = []
    n_unsupported = 0
    for m in todo:
        if supported_zs is not None and not set(m["atomic_numbers"]).issubset(supported_zs):
            cache[m["mol_id"]] = _empty_entry(m)
            n_unsupported += 1
        else:
            valid_todo.append(m)

    if n_unsupported > 0:
        print(
            f"[mace:{variant_norm}] Masked {n_unsupported} molecules containing elements outside model z_table."
        )

    n_ok = 0
    n_fail = 0

    def _forward_batch_dict(batch_dict: Dict[str, Any], do_forces: bool) -> Dict[str, Any]:
        # Work on a shallow copy so any in-place model updates don't taint retries
        data = dict(batch_dict)
        if do_forces:
            with torch.enable_grad():
                if "positions" in data and isinstance(data["positions"], torch.Tensor):
                    data["positions"] = data["positions"].detach().requires_grad_(True)
                return model(data, training=False, compute_force=True)
        with torch.no_grad():
            return model(data, training=False, compute_force=False)

    def _run_mace_chunk(chunk: List[Dict[str, Any]]) -> None:
        nonlocal n_ok, n_fail
        try:
            if len(chunk) > 1 and MaceBatch is not None:
                from mace.data import AtomicData as MaceAtomicData, config_from_atoms as mace_config_from_atoms
                data_items = [
                    MaceAtomicData.from_config(
                        mace_config_from_atoms(_make_atoms(m)),
                        z_table=calc.z_table,
                        cutoff=float(calc.r_max),
                    )
                    for m in chunk
                ]
                batched = MaceBatch.from_data_list(data_items)
                batch_dict = {
                    k: (v.float().to(dev) if isinstance(v, torch.Tensor) and v.is_floating_point() else (v.to(dev) if isinstance(v, torch.Tensor) else v))
                    for k, v in batched.to_dict().items()
                }
            else:
                single_b = calc._atoms_to_batch(_make_atoms(chunk[0]))
                if hasattr(single_b, "to"):
                    single_b = single_b.to(dev)
                if hasattr(single_b, "to_dict"):
                    batch_dict = single_b.to_dict()
                elif isinstance(single_b, dict):
                    batch_dict = {
                        k: (v.to(dev) if isinstance(v, torch.Tensor) else v)
                        for k, v in single_b.items()
                    }
                else:
                    raise RuntimeError(f"Unexpected MACE batch object type: {type(single_b)}")

            try:
                out = _forward_batch_dict(batch_dict, do_forces=compute_forces)
            except RuntimeError as force_err:
                if compute_forces:
                    print(
                        f"[mace:{variant_norm}] Force pass failed ({force_err}); retrying without forces.",
                        file=sys.stderr,
                    )
                    out = _forward_batch_dict(batch_dict, do_forces=False)
                else:
                    raise

            node_feats = out["node_feats"].detach()
            energies = out.get("energy")
            forces = out.get("forces")
            if energies is not None:
                energies = energies.detach()
            if forces is not None:
                forces = forces.detach()

            ptr = batch_dict.get("ptr")
            if ptr is not None:
                ptr_list = [int(x) for x in ptr.detach().cpu().tolist()]
            else:
                ptr_list = [0]
                for m in chunk:
                    ptr_list.append(ptr_list[-1] + len(m["symbols"]))

            for idx, m in enumerate(chunk):
                s, e = ptr_list[idx], ptr_list[idx + 1]
                nf_i = node_feats[s:e]
                h_l0, h_l1, h_l2, h_final_l0 = _slice_mace_node_feats(nf_i, layout)
                if energies is not None and energies.numel() > idx:
                    e_val = energies.reshape(-1)[idx]
                else:
                    e_val = torch.tensor(0.0, dtype=torch.float32)
                if forces is not None and forces.shape[0] >= e:
                    f_norm = torch.linalg.vector_norm(forces[s:e].to(torch.float32), dim=-1)
                else:
                    f_norm = torch.zeros((e - s,), dtype=torch.float32)

                cache[m["mol_id"]] = {
                    "h_l0": _to_fp16(h_l0),
                    "h_l1": _to_fp32(h_l1),
                    "h_l2": _to_fp16(h_l2),
                    "h_final_l0": _to_fp16(h_final_l0),
                    "energy": _to_fp32(e_val.reshape(())),
                    "forces_norm": _to_fp32(f_norm),
                    "coords": _to_fp32(torch.from_numpy(m["coords"])),
                    "valid": True,
                }
                n_ok += 1
        except Exception as err:
            if len(chunk) > 1:
                for m in chunk:
                    _run_mace_chunk([m])
            else:
                m = chunk[0]
                n_fail += 1
                print(
                    f"[mace:{variant_norm}] Molecule '{m['mol_id']}' failed ({type(err).__name__}: {err}); "
                    "storing masked zeros.",
                    file=sys.stderr,
                )
                cache[m["mol_id"]] = _empty_entry(m)

    step = max(1, batch_size)
    for start in range(0, len(valid_todo), step):
        _run_mace_chunk(valid_todo[start : start + step])
        if (start // step) % 20 == 0:
            done = min(start + step, len(valid_todo))
            print(
                f"[mace:{variant_norm}] Processed {done}/{len(valid_todo)} valid molecules "
                f"({time.time() - t0:.1f}s)"
            )

    # Automatic live chiral verification on the first mirror pair (if present)
    mirror_pair = _find_first_mirror_pair(mols)
    mirror_report = _verify_mirror_pair_vectors(cache, mirror_pair, l0_key="h_l0", l1_key="h_l1")
    if mirror_report.get("checked"):
        print(f"[mace:{variant_norm}] Live chiral mirror verification: {json.dumps(mirror_report)}")
        if mirror_report.get("mirror_l0_max_diff", 1.0) > 1e-2:
            print(
                f"[mace:{variant_norm}] WARNING: mirror_l0_max_diff={mirror_report['mirror_l0_max_diff']} > 1e-2",
                file=sys.stderr,
            )
        if mirror_report.get("mirror_l1_equiv_err", 0.0) > 1e-2:
            print(
                f"[mace:{variant_norm}] WARNING: mirror_l1_equiv_err={mirror_report['mirror_l1_equiv_err']} > 1e-2",
                file=sys.stderr,
            )

    meta = {
        "encoder": f"mace_{variant_norm}",
        "model_variant": variant_norm,
        "device": dev,
        "compute_forces": compute_forces,
        "irreps": layout["layer_irreps_str"],
        "dims": {
            "c0": layout["c0"],
            "c1": layout["c1"],
            "c2": layout["c2"],
            "c_final": layout["c_final"],
        },
        "total_molecules": len(mols),
        "newly_extracted_ok": n_ok,
        "unsupported_elements_masked": n_unsupported,
        "newly_extracted_failed": n_fail,
        "elapsed_sec": round(time.time() - t0, 2),
        "mirror_check": mirror_report,
    }
    _save_cache_atomic(cache, out_path, meta)
    return cache


# ==============================================================================
# 3. AIMNet2-2025 Electronic Charges, Dipoles & AIM Embeddings Extractor
# ==============================================================================


def extract_aimnet2(
    molecules: Union[str, Path, Sequence[Dict[str, Any]]],
    out_path: Union[str, Path],
    model_id: str = "isayevlab/aimnet2-2025",
    device: str = "cuda",
    resume: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Extract AIMNet2 equilibrated charges, AIM embeddings, energy, and dipoles.

    Gracefully masks molecules containing elements outside AIMNet2's 14-element
    set (H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I) with zeros + `valid=False`.

    Cache format per `mol_id`:
      `{`
        `"aim": fp16(N, 256),`
        `"charges": fp32(N, 1),`
        `"local_dipole": fp32(N, 3),`    # q_i * (r_i - r_bar), exact 1o polar vector!
        `"dipole": fp32(3),`              # molecular dipole (e * Angstrom)
        `"energy": fp32(),`               # total energy (eV)
        `"coords": fp32(N, 3),`
        `"valid": bool,`
      `}`
    """
    t0 = time.time()
    dev = _resolve_device(device)
    mols = load_molecules(molecules)
    cache = _load_existing_cache(out_path, resume=resume)

    from aimnet.calculators import AIMNet2Calculator

    init_sig = inspect.signature(AIMNet2Calculator.__init__)
    if "device" in init_sig.parameters:
        calc = AIMNet2Calculator(model_id, device=dev)
    else:
        calc = AIMNet2Calculator(model_id)
        if hasattr(calc, "model") and hasattr(calc.model, "to"):
            try:
                calc.model.to(dev)
            except Exception:
                pass

    raw_calc_dev = getattr(calc, "device", None)
    calc_dev = torch.device(raw_calc_dev) if raw_calc_dev is not None else torch.device(dev)

    aim_dim = 256
    for entry in cache.values():
        if entry.get("valid", True) and "aim" in entry:
            aim_dim = int(entry["aim"].shape[-1])
            break

    def _empty_entry(mol: Dict[str, Any], dim: int) -> Dict[str, Any]:
        n_at = len(mol["symbols"])
        return {
            "aim": torch.zeros((n_at, dim), dtype=torch.float16),
            "charges": torch.zeros((n_at, 1), dtype=torch.float32),
            "local_dipole": torch.zeros((n_at, 3), dtype=torch.float32),
            "dipole": torch.zeros((3,), dtype=torch.float32),
            "energy": torch.tensor(0.0, dtype=torch.float32),
            "coords": _to_fp32(torch.from_numpy(mol["coords"])),
            "valid": False,
        }

    todo = [m for m in mols if m["mol_id"] not in cache]
    n_ok = 0
    n_unsupported = 0
    n_fail = 0

    for idx, m in enumerate(todo):
        if not set(m["atomic_numbers"]).issubset(AIMNET2_SUPPORTED_Z):
            cache[m["mol_id"]] = _empty_entry(m, aim_dim)
            n_unsupported += 1
            continue

        try:
            coords_t = torch.from_numpy(m["coords"]).to(dtype=torch.float32, device=calc_dev)
            nums_t = torch.tensor(m["atomic_numbers"], dtype=torch.long, device=calc_dev)

            def _fresh_aimnet_input() -> Dict[str, Any]:
                return {
                    "coord": coords_t.clone(),
                    "numbers": nums_t.clone(),
                    "charge": float(m["charge"]),
                }

            with torch.no_grad():
                feats = calc.extract_features(_fresh_aimnet_input()) if hasattr(calc, "extract_features") else {}
                # aimnet 0.2.6 API: run calc.model(calc.prepare_input(...)) directly to retrieve 'aim' (N+1, 256) + 'charges'
                if "aim" not in feats and hasattr(calc, "prepare_input") and hasattr(calc, "model"):
                    n_at = len(m["symbols"])
                    raw_inp = {
                        "coord": m["coords"].astype(np.float32),
                        "numbers": np.asarray(m["atomic_numbers"], dtype=np.int64),
                        "charge": float(m["charge"]),
                    }
                    prep = calc.prepare_input(raw_inp)
                    raw_out = calc.model(prep)
                    if "aim" in raw_out:
                        feats["aim"] = raw_out["aim"].detach()[:n_at]
                    if "charges" in raw_out:
                        feats["charges"] = raw_out["charges"].detach()[:n_at]
                    if "energy" in raw_out:
                        feats["energy"] = raw_out["energy"].detach().reshape(())
                # Run full forward if energy or charges are absent
                need_full = ("energy" not in feats) or ("charges" not in feats)
                full_out = calc(_fresh_aimnet_input()) if need_full else {}

            raw_aim = feats.get("aim", full_out.get("aim"))
            if raw_aim is None:
                raise RuntimeError(
                    f"AIMNet2 output did not include 'aim' key (keys={list(feats.keys()) + list(full_out.keys())})."
                )
            aim_t = torch.as_tensor(raw_aim, dtype=torch.float32)
            if aim_t.ndim == 3 and aim_t.shape[0] == 1:
                aim_t = aim_t.squeeze(0)
            aim_dim = int(aim_t.shape[-1])

            raw_q = feats.get("charges", full_out.get("charges"))
            if raw_q is None:
                charges_t = torch.zeros((len(m["symbols"]), 1), dtype=torch.float32)
            else:
                charges_t = torch.as_tensor(raw_q, dtype=torch.float32).reshape(-1, 1)

            raw_e = full_out.get("energy", feats.get("energy", 0.0))
            energy_t = torch.as_tensor(raw_e, dtype=torch.float32).reshape(())

            # Translation-invariant atom-centered local dipole: q_i * (r_i - r_bar)
            coords_cpu = torch.from_numpy(m["coords"]).to(torch.float32)
            charges_cpu = _to_fp32(charges_t)
            r_centered = coords_cpu - coords_cpu.mean(dim=0, keepdim=True)
            local_dipole = charges_cpu * r_centered  # (N, 3), exact 1o vector

            raw_dip = full_out.get("dipole", feats.get("dipole"))
            if raw_dip is not None:
                dipole_t = _to_fp32(torch.as_tensor(raw_dip, dtype=torch.float32).reshape(-1)[:3])
            else:
                dipole_t = local_dipole.sum(dim=0)  # (3,)

            cache[m["mol_id"]] = {
                "aim": _to_fp16(aim_t),
                "charges": charges_cpu,
                "local_dipole": _to_fp32(local_dipole),
                "dipole": _to_fp32(dipole_t),
                "energy": _to_fp32(energy_t),
                "coords": _to_fp32(coords_cpu),
                "valid": True,
            }
            n_ok += 1
        except Exception as err:
            n_fail += 1
            if n_fail <= 10:
                print(
                    f"[aimnet2] Molecule '{m['mol_id']}' failed ({type(err).__name__}: {err}); "
                    "storing masked zeros.",
                    file=sys.stderr,
                )
            cache[m["mol_id"]] = _empty_entry(m, aim_dim)

        if idx % 200 == 0 and idx > 0:
            print(f"[aimnet2] Processed {idx}/{len(todo)} molecules ({time.time() - t0:.1f}s)")

    # Reconcile aim_dim for any masked entries created before first valid molecule
    for entry in cache.values():
        if not entry.get("valid", True) and entry["aim"].shape[-1] != aim_dim:
            entry["aim"] = torch.zeros((entry["coords"].shape[0], aim_dim), dtype=torch.float16)

    meta = {
        "encoder": "aimnet2",
        "model_id": model_id,
        "device": dev,
        "aim_dim": aim_dim,
        "supported_elements": sorted(AIMNET2_SUPPORTED_Z),
        "total_molecules": len(mols),
        "newly_extracted_ok": n_ok,
        "unsupported_elements_masked": n_unsupported,
        "newly_extracted_failed": n_fail,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    _save_cache_atomic(cache, out_path, meta)
    return cache


# ==============================================================================
# 4. PET-rho-OMol25 Electron Density Multipole Extractor (via qpet / metatensor)
# ==============================================================================


def _radial_binning_matrix(n_in: int, n_out: int, cache_dict: Dict[Tuple[int, int], torch.Tensor]) -> torch.Tensor:
    """Deterministic radial-only projection matrix P in R^{n_out x n_in}.

    Acts purely along the radial auxiliary-basis index `n`, identically across
    all magnetic quantum numbers `m in {-l..+l}`, therefore strictly preserving
    SO(3) equivariance: P (C D^(l)(R)^T) == (P C) D^(l)(R)^T.

    - If n_in <= n_out: lossless identity embedding into slots 0..n_in-1 (zero-padded).
    - If n_in > n_out: smooth L2-normalized triangular-kernel radial binning.
    """
    key = (n_in, n_out)
    if key in cache_dict:
        return cache_dict[key]

    P = torch.zeros((n_out, n_in), dtype=torch.float32)
    if n_in <= n_out:
        for i in range(n_in):
            P[i, i] = 1.0
    else:
        # Smooth triangular overlap binning preserving radial locality and L2 norm
        in_pos = torch.linspace(0.0, float(n_out - 1), n_in)
        centers = torch.arange(n_out, dtype=torch.float32)
        for j in range(n_out):
            w = torch.clamp(1.0 - torch.abs(in_pos - centers[j]), min=0.0)
            norm = torch.linalg.vector_norm(w)
            if norm > 0:
                P[j] = w / norm
            else:
                nearest = int(round(j * (n_in - 1) / max(n_out - 1, 1)))
                P[j, nearest] = 1.0
    cache_dict[key] = P
    return P


def _find_density_tensormap(prediction: Any) -> Any:
    """Locate the underlying metatensor TensorMap inside a qpet prediction object."""

    def _is_tensormap(obj: Any) -> bool:
        return obj is not None and hasattr(obj, "keys") and hasattr(obj, "block") and hasattr(obj, "blocks")

    if _is_tensormap(prediction):
        return prediction

    candidates = []
    rho = getattr(prediction, "rho", None)
    if rho is not None:
        candidates.append(rho)
        for attr in ("coefficients", "tmap", "tensor_map", "tensor", "density", "_coefficients", "_tmap", "_tensor"):
            if hasattr(rho, attr):
                candidates.append(getattr(rho, attr))
        if hasattr(rho, "__dict__"):
            candidates.extend(rho.__dict__.values())

    for attr in ("coefficients", "tmap", "tensor_map", "tensor", "density", "_rho"):
        if hasattr(prediction, attr):
            candidates.append(getattr(prediction, attr))
    if hasattr(prediction, "__dict__"):
        candidates.extend(prediction.__dict__.values())

    for cand in candidates:
        if _is_tensormap(cand):
            return cand

    raise RuntimeError(
        f"Could not locate metatensor TensorMap on qpet prediction object of type {type(prediction)} "
        f"(rho type={type(rho)})."
    )


def _extract_tmap_raw_channels(
    tmap: Any,
    n_atoms: int,
    r0: int,
    r1: int,
    r2: int,
    l_max_power: int,
    bin_cache: Dict[Tuple[int, int], torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack metatensor TensorMap into unified (rho_l0, rho_l1, rho_l2, shell_power).

    Returns:
        rho_l0: (N, r0) float32
        rho_l1: (N, r1, 3) float32  (still in TensorMap m-order before axis calibration)
        rho_l2: (N, r2, 5) float32
        shell_power: (N, l_max_power + 1) float32 exact sum_{n,m} |c_{i,nlm}|^2
    """
    rho_l0 = torch.zeros((n_atoms, r0), dtype=torch.float32)
    rho_l1 = torch.zeros((n_atoms, r1, 3), dtype=torch.float32)
    rho_l2 = torch.zeros((n_atoms, r2, 5), dtype=torch.float32)
    shell_power = torch.zeros((n_atoms, l_max_power + 1), dtype=torch.float32)

    keys = tmap.keys
    key_names = list(keys.names)

    # Identify angular momentum key column
    l_col: Optional[int] = None
    for cand in ("o3_lambda", "l", "lambda", "spherical_harmonics_l", "angular_momentum"):
        if cand in key_names:
            l_col = key_names.index(cand)
            break

    # Identify parity/sigma key column (if present; keep standard polar harmonics sigma == +1)
    sigma_col: Optional[int] = None
    for cand in ("o3_sigma", "sigma", "parity"):
        if cand in key_names:
            sigma_col = key_names.index(cand)
            break

    all_blocks = list(tmap.blocks()) if hasattr(tmap, "blocks") else None
    for k_idx in range(len(keys)):
        key_entry = keys[k_idx]
        block = all_blocks[k_idx] if all_blocks is not None else tmap.block(key_entry)
        vals = block.values
        if not isinstance(vals, torch.Tensor):
            vals = torch.as_tensor(np.asarray(vals), dtype=torch.float32)
        else:
            vals = vals.detach().to(device="cpu", dtype=torch.float32)

        # Infer angular momentum degree ell
        if l_col is not None:
            ell = int(key_entry[l_col])
        else:
            # Infer from component dim: 2*ell + 1
            if vals.ndim == 3:
                ell = (vals.shape[1] - 1) // 2
            else:
                ell = 0

        if sigma_col is not None and int(key_entry[sigma_col]) < 0:
            # Skip pseudotensor blocks if any exist in exotic models
            continue

        # Standardize block tensor shape to (n_samples, 2*ell+1, n_radial)
        if vals.ndim == 2:
            vals = vals.unsqueeze(1)  # (n_samples, 1, n_radial)
        elif vals.ndim != 3:
            vals = vals.reshape(vals.shape[0], 2 * ell + 1, -1)

        if vals.shape[1] != 2 * ell + 1:
            # Some layouts may put (n_samples, n_radial, 2*ell+1)
            if vals.shape[2] == 2 * ell + 1:
                vals = vals.transpose(1, 2)
            else:
                continue

        # Locate atom index column in block.samples
        sample_names = list(block.samples.names)
        atom_col: Optional[int] = None
        for cand in ("atom", "center", "atom_id", "center_id"):
            if cand in sample_names:
                atom_col = sample_names.index(cand)
                break
        if atom_col is not None:
            atom_indices = [int(block.samples[s][atom_col]) for s in range(len(block.samples))]
        else:
            atom_indices = list(range(min(len(block.samples), n_atoms)))

        # Compute exact raw power spectrum p_{i, ell} = sum_{n, m} |c_{i, nlm}|^2
        # vals: (S, 2*ell+1, N_rad)
        raw_pow = vals.pow(2).sum(dim=(1, 2))  # (S,)
        n_rad = vals.shape[2]

        # Transpose to (S, N_rad, 2*ell+1) for radial-only projection
        c_srm = vals.transpose(1, 2).contiguous()

        if ell == 0:
            P0 = _radial_binning_matrix(n_rad, r0, bin_cache)  # (r0, N_rad)
            proj0 = torch.einsum("rn,sn->sr", P0, c_srm.squeeze(-1))  # (S, r0)
            for s_idx, a_idx in enumerate(atom_indices):
                if 0 <= a_idx < n_atoms:
                    rho_l0[a_idx] += proj0[s_idx]
                    if ell <= l_max_power:
                        shell_power[a_idx, ell] += raw_pow[s_idx]
        elif ell == 1:
            P1 = _radial_binning_matrix(n_rad, r1, bin_cache)  # (r1, N_rad)
            proj1 = torch.einsum("rn,snm->srm", P1, c_srm)  # (S, r1, 3)
            for s_idx, a_idx in enumerate(atom_indices):
                if 0 <= a_idx < n_atoms:
                    rho_l1[a_idx] += proj1[s_idx]
                    if ell <= l_max_power:
                        shell_power[a_idx, ell] += raw_pow[s_idx]
        elif ell == 2:
            P2 = _radial_binning_matrix(n_rad, r2, bin_cache)  # (r2, N_rad)
            proj2 = torch.einsum("rn,snm->srm", P2, c_srm)  # (S, r2, 5)
            for s_idx, a_idx in enumerate(atom_indices):
                if 0 <= a_idx < n_atoms:
                    rho_l2[a_idx] += proj2[s_idx]
                    if ell <= l_max_power:
                        shell_power[a_idx, ell] += raw_pow[s_idx]
        else:
            if 0 <= ell <= l_max_power:
                for s_idx, a_idx in enumerate(atom_indices):
                    if 0 <= a_idx < n_atoms:
                        shell_power[a_idx, ell] += raw_pow[s_idx]

    return rho_l0, rho_l1, rho_l2, shell_power


def _compute_density_pseudoscalars(rho_l1: torch.Tensor, n_triples: int = 16, eps: float = 1e-6) -> torch.Tensor:
    """Compute deterministic SO(3)-invariant, mirror-antisymmetric pseudoscalars from rho_l1.

    Args:
        rho_l1: (N, R1, 3) Cartesian (x, y, z) l=1 density multipoles.
    Returns:
        (N, 2 * n_triples) float32 tensor concatenating scale-free angular triple
        products and asinh-stabilized signed volumes.
    """
    n_atoms, r1, _ = rho_l1.shape
    if r1 < 3:
        return torch.zeros((n_atoms, 2 * n_triples), dtype=torch.float32)

    # Deterministic strided index triples covering low-, mid-, and high-frequency radial shells
    idx_u, idx_v, idx_w = [], [], []
    for k in range(n_triples):
        a = k % r1
        b = (a + 1 + (k // r1)) % r1
        c = (a + 2 + 2 * (k // r1)) % r1
        if b == a:
            b = (a + 1) % r1
        if c == a or c == b:
            c = (b + 1) % r1
        idx_u.append(a)
        idx_v.append(b)
        idx_w.append(c)

    u = rho_l1[:, idx_u, :]  # (N, T, 3)
    v = rho_l1[:, idx_v, :]
    w = rho_l1[:, idx_w, :]
    vol = (u * torch.cross(v, w, dim=-1)).sum(dim=-1)
    denom = (
        torch.sqrt(u.pow(2).sum(dim=-1) + eps * eps)
        * torch.sqrt(v.pow(2).sum(dim=-1) + eps * eps)
        * torch.sqrt(w.pow(2).sum(dim=-1) + eps * eps)
    )
    ang = vol / denom
    raw = torch.asinh(vol)
    return torch.cat([ang, raw], dim=-1)


def _build_qpet_mol(
    build_mole_fn: Any,
    symbols: List[str],
    coords: np.ndarray,
    charge: float,
    spin_mult: float,
    basis: str,
) -> Any:
    """Construct a PySCF Mole via `qpet.build_mole` with safe charge/spin parity."""
    q_int = int(round(charge))
    # PySCF spin = 2S = multiplicity - 1 (number of unpaired electrons)
    pyscf_spin = max(0, int(round(spin_mult)) - 1)
    n_electrons = sum(SYMBOL_TO_Z[s] for s in symbols) - q_int
    if (n_electrons - pyscf_spin) % 2 != 0:
        # Adjust spin parity by 1 to avoid PySCF hard crash on odd-electron neutral records
        pyscf_spin = 1 if pyscf_spin == 0 else pyscf_spin - 1

    sig = inspect.signature(build_mole_fn)
    kwargs: Dict[str, Any] = {}
    if "basis" in sig.parameters:
        kwargs["basis"] = basis
    if "charge" in sig.parameters:
        kwargs["charge"] = q_int
    if "spin" in sig.parameters:
        kwargs["spin"] = pyscf_spin

    return build_mole_fn(symbols, coords.tolist(), **kwargs)


def _calibrate_pet_rho_l1_axis_map(
    model: Any,
    build_mole_fn: Any,
    sample_mol: Dict[str, Any],
    r0: int,
    r1: int,
    r2: int,
    l_max_power: int,
    basis: str,
    bin_cache: Dict[Tuple[int, int], torch.Tensor],
) -> Tuple[List[int], List[float], Dict[str, Any]]:
    """Auto-calibrate the exact Cartesian (x, y, z) permutation/sign for PET-rho l=1.

    Real spherical harmonics in metatensor/sphericart typically order m=-1,0,+1 as
    (y, z, x) (permutation [2, 0, 1] -> (x, y, z)), whereas e3nn orders as (x, y, z).
    Testing a non-trivial SO(3) rotation empirically locks Cartesian alignment to
    < 1e-4 so downstream `ChiralSE3Scalarizer` mixes `rho_l1` and `coords` exactingly.
    """
    # Fixed proper rotation R in SO(3) mixing x, y, z distinctly
    a, b, g = 0.73, 1.11, 0.49
    Rz1 = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
    Ry = np.array([[math.cos(b), 0.0, math.sin(b)], [0.0, 1.0, 0.0], [-math.sin(b), 0.0, math.cos(b)]])
    Rz2 = np.array([[math.cos(g), -math.sin(g), 0.0], [math.sin(g), math.cos(g), 0.0], [0.0, 0.0, 1.0]])
    R_np = (Rz2 @ Ry @ Rz1).astype(np.float32)
    R_t = torch.from_numpy(R_np)

    coords_0 = sample_mol["coords"].astype(np.float32)
    coords_r = (coords_0 @ R_np.T).astype(np.float32)
    n_atoms = len(sample_mol["symbols"])

    mol_0 = _build_qpet_mol(build_mole_fn, sample_mol["symbols"], coords_0, sample_mol["charge"], sample_mol["spin"], basis)
    mol_r = _build_qpet_mol(build_mole_fn, sample_mol["symbols"], coords_r, sample_mol["charge"], sample_mol["spin"], basis)

    with torch.no_grad():
        pred_0 = model.predict(mol_0)
        pred_r = model.predict(mol_r)

    tmap_0 = _find_density_tensormap(pred_0)
    tmap_r = _find_density_tensormap(pred_r)
    _, raw_l1_0, _, _ = _extract_tmap_raw_channels(tmap_0, n_atoms, r0, r1, r2, l_max_power, bin_cache)
    _, raw_l1_r, _, _ = _extract_tmap_raw_channels(tmap_r, n_atoms, r0, r1, r2, l_max_power, bin_cache)
    if float(raw_l1_0.abs().max().item()) < 1e-5:
        raise ValueError("Sample molecule has near-zero rho_l1; retrying calibration on next molecule.")

    candidates = [
        ("yzx_to_xyz", [2, 0, 1], [1.0, 1.0, 1.0]),
        ("yzx_to_xyz_cs", [2, 0, 1], [-1.0, 1.0, -1.0]),
        ("xyz_native", [0, 1, 2], [1.0, 1.0, 1.0]),
        ("xyz_cs", [0, 1, 2], [-1.0, 1.0, -1.0]),
        ("zxy_to_xyz", [1, 2, 0], [1.0, 1.0, 1.0]),
    ]

    best_name = "yzx_to_xyz"
    best_perm = [2, 0, 1]
    best_signs = [1.0, 1.0, 1.0]
    best_err = float("inf")
    all_errs: Dict[str, float] = {}

    for name, perm, signs in candidates:
        s_t = torch.tensor(signs, dtype=torch.float32).view(1, 1, 3)
        v0 = raw_l1_0[:, :, perm] * s_t
        vr = raw_l1_r[:, :, perm] * s_t
        v0_rot = torch.einsum("ncj,kj->nck", v0, R_t)
        err = float((vr - v0_rot).abs().max().item())
        all_errs[name] = err
        if err < best_err:
            best_err = err
            best_name = name
            best_perm = perm
            best_signs = signs

    cal_info = {
        "selected_map": best_name,
        "perm": best_perm,
        "signs": best_signs,
        "so3_equiv_max_err": best_err,
        "candidate_errs": all_errs,
    }
    return best_perm, best_signs, cal_info


def extract_pet_rho(
    molecules: Union[str, Path, Sequence[Dict[str, Any]]],
    out_path: Union[str, Path],
    model_name: str = "pet-rho-omol",
    size: str = "l",
    device: str = "cuda",
    r0: int = 32,
    r1: int = 32,
    r2: int = 32,
    basis: str = "def2-svp",
    resume: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Extract fixed-width element-unified 3D electron density multipoles from PET-rho-OMol25.

    Runnable standalone in an isolated Python 3.12 + `qpet`/`metatrain` environment:
      `python -m quvis_mol.encoders --encoder pet_rho --molecules <jsonl> --out <pt> --device cuda`

    Cache format per `mol_id`:
      `{`
        `"rho_l0": fp16(N, R0),`
        `"rho_l1": fp32(N, R1, 3),`           # Cartesian (x,y,z), float32 for chiral precision!
        `"rho_l2": fp16(N, R2, 5),`
        `"rho_power": fp16(N, 6 + R1 + R2),`  # exact O(3)-invariant density power spectrum
        `"rho_pseudoscalars": fp32(N, 32),`   # deterministic 0o density chirality channels
        `"dipole": fp32(3),`                  # molecular electronic dipole from PET-rho
        `"coords": fp32(N, 3),`
        `"valid": bool,`
      `}`
    """
    t0 = time.time()
    dev = _resolve_device(device)
    mols = load_molecules(molecules)
    cache = _load_existing_cache(out_path, resume=resume)

    l_max_power = 5  # covers l = 0, 1, 2, 3, 4, 5 (6 shell slots)
    power_dim = (l_max_power + 1) + r1 + r2
    ps_dim = 32
    bin_cache: Dict[Tuple[int, int], torch.Tensor] = {}

    def _empty_entry(mol: Dict[str, Any]) -> Dict[str, Any]:
        n_at = len(mol["symbols"])
        return {
            "rho_l0": torch.zeros((n_at, r0), dtype=torch.float16),
            "rho_l1": torch.zeros((n_at, r1, 3), dtype=torch.float32),
            "rho_l2": torch.zeros((n_at, r2, 5), dtype=torch.float16),
            "rho_power": torch.zeros((n_at, power_dim), dtype=torch.float16),
            "rho_pseudoscalars": torch.zeros((n_at, ps_dim), dtype=torch.float32),
            "dipole": torch.zeros((3,), dtype=torch.float32),
            "coords": _to_fp32(torch.from_numpy(mol["coords"])),
            "valid": False,
        }

    # Prefer direct pyscf-free metatrain + metatomic.torch backend (fast batched MPS/CUDA, zero pyscf build deps!)
    use_metatomic_direct = False
    try:
        import metatomic.torch as mta
        from huggingface_hub import hf_hub_download
        from metatrain.utils.io import load_model as metatrain_load_model
        from vesin.metatomic import compute_requested_neighbors
        use_metatomic_direct = True
    except Exception:
        use_metatomic_direct = False

    if use_metatomic_direct:
        ckpt_file = f"models/{model_name}-{size}-v1.0.0.ckpt"
        ckpt_path = hf_hub_download("lab-cosmo/pet-rho", ckpt_file)
        atomistic = metatrain_load_model(ckpt_path).export().to(dev)
        dt = torch.float32 if dev in ("mps", "cuda") else torch.float64
        opts = mta.ModelEvaluationOptions(
            length_unit="angstrom",
            outputs={"mtt::rho_c_jfit_coulomb": mta.ModelOutput(per_atom=True)},
            selected_atoms=None,
        )

        # Metatensor / sphericart l=1 order is (y, z, x) -> perm [2, 0, 1] maps to Cartesian (x, y, z)
        l1_perm = [2, 0, 1]
        l1_signs = [1.0, 1.0, 1.0]
        l1_sign_t = torch.tensor(l1_signs, dtype=torch.float32).view(1, 1, 3)
        cal_info: Dict[str, Any] = {"selected_map": "metatensor_yzx_to_xyz", "perm": l1_perm, "signs": l1_signs, "backend": "metatomic_direct"}

        def _unpack_batched_tmap(tmap: Any, chunk_mols: List[Dict[str, Any]]) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
            out_list = [
                (
                    torch.zeros((len(m["symbols"]), r0), dtype=torch.float32),
                    torch.zeros((len(m["symbols"]), r1, 3), dtype=torch.float32),
                    torch.zeros((len(m["symbols"]), r2, 5), dtype=torch.float32),
                    torch.zeros((len(m["symbols"]), l_max_power + 1), dtype=torch.float32),
                )
                for m in chunk_mols
            ]
            keys = tmap.keys
            key_names = list(keys.names)
            l_col = key_names.index("o3_lambda") if "o3_lambda" in key_names else None
            sigma_col = key_names.index("o3_sigma") if "o3_sigma" in key_names else None
            all_blocks = list(tmap.blocks())
            for k_idx in range(len(keys)):
                key_entry = keys[k_idx]
                ell = int(key_entry[l_col]) if l_col is not None else 0
                if sigma_col is not None and int(key_entry[sigma_col]) < 0:
                    continue
                block = all_blocks[k_idx]
                vals = block.values.detach().to(device="cpu", dtype=torch.float32)
                if vals.ndim == 2:
                    vals = vals.unsqueeze(1)
                if vals.shape[1] != 2 * ell + 1 and vals.shape[2] == 2 * ell + 1:
                    vals = vals.transpose(1, 2)
                sample_names = list(block.samples.names)
                sys_col = sample_names.index("system") if "system" in sample_names else None
                atom_col = sample_names.index("atom") if "atom" in sample_names else None
                raw_pow = vals.pow(2).sum(dim=(1, 2))
                n_rad = vals.shape[2]
                c_srm = vals.transpose(1, 2).contiguous()

                if ell == 0:
                    proj = torch.einsum("rn,sn->sr", _radial_binning_matrix(n_rad, r0, bin_cache), c_srm.squeeze(-1))
                elif ell == 1:
                    proj = torch.einsum("rn,snm->srm", _radial_binning_matrix(n_rad, r1, bin_cache), c_srm)
                elif ell == 2:
                    proj = torch.einsum("rn,snm->srm", _radial_binning_matrix(n_rad, r2, bin_cache), c_srm)
                else:
                    proj = None

                samples_np = block.samples.values.cpu().numpy() if isinstance(block.samples.values, torch.Tensor) else np.asarray(block.samples.values)
                for s_idx in range(samples_np.shape[0]):
                    sys_i = int(samples_np[s_idx, sys_col]) if sys_col is not None else 0
                    at_i = int(samples_np[s_idx, atom_col]) if atom_col is not None else s_idx
                    if not (0 <= sys_i < len(out_list)):
                        continue
                    r0_t, r1_t, r2_t, sp_t = out_list[sys_i]
                    if not (0 <= at_i < r0_t.shape[0]):
                        continue
                    if ell == 0 and proj is not None:
                        r0_t[at_i] += proj[s_idx]
                    elif ell == 1 and proj is not None:
                        r1_t[at_i] += proj[s_idx]
                    elif ell == 2 and proj is not None:
                        r2_t[at_i] += proj[s_idx]
                    if 0 <= ell <= l_max_power:
                        sp_t[at_i, ell] += raw_pow[s_idx]
            return out_list

        todo = [m for m in mols if m["mol_id"] not in cache]
        n_ok = 0
        n_fail = 0
        pet_bs = 16 if dev in ("mps", "cuda") else 16

        def _run_pet_chunk(chunk: List[Dict[str, Any]]) -> None:
            nonlocal n_ok, n_fail
            try:
                systems = []
                for m in chunk:
                    pos_np = np.asarray(m["coords"], dtype=np.float64)
                    sys_obj = mta.System(
                        types=torch.tensor(m["atomic_numbers"], dtype=torch.int32),
                        positions=torch.tensor(pos_np, dtype=torch.float64),
                        cell=torch.zeros((3, 3), dtype=torch.float64),
                        pbc=torch.tensor([False, False, False]),
                    )
                    compute_requested_neighbors(sys_obj, system_length_unit="angstrom", model=atomistic)
                    systems.append(sys_obj.to(device=dev, dtype=dt))
                with torch.no_grad():
                    out_dict = atomistic(systems, opts, check_consistency=False)
                tmap = out_dict["mtt::rho_c_jfit_coulomb"]
                unpacked = _unpack_batched_tmap(tmap, chunk)
                for m, (rho_l0, raw_l1, rho_l2, shell_power) in zip(chunk, unpacked):
                    rho_l1 = raw_l1[:, :, l1_perm] * l1_sign_t
                    p_l1 = rho_l1.pow(2).sum(dim=-1)
                    p_l2 = rho_l2.pow(2).sum(dim=-1)
                    rho_power = torch.cat([shell_power, p_l1, p_l2], dim=-1)
                    rho_ps = _compute_density_pseudoscalars(rho_l1, n_triples=ps_dim // 2)
                    dipole_t = rho_l1.sum(dim=(0, 1))
                    cache[m["mol_id"]] = {
                        "rho_l0": _to_fp16(rho_l0),
                        "rho_l1": _to_fp32(rho_l1),
                        "rho_l2": _to_fp16(rho_l2),
                        "rho_power": _to_fp16(rho_power),
                        "rho_pseudoscalars": _to_fp32(rho_ps),
                        "dipole": _to_fp32(dipole_t),
                        "coords": _to_fp32(torch.from_numpy(m["coords"])),
                        "valid": True,
                    }
                    n_ok += 1
            except Exception as err:
                if len(chunk) > 1:
                    for m in chunk:
                        _run_pet_chunk([m])
                else:
                    m = chunk[0]
                    n_fail += 1
                    if n_fail <= 10:
                        print(f"[pet_rho] Molecule '{m['mol_id']}' failed ({type(err).__name__}: {err})", file=sys.stderr)
                    cache[m["mol_id"]] = _empty_entry(m)

        for start in range(0, len(todo), pet_bs):
            _run_pet_chunk(todo[start : start + pet_bs])
            if (start // pet_bs) % 10 == 0:
                done = min(start + pet_bs, len(todo))
                print(f"[pet_rho:metatomic] Processed {done}/{len(todo)} molecules ({time.time() - t0:.1f}s)", flush=True)

        mirror_pair = _find_first_mirror_pair(mols)
        mirror_report = _verify_mirror_pair_vectors(cache, mirror_pair, l0_key="rho_l0", l1_key="rho_l1")
        if mirror_report.get("checked"):
            print(f"[pet_rho] Live chiral mirror verification: {json.dumps(mirror_report)}")

        meta = {
            "encoder": "pet_rho",
            "backend": "metatomic_direct",
            "model_name": model_name,
            "size": size,
            "device": dev,
            "dims": {"r0": r0, "r1": r1, "r2": r2, "power_dim": power_dim, "pseudoscalar_dim": ps_dim},
            "l1_cartesian_calibration": cal_info,
            "total_molecules": len(mols),
            "newly_extracted_ok": n_ok,
            "newly_extracted_failed": n_fail,
            "elapsed_sec": round(time.time() - t0, 2),
            "mirror_check": mirror_report,
        }
        _save_cache_atomic(cache, out_path, meta)
        return cache

    from qpet import DensityModel, build_mole

    rel_sig = inspect.signature(DensityModel.from_release)
    rel_kwargs: Dict[str, Any] = {}
    if "size" in rel_sig.parameters:
        rel_kwargs["size"] = size
    if "device" in rel_sig.parameters:
        rel_kwargs["device"] = dev
    model = DensityModel.from_release(model_name, **rel_kwargs)
    if "device" not in rel_sig.parameters and hasattr(model, "to"):
        model = model.to(dev)

    # Auto-calibrate l=1 spherical harmonic -> Cartesian (x, y, z) alignment once
    l1_perm = [2, 0, 1]
    l1_signs = [1.0, 1.0, 1.0]
    cal_info = {"selected_map": "default_yzx_to_xyz", "calibrated": False}
    for candidate_mol in mols:
        if len(candidate_mol["symbols"]) >= 3:
            try:
                l1_perm, l1_signs, cal_info = _calibrate_pet_rho_l1_axis_map(
                    model=model,
                    build_mole_fn=build_mole,
                    sample_mol=candidate_mol,
                    r0=r0,
                    r1=r1,
                    r2=r2,
                    l_max_power=l_max_power,
                    basis=basis,
                    bin_cache=bin_cache,
                )
                cal_info["calibrated"] = True
                print(f"[pet_rho] Calibrated l=1 Cartesian map: {json.dumps(cal_info)}")
                break
            except Exception as cal_err:
                print(f"[pet_rho] Calibration skipped on '{candidate_mol['mol_id']}': {cal_err}", file=sys.stderr)

    l1_sign_t = torch.tensor(l1_signs, dtype=torch.float32).view(1, 1, 3)

    todo = [m for m in mols if m["mol_id"] not in cache]
    n_ok = 0
    n_fail = 0

    for idx, m in enumerate(todo):
        try:
            pyscf_mol = _build_qpet_mol(
                build_mole,
                m["symbols"],
                m["coords"],
                m["charge"],
                m["spin"],
                basis=basis,
            )
            with torch.no_grad():
                prediction = model.predict(pyscf_mol)

            tmap = _find_density_tensormap(prediction)
            rho_l0, raw_l1, rho_l2, shell_power = _extract_tmap_raw_channels(
                tmap=tmap,
                n_atoms=len(m["symbols"]),
                r0=r0,
                r1=r1,
                r2=r2,
                l_max_power=l_max_power,
                bin_cache=bin_cache,
            )
            # Align l=1 density multipoles into exact Cartesian (x, y, z)
            rho_l1 = raw_l1[:, :, l1_perm] * l1_sign_t

            # Exact O(3)-invariant density power spectrum:
            #   total per-shell power sum_{n,m}|c_{nlm}|^2 + per-radial-channel l=1,2 powers
            p_l1 = rho_l1.pow(2).sum(dim=-1)  # (N, r1)
            p_l2 = rho_l2.pow(2).sum(dim=-1)  # (N, r2)
            rho_power = torch.cat([shell_power, p_l1, p_l2], dim=-1)  # (N, 6 + r1 + r2)

            # Density chiral pseudoscalars from rho_l1
            rho_ps = _compute_density_pseudoscalars(rho_l1, n_triples=ps_dim // 2)

            # Predicted molecular dipole from qpet
            dipole_t = torch.zeros((3,), dtype=torch.float32)
            if hasattr(prediction, "rho") and hasattr(prediction.rho, "dipole"):
                try:
                    dip = prediction.rho.dipole()
                    dipole_t = torch.as_tensor(np.asarray(dip), dtype=torch.float32).reshape(-1)[:3]
                except Exception:
                    pass

            cache[m["mol_id"]] = {
                "rho_l0": _to_fp16(rho_l0),
                "rho_l1": _to_fp32(rho_l1),
                "rho_l2": _to_fp16(rho_l2),
                "rho_power": _to_fp16(rho_power),
                "rho_pseudoscalars": _to_fp32(rho_ps),
                "dipole": _to_fp32(dipole_t),
                "coords": _to_fp32(torch.from_numpy(m["coords"])),
                "valid": True,
            }
            n_ok += 1
        except Exception as err:
            n_fail += 1
            if n_fail <= 10:
                print(
                    f"[pet_rho] Molecule '{m['mol_id']}' failed ({type(err).__name__}: {err}); "
                    "storing masked zeros.",
                    file=sys.stderr,
                )
            cache[m["mol_id"]] = _empty_entry(m)

        if idx % 100 == 0 and idx > 0:
            print(f"[pet_rho:{model_name}-{size}] Processed {idx}/{len(todo)} molecules ({time.time() - t0:.1f}s)")

    # Automatic live chiral verification on the first mirror pair (if present)
    mirror_pair = _find_first_mirror_pair(mols)
    mirror_report = _verify_mirror_pair_vectors(cache, mirror_pair, l0_key="rho_l0", l1_key="rho_l1")
    if mirror_report.get("checked"):
        print(f"[pet_rho] Live chiral mirror verification: {json.dumps(mirror_report)}")

    meta = {
        "encoder": "pet_rho",
        "model_name": model_name,
        "size": size,
        "basis": basis,
        "device": dev,
        "dims": {
            "r0": r0,
            "r1": r1,
            "r2": r2,
            "power_dim": power_dim,
            "pseudoscalar_dim": ps_dim,
        },
        "l1_cartesian_calibration": cal_info,
        "total_molecules": len(mols),
        "newly_extracted_ok": n_ok,
        "newly_extracted_failed": n_fail,
        "elapsed_sec": round(time.time() - t0, 2),
        "mirror_check": mirror_report,
    }
    _save_cache_atomic(cache, out_path, meta)
    return cache


# ==============================================================================
# 5. Optional Meta FAIRChem UMA-s-1p1 Extractor (OMol25 Universal Interatomic)
# ==============================================================================


def extract_uma_s(
    molecules: Union[str, Path, Sequence[Dict[str, Any]]],
    out_path: Union[str, Path],
    model_name: str = "uma-s-1p1",
    task_name: str = "omol",
    device: str = "cuda",
    resume: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Extract atom-level equivariant embeddings, energies, and force norms from FAIRChem UMA-s-1p1.

    Requires `fairchem-core>=2.0` and an authorized HuggingFace token (`HF_TOKEN`) for the
    gated `facebook/UMA` checkpoint. Emits clear setup instructions if unavailable.
    """
    t0 = time.time()
    dev = _resolve_device(device)
    try:
        from ase import Atoms
        from fairchem.core import FAIRChemCalculator, pretrained_mlip  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "UMA-s-1p1 extraction requires `fairchem-core>=2.0` (`pip install fairchem-core`) "
            "and access to the gated HuggingFace model `facebook/UMA` (export HF_TOKEN=...). "
            "For zero-gating 83-element OMol25 coverage, use `--encoder mace_omol`."
        ) from exc

    try:
        predictor = pretrained_mlip.get_predict_unit(model_name, device=dev)
        calc = FAIRChemCalculator(predictor, task_name=task_name)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load FAIRChem UMA model '{model_name}' ({type(exc).__name__}: {exc}). "
            "Ensure you have accepted the license at https://huggingface.co/facebook/UMA and "
            "exported HF_TOKEN, or use `--encoder mace_omol`."
        ) from exc

    mols = load_molecules(molecules)
    cache = _load_existing_cache(out_path, resume=resume)
    todo = [m for m in mols if m["mol_id"] not in cache]

    captured: Dict[str, torch.Tensor] = {}
    hook_handle = None
    backbone = getattr(getattr(predictor, "model", None), "backbone", None)
    if backbone is not None:
        def _cap_hook(_mod: Any, _inp: Any, out: Any) -> None:
            if isinstance(out, dict):
                for k in ("node_embedding", "x", "h"):
                    if k in out and isinstance(out[k], torch.Tensor):
                        captured["node"] = out[k].detach()
                        return
            elif isinstance(out, torch.Tensor):
                captured["node"] = out.detach()
        hook_handle = backbone.register_forward_hook(_cap_hook)

    n_ok, n_fail = 0, 0
    try:
        for m in todo:
            captured.clear()
            try:
                atoms = Atoms(symbols=m["symbols"], positions=m["coords"])
                atoms.info["charge"] = int(round(m["charge"]))
                atoms.info["spin"] = int(round(m["spin"]))
                atoms.calc = calc
                energy = float(atoms.get_potential_energy())
                forces = np.asarray(atoms.get_forces(), dtype=np.float32)
                fnorm = np.linalg.norm(forces, axis=-1)
                n_at = len(m["symbols"])
                node = captured.get("node")
                if node is not None and node.ndim == 3 and node.shape[0] == n_at:
                    # Spherical tensor layout (N, (L+1)^2, C): l=0 at idx 0, l=1 at idx 1:4, l=2 at idx 4:9
                    h_l0 = node[:, 0, :]
                    h_l1 = node[:, 1:4, :].transpose(1, 2) if node.shape[1] >= 4 else torch.zeros((n_at, 1, 3))
                    h_l2 = node[:, 4:9, :].transpose(1, 2) if node.shape[1] >= 9 else torch.zeros((n_at, 0, 5))
                elif node is not None and node.ndim == 2 and node.shape[0] == n_at:
                    h_l0 = node
                    h_l1 = torch.zeros((n_at, 1, 3))
                    h_l2 = torch.zeros((n_at, 0, 5))
                else:
                    h_l0 = torch.zeros((n_at, 256))
                    h_l1 = torch.zeros((n_at, 1, 3))
                    h_l2 = torch.zeros((n_at, 0, 5))
                cache[m["mol_id"]] = {
                    "h_l0": _to_fp16(h_l0),
                    "h_l1": _to_fp32(h_l1),
                    "h_l2": _to_fp16(h_l2),
                    "h_final_l0": _to_fp16(h_l0),
                    "energy": torch.tensor(energy, dtype=torch.float32),
                    "forces_norm": _to_fp32(torch.from_numpy(fnorm)),
                    "coords": _to_fp32(torch.from_numpy(m["coords"])),
                    "valid": True,
                }
                n_ok += 1
            except Exception as err:
                n_fail += 1
                if n_fail <= 5:
                    print(f"[uma_s] Molecule '{m['mol_id']}' failed ({type(err).__name__}: {err})", file=sys.stderr)
                n_at = len(m["symbols"])
                cache[m["mol_id"]] = {
                    "h_l0": torch.zeros((n_at, 256), dtype=torch.float16),
                    "h_l1": torch.zeros((n_at, 1, 3), dtype=torch.float32),
                    "h_l2": torch.zeros((n_at, 0, 5), dtype=torch.float16),
                    "h_final_l0": torch.zeros((n_at, 256), dtype=torch.float16),
                    "energy": torch.tensor(0.0, dtype=torch.float32),
                    "forces_norm": torch.zeros((n_at,), dtype=torch.float32),
                    "coords": _to_fp32(torch.from_numpy(m["coords"])),
                    "valid": False,
                }
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    meta = {
        "encoder": "uma_s",
        "model_name": model_name,
        "task_name": task_name,
        "device": dev,
        "total_molecules": len(mols),
        "newly_extracted_ok": n_ok,
        "newly_extracted_failed": n_fail,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    _save_cache_atomic(cache, out_path, meta)
    return cache


# ==============================================================================
# CLI Entrypoint
# ==============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified quantum/3D molecular feature extraction & chiral symmetry verification."
    )
    parser.add_argument(
        "--encoder",
        type=str,
        required=True,
        choices=[
            "unimol2",
            "mace_off_large",
            "mace_off_medium",
            "mace_omol",
            "uma_s",
            "aimnet2",
            "pet_rho",
            "verify_symmetry",
        ],
        help="Encoder extractor or symmetry verification suite to run.",
    )
    parser.add_argument(
        "--molecules",
        type=str,
        default=None,
        help="Path to canonical molecules.jsonl (required for all encoders except verify_symmetry).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output .pt cache path (or optional JSON report path for verify_symmetry).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Execution device (cuda or cpu; falls back to cpu if CUDA unavailable).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for Uni-Mol2 / MACE extraction.",
    )
    parser.add_argument(
        "--model-size",
        type=str,
        default=None,
        help="Optional size override (e.g. '84m' for unimol2, 'l' for pet_rho).",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=None,
        help="Optional model ID override (e.g. 'isayevlab/aimnet2-2025' or 'pet-rho-omol').",
    )
    parser.add_argument(
        "--no-forces",
        action="store_true",
        help="Disable force computation in MACE extractors (leaves forces_norm=0).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of molecules to load (useful for smoke tests).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from an existing .pt cache at --out, skipping cached mol_ids.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    dev = _resolve_device(args.device)

    if args.encoder == "verify_symmetry":
        try:
            from quvis_mol.chiral_bridge import verify_chiral_symmetry
        except ImportError:
            from chiral_bridge import verify_chiral_symmetry

        report = verify_chiral_symmetry(device=dev, verbose=True)
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with out_p.open("w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
        return

    if not args.molecules or not args.out:
        parser.error(f"--molecules and --out are required for --encoder {args.encoder}")

    mols = load_molecules(args.molecules, limit=args.limit)
    print(f"[encoders] Loaded {len(mols)} molecules from {args.molecules} -> encoder={args.encoder}, device={dev}")

    if args.encoder == "unimol2":
        extract_unimol2(
            molecules=mols,
            out_path=args.out,
            model_size=args.model_size or "84m",
            device=dev,
            batch_size=args.batch_size,
            resume=args.resume,
        )
    elif args.encoder == "mace_off_large":
        extract_mace(
            molecules=mols,
            out_path=args.out,
            model_variant="off23_large",
            device=dev,
            batch_size=min(args.batch_size, 32),
            compute_forces=not args.no_forces,
            resume=args.resume,
        )
    elif args.encoder == "mace_off_medium":
        extract_mace(
            molecules=mols,
            out_path=args.out,
            model_variant="off23_medium",
            device=dev,
            batch_size=args.batch_size,
            compute_forces=not args.no_forces,
            resume=args.resume,
        )
    elif args.encoder == "mace_omol":
        extract_mace(
            molecules=mols,
            out_path=args.out,
            model_variant="omol0_xl",
            device=dev,
            batch_size=min(args.batch_size, 8),
            compute_forces=not args.no_forces,
            resume=args.resume,
        )
    elif args.encoder == "uma_s":
        extract_uma_s(
            molecules=mols,
            out_path=args.out,
            model_name=args.model_id or "uma-s-1p1",
            device=dev,
            resume=args.resume,
        )
    elif args.encoder == "aimnet2":
        extract_aimnet2(
            molecules=mols,
            out_path=args.out,
            model_id=args.model_id or "isayevlab/aimnet2-2025",
            device=dev,
            resume=args.resume,
        )
    elif args.encoder == "pet_rho":
        extract_pet_rho(
            molecules=mols,
            out_path=args.out,
            model_name=args.model_id or "pet-rho-omol",
            size=args.model_size or "l",
            device=dev,
            resume=args.resume,
        )
    else:
        raise ValueError(f"Unknown encoder: {args.encoder}")


if __name__ == "__main__":
    main()
