"""Unified Multi-Seed Training Loop for Quantum-Vision Molecular LLM (`QuVis-Mol`).

Supports:
  - Mode A (`fast_probe`): standalone chemical Transformer/MLP probe (<2 min on L4)
  - Mode B (`llm_full`): `Qwen/Qwen3-4B-Instruct-2507` (bf16 + gradient checkpointing
    + PEFT LoRA r=16, alpha=32) + Bridge (`layer0_mlp` | `qformer` | `chem_deepstack`)
  - All 6 encoder arms (`smiles_only`, `unimol2`, `mace_l0`, `mace_chiral`,
    `electronic_only`, `quantum_vision`) + `random_encoder` anti-illusion control
  - Strict equal step budget (`--max-steps`) and equal LoRA parameter count across arms
  - Counterfactual Anti-Shortcut Margin Loss (`MolPO`-style) with checkpoint-safe
    decoupled 2-pass exact gradient accumulation
  - Deterministic seeding, bf16 autocast, cosine LR, gradient clipping, early stopping,
    atomic checkpoint saving (`state/latest` & `state/best.pt`), and `config.json`

CLI:
  python -m quvis_mol.train \\
      --mode <fast_probe|llm_full> \\
      --arm <arm> \\
      --bridge <layer0_mlp|qformer|chem_deepstack> \\
      --benchmarks <list> \\
      --data-dir <dir> \\
      --cache-dir <dir> \\
      --out-dir <dir> \\
      --seed <int> \\
      --prompt-mode <with_smiles|blind|mixed> \\
      --counterfactual-weight <float>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Sampler

from quvis_mol.model import (
    FP2D_DIM,
    QM9_PROPERTIES,
    VALID_ARMS,
    VALID_BRIDGES,
    VALID_MODES,
    FeatureDims,
    ModelConfig,
    QuantumVisionLLM,
    canonical_benchmark,
    compute_counterfactual_margin_weights,
    make_derangement,
    resolve_device_and_dtype,
)

logger = logging.getLogger("quvis.train")

ALL_BENCHMARKS: Tuple[str, ...] = (
    "conformer_delta_e",
    "chiral_mirror",
    "chiral_axial",
    "qm9_electronic",
    "regiosqm",
    "moleculeace",
    "seechem_3d",
)

EXTENDED_BENCHMARKS: Tuple[str, ...] = ALL_BENCHMARKS + (
    "spice2_conformers",
    "chem_instruct",
)

VERIFIABLE_GRPO_BENCHMARKS = frozenset(
    {"conformer_delta_e", "chiral_mirror", "chiral_axial", "seechem_3d"}
)


# ---------------------------------------------------------------------------
# Deterministic Seeding & Atomic IO Utilities
# ---------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def _worker_init_fn(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=False)
    os.replace(tmp, path)


def atomic_torch_save(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / (path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def parse_benchmark_list(raw: Sequence[str]) -> List[str]:
    items: List[str] = []
    for entry in raw:
        for tok in entry.split(","):
            t = tok.strip()
            if not t:
                continue
            tl = t.lower()
            if tl == "all":
                for b in ALL_BENCHMARKS:
                    if b not in items:
                        items.append(b)
                continue
            if tl == "all_v2":
                for b in EXTENDED_BENCHMARKS:
                    if b not in items:
                        items.append(b)
                continue
            # Preserve raw directory name for spice2_conformers so on-disk data loads cleanly
            if tl in ("spice2_conformers", "spice2"):
                bm = "spice2_conformers"
            else:
                bm = canonical_benchmark(t)
            if bm not in items:
                items.append(bm)
    if not items:
        return list(ALL_BENCHMARKS)
    return items


# ---------------------------------------------------------------------------
# Feature Cache Loader (`src/encoders.py` `.pt` caches + `molecules.jsonl`)
# ---------------------------------------------------------------------------

_RDKIT_FP2D_CACHE_READY: Optional[bool] = None
_RDKIT_MORGAN_GEN: Any = None
_RDKIT_SMARTS_CACHE: Dict[str, Any] = {}


def compute_fp2d_vector(smiles: str) -> Optional[np.ndarray]:
    """Compute 2231-dim discrete 2D substructure + MedChem descriptor vector for MoleculeACE:
      - 2048 log1p-count chiral Morgan ECFP4 (radius=2)
      -  167 MACCS structural keys
      -   16 normalized MedChem descriptors (MW, LogP, TPSA, HBD, HBA, RotB, Arom/Aliph rings,
             Fsp3, HeavyCount, FormalCharge, QED, basic amines, carboxylic acids, amidines, halogens)
    """
    global _RDKIT_FP2D_CACHE_READY, _RDKIT_MORGAN_GEN
    if not smiles:
        return None
    if _RDKIT_FP2D_CACHE_READY is False:
        return None
    try:
        from rdkit import Chem, RDLogger  # type: ignore
        from rdkit.Chem import Descriptors, MACCSkeys, QED, rdMolDescriptors  # type: ignore

        if _RDKIT_FP2D_CACHE_READY is None:
            RDLogger.DisableLog("rdApp.*")
            try:
                from rdkit.Chem import rdFingerprintGenerator  # type: ignore

                _RDKIT_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(
                    radius=2, fpSize=2048, includeChirality=True
                )
            except Exception:
                _RDKIT_MORGAN_GEN = None
            for nm, sma in (
                ("basic_amine", "[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(N=*);!$(n)]"),
                ("acid", "C(=O)[OX2H1,OX1-]"),
                ("amidine", "[CX3](=[NX2])[NX3]"),
                ("halogen", "[F,Cl,Br,I]"),
            ):
                _RDKIT_SMARTS_CACHE[nm] = Chem.MolFromSmarts(sma)
            _RDKIT_FP2D_CACHE_READY = True

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        if _RDKIT_MORGAN_GEN is not None:
            ecfp = np.log1p(_RDKIT_MORGAN_GEN.GetCountFingerprintAsNumPy(mol).astype(np.float32))
        else:
            from rdkit.Chem import AllChem  # type: ignore

            fp_c = AllChem.GetHashedMorganFingerprint(mol, 2, nBits=2048, useChirality=True)
            ecfp = np.zeros((2048,), dtype=np.float32)
            for k, v in fp_c.GetNonzeroElements().items():
                ecfp[int(k) % 2048] = math.log1p(float(v))

        maccs_bv = MACCSkeys.GenMACCSKeys(mol)
        maccs = np.zeros((167,), dtype=np.float32)
        for bit_i in maccs_bv.GetOnBits():
            if 0 <= bit_i < 167:
                maccs[bit_i] = 1.0

        mw = float(Descriptors.MolWt(mol)) / 500.0
        logp = float(Descriptors.MolLogP(mol)) / 5.0
        tpsa = float(rdMolDescriptors.CalcTPSA(mol)) / 150.0
        hbd = float(rdMolDescriptors.CalcNumHBD(mol)) / 5.0
        hba = float(rdMolDescriptors.CalcNumHBA(mol)) / 10.0
        rot = float(rdMolDescriptors.CalcNumRotatableBonds(mol)) / 10.0
        arom = float(rdMolDescriptors.CalcNumAromaticRings(mol)) / 5.0
        aliph = float(rdMolDescriptors.CalcNumAliphaticRings(mol)) / 5.0
        fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
        heavy = float(mol.GetNumHeavyAtoms()) / 40.0
        fchg = float(Chem.GetFormalCharge(mol)) / 2.0
        try:
            qed_v = float(QED.qed(mol))
        except Exception:
            qed_v = 0.5
        n_amine = float(len(mol.GetSubstructMatches(_RDKIT_SMARTS_CACHE["basic_amine"]))) / 3.0 if _RDKIT_SMARTS_CACHE.get("basic_amine") else 0.0
        n_acid = float(len(mol.GetSubstructMatches(_RDKIT_SMARTS_CACHE["acid"]))) / 2.0 if _RDKIT_SMARTS_CACHE.get("acid") else 0.0
        n_amid = float(len(mol.GetSubstructMatches(_RDKIT_SMARTS_CACHE["amidine"]))) / 2.0 if _RDKIT_SMARTS_CACHE.get("amidine") else 0.0
        n_hal = float(len(mol.GetSubstructMatches(_RDKIT_SMARTS_CACHE["halogen"]))) / 4.0 if _RDKIT_SMARTS_CACHE.get("halogen") else 0.0
        medchem = np.clip(
            np.array(
                [mw, logp, tpsa, hbd, hba, rot, arom, aliph, fsp3, heavy, fchg, qed_v, n_amine, n_acid, n_amid, n_hal],
                dtype=np.float32,
            ),
            -5.0,
            5.0,
        )
        out = np.concatenate([ecfp, maccs, medchem], axis=0)
        assert out.shape[0] == FP2D_DIM
        return out
    except Exception:
        if _RDKIT_FP2D_CACHE_READY is None:
            _RDKIT_FP2D_CACHE_READY = False
        return None


class FeatureCacheStore:
    """Unified read-only feature cache merging `molecules.jsonl` geometry with
    all encoder `.pt` caches (`unimol2`, `mace`, `pet_rho`, `aimnet2`).
    """

    def __init__(self) -> None:
        self._store: Dict[str, Dict[str, Any]] = {}
        self.loaded_files: List[str] = []

    def __len__(self) -> int:
        return len(self._store)

    def __contains__(self, mol_id: str) -> bool:
        return mol_id in self._store

    def get(self, mol_id: str) -> Dict[str, Any]:
        entry = self._store.get(mol_id)
        if entry is None:
            return {"mol_id": mol_id, "z": [6], "pos": [[0.0, 0.0, 0.0]]}
        return entry

    def all_mol_ids(self) -> List[str]:
        return list(self._store.keys())

    def load_molecules_jsonl(self, data_dir: Path, benchmarks: Sequence[str]) -> None:
        """Load base 3D coordinates, atomic numbers, and SMILES from `molecules.jsonl`."""
        candidates: List[Path] = []
        for bm in benchmarks:
            for dir_name in dict.fromkeys((bm, canonical_benchmark(bm))):
                p = data_dir / dir_name / "molecules.jsonl"
                if p.exists() and p not in candidates:
                    candidates.append(p)
        root_mol = data_dir / "molecules.jsonl"
        if root_mol.exists() and root_mol not in candidates:
            candidates.append(root_mol)

        for path in candidates:
            is_molace_path = "moleculeace" in str(path.parent.name).lower()
            fp2d_cache_path = path.parent / "molecules_fp2d.pt"
            fp2d_disk: Dict[str, torch.Tensor] = {}
            fp2d_dirty = False
            if is_molace_path and fp2d_cache_path.exists():
                try:
                    loaded_fp = torch.load(fp2d_cache_path, map_location="cpu", weights_only=False)
                    if isinstance(loaded_fp, dict):
                        fp2d_disk = loaded_fp
                except Exception:
                    fp2d_disk = {}

            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    mid = str(rec["mol_id"])
                    slot = self._store.setdefault(mid, {"mol_id": mid})
                    if "atomic_numbers" in rec and "z" not in slot:
                        slot["z"] = torch.tensor(rec["atomic_numbers"], dtype=torch.long)
                    if "coords" in rec and "pos" not in slot:
                        slot["pos"] = torch.tensor(rec["coords"], dtype=torch.float32)
                    if "formal_charge" in rec and "formal_charge" not in slot:
                        slot["formal_charge"] = float(rec["formal_charge"])
                    if "smiles" in rec and "smiles" not in slot:
                        slot["smiles"] = rec["smiles"]
                    if "canonical_smiles" in rec and "canonical_smiles" not in slot:
                        slot["canonical_smiles"] = rec["canonical_smiles"]
                    if "isomeric_smiles" in rec and "isomeric_smiles" not in slot:
                        slot["isomeric_smiles"] = rec["isomeric_smiles"]
                    # Only load frozen physics-engine encoder_conformer_energies_kcal (never DFT labels!)
                    ce = rec.get("encoder_conformer_energies_kcal")
                    if ce is None and isinstance(rec.get("metadata"), dict):
                        ce = rec["metadata"].get("encoder_conformer_energies_kcal")
                    if ce is not None and "encoder_conformer_energies_kcal" not in slot:
                        slot["encoder_conformer_energies_kcal"] = torch.tensor(ce, dtype=torch.float32)

                    # Compute & cache discrete 2D ECFP4 + MACCS + MedChem features strictly for MoleculeACE
                    rec_bm = canonical_benchmark(str(rec.get("benchmark", "")))
                    if (is_molace_path or rec_bm == "moleculeace") and "fp_2d" not in slot:
                        if mid in fp2d_disk:
                            slot["fp_2d"] = fp2d_disk[mid].float()
                        else:
                            smi_src = str(rec.get("isomeric_smiles") or rec.get("smiles") or rec.get("canonical_smiles") or "")
                            vec = compute_fp2d_vector(smi_src)
                            if vec is not None:
                                t_fp = torch.from_numpy(vec)
                                slot["fp_2d"] = t_fp
                                fp2d_disk[mid] = t_fp.half()
                                fp2d_dirty = True

            if is_molace_path and fp2d_dirty and fp2d_disk:
                try:
                    torch.save(fp2d_disk, fp2d_cache_path)
                    logger.info("Cached %d 2D ECFP4+MedChem vectors -> %s", len(fp2d_disk), fp2d_cache_path)
                except Exception as exc:
                    logger.warning("Could not write fp2d cache %s (%s); continuing in memory.", fp2d_cache_path, exc)

    @staticmethod
    def _classify_encoder_hint(path: Path) -> str:
        s = f"{path.parent.name}/{path.stem}".lower()
        if "unimol" in s:
            return "unimol"
        if "mace" in s:
            return "mace"
        if "pet_rho" in s or "petrho" in s or "rho" in s or "qpet" in s:
            return "pet_rho"
        if "aimnet" in s:
            return "aimnet"
        return "generic"

    @staticmethod
    def _merge_mol_entry(slot: Dict[str, Any], raw: Dict[str, Any], enc_hint: str) -> None:
        for k, v in raw.items():
            if v is None:
                continue
            kl = str(k).lower()
            # Namespace encoder-specific keys cleanly so unimol2 `h_l0` never collides with mace `h_l0`
            if enc_hint == "unimol":
                if kl in ("h_l0", "atom", "atom_repr", "atomic_repr", "atomic_reprs", "node_feats", "embeddings", "h"):
                    slot["unimol_atom"] = v
                elif kl in ("cls", "mol", "mol_repr", "cls_repr", "graph_repr"):
                    slot["unimol_mol"] = v
                elif kl in ("coords", "pos", "positions") and "pos" not in slot:
                    slot["pos"] = v
                continue
            if enc_hint == "mace":
                if kl in ("l0", "h0", "h_l0", "scalars", "node_l0"):
                    slot["mace_l0"] = v
                elif kl in ("l1", "h1", "h_l1", "vectors", "node_l1"):
                    slot["mace_l1"] = v
                elif kl in ("l2", "h2", "h_l2", "tensors", "node_l2"):
                    slot["mace_l2"] = v
                elif kl in ("h_final_l0", "l0_final", "h0_final", "h_l0_final", "final", "last_l0"):
                    slot["mace_l0_final"] = v
                elif kl in ("forces_norm",):
                    slot["mace_forces_norm"] = v
                elif kl in ("forces", "grad"):
                    slot["mace_forces"] = v
                elif kl in ("energy", "e"):
                    slot["mace_energy"] = v
                elif kl == "valid":
                    slot["mace_valid"] = bool(v)
                elif kl in ("coords", "pos", "positions") and "pos" not in slot:
                    slot["pos"] = v
                continue
            if enc_hint == "pet_rho":
                if kl in ("l0", "c0", "rho_l0", "monopole", "h_l0"):
                    slot["rho_l0"] = v
                elif kl in ("l1", "c1", "rho_l1", "dipole_coeffs", "h_l1"):
                    slot["rho_l1"] = v
                elif kl in ("l2", "c2", "rho_l2", "quadrupole_coeffs", "h_l2"):
                    slot["rho_l2"] = v
                elif kl in ("rho_power", "rho_pseudoscalars"):
                    slot[kl] = v
                elif kl in ("dipole", "dip") and "aimnet_dipole" not in slot:
                    slot["dipole"] = v
                elif kl in ("coords", "pos", "positions") and "pos" not in slot:
                    slot["pos"] = v
                continue
            if enc_hint == "aimnet":
                if kl in ("aim", "atom_feats", "embeddings", "node_feats", "h"):
                    slot["aim"] = v
                elif kl in ("charges", "q", "partial_charges"):
                    slot["charges"] = v
                elif kl in ("local_dipole",):
                    slot["aimnet_local_dipole"] = v
                elif kl in ("dipole", "dip", "mu"):
                    slot["aimnet_dipole"] = v
                    slot["dipole"] = v
                elif kl in ("forces", "f"):
                    slot["aimnet_forces"] = v
                elif kl in ("energy", "e"):
                    slot["aimnet_energy"] = v
                elif kl in ("coords", "pos", "positions") and "pos" not in slot:
                    slot["pos"] = v
                continue
            # Generic / merged cache fallback: preserve key directly
            slot[k] = v

    @staticmethod
    def _extract_mol_mapping(blob: Any) -> Dict[str, Dict[str, Any]]:
        if not isinstance(blob, dict):
            return {}
        for wrapper_key in ("molecules", "features", "data", "embeddings", "records"):
            sub = blob.get(wrapper_key)
            if isinstance(sub, dict) and sub:
                first_val = next(iter(sub.values()))
                if isinstance(first_val, dict):
                    return sub
        # Direct {mol_id: {tensor_key: tensor}} dict
        out: Dict[str, Dict[str, Any]] = {}
        for k, v in blob.items():
            if isinstance(v, dict) and k not in ("meta", "metadata", "config", "stats", "schema"):
                out[str(k)] = v
        return out

    def load_cache_dir(
        self,
        cache_dir: Optional[Path],
        benchmarks: Sequence[str],
        arm: str = "quantum_vision",
    ) -> None:
        if cache_dir is None or arm == "smiles_only":
            return
        cache_dir = Path(cache_dir)
        if not cache_dir.exists():
            logger.warning("Cache directory %s does not exist; proceeding with base geometry only.", cache_dir)
            return

        bm_set = {b.strip().lower() for b in benchmarks} | {canonical_benchmark(b) for b in benchmarks}
        needed_hints: set[str]
        if arm == "unimol2":
            needed_hints = {"unimol", "generic"}
        elif arm in ("mace_l0", "mace_chiral"):
            needed_hints = {"mace", "generic"}
        elif arm == "electronic_only":
            needed_hints = {"pet_rho", "aimnet", "generic"}
        elif arm == "random_encoder":
            # Only need molecule sizes; load at most one cache or base molecules.jsonl
            needed_hints = {"generic"}
        else:
            needed_hints = {"unimol", "mace", "pet_rho", "aimnet", "generic"}

        pt_files = sorted(cache_dir.rglob("*.pt"))
        for pt_path in pt_files:
            rel_lower = str(pt_path.relative_to(cache_dir)).lower()
            enc_hint = self._classify_encoder_hint(pt_path)
            if enc_hint not in needed_hints:
                continue
            # Filter to active benchmarks if filename/parent encodes a specific benchmark
            mentions_any_bm = any(bm in rel_lower for bm in EXTENDED_BENCHMARKS)
            if mentions_any_bm and not any(bm in rel_lower for bm in bm_set):
                continue
            try:
                blob = torch.load(pt_path, map_location="cpu", weights_only=False)
            except TypeError:
                blob = torch.load(pt_path, map_location="cpu")
            except Exception as exc:
                logger.warning("Skipping unreadable cache %s (%s: %s)", pt_path, type(exc).__name__, exc)
                continue

            mol_map = self._extract_mol_mapping(blob)
            if not mol_map:
                continue
            for mid, raw in mol_map.items():
                slot = self._store.setdefault(str(mid), {"mol_id": str(mid)})
                self._merge_mol_entry(slot, raw, enc_hint)
            self.loaded_files.append(str(pt_path))
            logger.info("Loaded %d molecules from %s (hint=%s)", len(mol_map), pt_path.name, enc_hint)

    def infer_feature_dims(self, max_scan: Optional[int] = None) -> FeatureDims:
        """Scan loaded cache entries and return exact `FeatureDims` matching tensor shapes."""
        dims = FeatureDims()
        found = {
            "unimol_atom": False,
            "unimol_mol": False,
            "mace_l0": False,
            "mace_l1": False,
            "mace_l2": False,
            "mace_final": False,
            "rho_l0": False,
            "rho_l1": False,
            "rho_l2": False,
            "aimnet": False,
            "forces": False,
            "dipole": False,
        }

        def _shape(x: Any) -> Optional[Tuple[int, ...]]:
            if isinstance(x, torch.Tensor):
                return tuple(x.shape)
            if isinstance(x, np.ndarray):
                return tuple(x.shape)
            return None

        for idx, md in enumerate(self._store.values()):
            if max_scan is not None and idx >= max_scan:
                break
            if all(found.values()):
                break
            if not found["unimol_atom"]:
                for k in ("unimol_atom", "unimol2_atom", "unimol2", "unimol_atomic_reprs"):
                    s = _shape(md.get(k))
                    if s is not None and len(s) >= 2 and int(s[-1]) > 0:
                        dims.unimol_atom = int(s[-1])
                        found["unimol_atom"] = True
                        break
            if not found["unimol_mol"]:
                for k in ("unimol_mol", "unimol2_cls", "unimol_cls_repr"):
                    s = _shape(md.get(k))
                    if s is not None and len(s) >= 1 and int(s[-1]) > 0:
                        dims.unimol_mol = int(s[-1])
                        found["unimol_mol"] = True
                        break
            if not found["mace_l0"]:
                for k in ("mace_l0", "h_l0", "mace_h_l0", "mace_scalars"):
                    s = _shape(md.get(k))
                    if s is not None and len(s) >= 2 and int(s[-1]) > 0:
                        dims.mace_l0 = int(s[-1])
                        found["mace_l0"] = True
                        break
            if not found["mace_final"]:
                for k in ("mace_l0_final", "h_final_l0", "h_l0_final", "mace_h0_final", "h_l0_last", "mace_final"):
                    s = _shape(md.get(k))
                    if s is not None and len(s) >= 2 and int(s[-1]) > 0:
                        dims.mace_l0_final = int(s[-1])
                        found["mace_final"] = True
                        break
            if not found["mace_l1"]:
                for k in ("mace_l1", "h_l1", "mace_h_l1"):
                    s = _shape(md.get(k))
                    if s is not None:
                        c1 = int(s[1]) if len(s) == 3 else int(s[-1]) // 3
                        if c1 > 0:
                            dims.mace_l1 = c1
                            found["mace_l1"] = True
                            break
            if not found["mace_l2"]:
                for k in ("mace_l2", "h_l2", "mace_h_l2"):
                    s = _shape(md.get(k))
                    if s is not None:
                        c2 = int(s[1]) if len(s) == 3 else int(s[-1]) // 5
                        if c2 > 0:
                            dims.mace_l2 = c2
                            found["mace_l2"] = True
                            break
            if not found["rho_l0"]:
                for k in ("rho_l0", "pet_rho_l0", "density_l0"):
                    s = _shape(md.get(k))
                    if s is not None:
                        r0 = int(s[-1]) if len(s) >= 2 else 1
                        if r0 > 0:
                            dims.rho_l0 = r0
                            found["rho_l0"] = True
                            break
            if not found["rho_l1"]:
                for k in ("rho_l1", "pet_rho_l1", "density_l1"):
                    s = _shape(md.get(k))
                    if s is not None:
                        r1 = int(s[1]) if len(s) == 3 else int(s[-1]) // 3
                        if r1 > 0:
                            dims.rho_l1 = r1
                            found["rho_l1"] = True
                            break
            if not found["rho_l2"]:
                for k in ("rho_l2", "pet_rho_l2", "density_l2"):
                    s = _shape(md.get(k))
                    if s is not None:
                        r2 = int(s[1]) if len(s) == 3 else int(s[-1]) // 5
                        if r2 > 0:
                            dims.rho_l2 = r2
                            found["rho_l2"] = True
                            break
            if not found["aimnet"]:
                for k in ("aim", "aimnet_aim", "aimnet2_aim"):
                    s = _shape(md.get(k))
                    if s is not None and len(s) >= 2 and int(s[-1]) > 0:
                        dims.aimnet_aim = int(s[-1])
                        found["aimnet"] = True
                        break
            if not found["forces"]:
                for k in ("mace_forces_norm", "forces_norm", "mace_forces", "aimnet_forces", "forces"):
                    if md.get(k) is not None:
                        found["forces"] = True
                        break
            if not found["dipole"]:
                for k in ("dipole", "aimnet_dipole", "aimnet2_dipole"):
                    if md.get(k) is not None:
                        found["dipole"] = True
                        break

        if found["mace_l0"] and not found["mace_final"]:
            dims.mace_l0_final = dims.mace_l0
        if found["unimol_atom"] and not found["unimol_mol"]:
            dims.unimol_mol = dims.unimol_atom
        dims.has_unimol = found["unimol_atom"]
        dims.has_mace_l0 = found["mace_l0"]
        dims.has_mace_l1 = found["mace_l1"]
        dims.has_mace_l2 = found["mace_l2"]
        dims.has_mace_final = found["mace_final"] or found["mace_l0"]
        dims.has_rho_l0 = found["rho_l0"]
        dims.has_rho_l1 = found["rho_l1"]
        dims.has_rho_l2 = found["rho_l2"]
        dims.has_aimnet = found["aimnet"]
        dims.has_forces = found["forces"]
        dims.has_dipole = found["dipole"]
        return dims


# ---------------------------------------------------------------------------
# Dataset Loading, Standardization & Batch Collation
# ---------------------------------------------------------------------------

@dataclass
class QM9Stats:
    """Training-split-only standardization statistics for QM9 electronic properties."""

    means: Dict[str, float]
    stds: Dict[str, float]

    @classmethod
    def default(cls) -> "QM9Stats":
        return cls(
            means={p: 0.0 for p in QM9_PROPERTIES},
            stds={p: 1.0 for p in QM9_PROPERTIES},
        )

    def to_dict(self) -> Dict[str, Any]:
        return {"means": dict(self.means), "stds": dict(self.stds)}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "QM9Stats":
        return cls(
            means={k: float(v) for k, v in d.get("means", {}).items()},
            stds={k: max(float(v), 1e-6) for k, v in d.get("stds", {}).items()},
        )

    @classmethod
    def fit(cls, records: Sequence[Dict[str, Any]]) -> "QM9Stats":
        vals: Dict[str, List[float]] = {p: [] for p in QM9_PROPERTIES}
        for rec in records:
            if canonical_benchmark(rec.get("benchmark", "")) != "qm9_electronic":
                continue
            vec, mask = parse_qm9_targets(rec)
            for idx, prop in enumerate(QM9_PROPERTIES):
                if mask[idx] and math.isfinite(vec[idx]):
                    vals[prop].append(float(vec[idx]))
        means: Dict[str, float] = {}
        stds: Dict[str, float] = {}
        for prop in QM9_PROPERTIES:
            arr = vals[prop]
            if len(arr) >= 2:
                m = float(np.mean(arr))
                s = float(np.std(arr))
                means[prop] = m
                stds[prop] = s if s > 1e-6 else 1.0
            elif len(arr) == 1:
                means[prop] = float(arr[0])
                stds[prop] = 1.0
            else:
                means[prop] = 0.0
                stds[prop] = 1.0
        return cls(means=means, stds=stds)

    def normalize(self, vec: Sequence[float]) -> List[float]:
        return [
            (float(vec[i]) - self.means[p]) / max(self.stds[p], 1e-6)
            for i, p in enumerate(QM9_PROPERTIES)
        ]

    def denormalize_tensor(self, preds: torch.Tensor) -> torch.Tensor:
        means = torch.tensor(
            [self.means[p] for p in QM9_PROPERTIES], device=preds.device, dtype=preds.dtype
        )
        stds = torch.tensor(
            [self.stds[p] for p in QM9_PROPERTIES], device=preds.device, dtype=preds.dtype
        )
        return preds * stds + means


@dataclass
class MoleculeACEStats:
    """Per-target `(mean, std)` standardization fitted STRICTLY on MoleculeACE training records.

    Eliminates per-target pKi offset bias (`target_bias` stuck at 7.0) and normalizes MoleculeACE's
    loss variance to unit scale (`sigma = 1.0`, matching `QM9Stats` inside Kendall-Gal weighting).
    Defaults to identity (`mean=0, std=1`) for 100% backward compatibility with v2.0/v2.1 checkpoints.
    """

    means: Dict[str, float]
    stds: Dict[str, float]
    global_mean: float = 0.0
    global_std: float = 1.0
    active: bool = False

    @classmethod
    def identity(cls) -> "MoleculeACEStats":
        return cls(means={}, stds={}, global_mean=0.0, global_std=1.0, active=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "means": dict(self.means),
            "stds": dict(self.stds),
            "global_mean": float(self.global_mean),
            "global_std": float(self.global_std),
            "active": bool(self.active),
        }

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "MoleculeACEStats":
        if not d or not d.get("active", False):
            return cls.identity()
        return cls(
            means={str(k): float(v) for k, v in (d.get("means") or {}).items()},
            stds={str(k): max(float(v), 1e-6) for k, v in (d.get("stds") or {}).items()},
            global_mean=float(d.get("global_mean", 0.0)),
            global_std=max(float(d.get("global_std", 1.0)), 1e-6),
            active=True,
        )

    @classmethod
    def fit(cls, train_records: Sequence[Dict[str, Any]]) -> "MoleculeACEStats":
        by_t: Dict[str, List[float]] = defaultdict(list)
        all_vals: List[float] = []
        for rec in train_records:
            if canonical_benchmark(rec.get("benchmark", "")) != "moleculeace":
                continue
            meta = rec.get("metadata") or {}
            t_name = str(meta.get("target_name", ""))
            tv = rec.get("target_value")
            if tv is None:
                tv = meta.get("y")
            if tv is None:
                continue
            v = float(tv)
            if math.isfinite(v):
                by_t[t_name].append(v)
                all_vals.append(v)
        if not all_vals:
            return cls.identity()
        g_arr = np.asarray(all_vals, dtype=np.float64)
        g_mean = float(np.mean(g_arr))
        g_std = float(np.std(g_arr)) if len(g_arr) > 1 else 1.0
        g_std = g_std if g_std > 1e-6 else 1.0
        means: Dict[str, float] = {}
        stds: Dict[str, float] = {}
        for t_name, vals in by_t.items():
            arr = np.asarray(vals, dtype=np.float64)
            means[t_name] = float(np.mean(arr))
            s = float(np.std(arr)) if len(arr) > 1 else g_std
            stds[t_name] = s if s > 1e-6 else g_std
        return cls(means=means, stds=stds, global_mean=g_mean, global_std=g_std, active=True)

    def normalize(self, val: float, target_name: str) -> float:
        if not self.active or not math.isfinite(val):
            return float(val)
        m = self.means.get(target_name, self.global_mean)
        s = self.stds.get(target_name, self.global_std)
        return (float(val) - m) / max(s, 1e-6)

    def denormalize(self, val: float, target_name: str) -> float:
        if not self.active or not math.isfinite(val):
            return float(val)
        m = self.means.get(target_name, self.global_mean)
        s = self.stds.get(target_name, self.global_std)
        return float(val) * max(s, 1e-6) + m


def parse_qm9_targets(rec: Dict[str, Any]) -> Tuple[List[float], List[bool]]:
    """Extract ordered 5-vector `[mu, homo, lumo, gap, alpha]` and validity mask."""
    vec = [0.0] * len(QM9_PROPERTIES)
    mask = [False] * len(QM9_PROPERTIES)
    tv = rec.get("target_value")
    meta = rec.get("metadata") or {}

    if isinstance(tv, dict):
        for i, p in enumerate(QM9_PROPERTIES):
            if p in tv and tv[p] is not None:
                v = float(tv[p])
                if math.isfinite(v):
                    vec[i] = v
                    mask[i] = True
        return vec, mask

    if "target_vector" in meta and "target_names" in meta:
        names = [str(n).lower() for n in meta["target_names"]]
        tvec = meta["target_vector"]
        for name, val in zip(names, tvec):
            if name in QM9_PROPERTIES and val is not None:
                i = QM9_PROPERTIES.index(name)
                v = float(val)
                if math.isfinite(v):
                    vec[i] = v
                    mask[i] = True
        return vec, mask

    if isinstance(tv, (list, tuple)) and len(tv) == len(QM9_PROPERTIES):
        for i, val in enumerate(tv):
            if val is not None and math.isfinite(float(val)):
                vec[i] = float(val)
                mask[i] = True
        return vec, mask

    # Single-property row fallback
    prop_name = str(rec.get("property_name") or meta.get("property_name") or "").lower()
    if prop_name in QM9_PROPERTIES and tv is not None:
        i = QM9_PROPERTIES.index(prop_name)
        vec[i] = float(tv)
        mask[i] = True
    return vec, mask


def load_task_records(
    data_dir: Path,
    benchmarks: Sequence[str],
    split: str,
) -> List[Dict[str, Any]]:
    """Load task records for `split` (`train` | `val` | `test`) across selected benchmarks.

    Supports loading from raw directory names (e.g. `spice2_conformers`) before
    canonicalizing each record's `benchmark` field (e.g. to `conformer_delta_e`).
    """
    records: List[Dict[str, Any]] = []
    loaded_paths: set[Path] = set()
    loaded_any_subdir = False
    for raw_bm in benchmarks:
        dir_candidates = list(dict.fromkeys((raw_bm, canonical_benchmark(raw_bm))))
        for dir_name in dir_candidates:
            p = data_dir / dir_name / f"tasks_{split}.jsonl"
            if p.exists() and p not in loaded_paths:
                loaded_paths.add(p)
                loaded_any_subdir = True
                with open(p, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        rec = json.loads(line)
                        rec["benchmark"] = canonical_benchmark(rec.get("benchmark", raw_bm))
                        records.append(rec)
                break

    if not loaded_any_subdir:
        flat_path = data_dir / f"tasks_{split}.jsonl"
        if flat_path.exists():
            bm_set = {canonical_benchmark(b) for b in benchmarks}
            with open(flat_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    bm = canonical_benchmark(rec.get("benchmark", ""))
                    if bm in bm_set:
                        rec["benchmark"] = bm
                        records.append(rec)
    return records


def build_moleculeace_target_vocab(records: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    targets = sorted(
        {
            str((r.get("metadata") or {}).get("target_name", "unknown"))
            for r in records
            if canonical_benchmark(r.get("benchmark", "")) == "moleculeace"
        }
    )
    vocab = {"<unk>": 0}
    for t in targets:
        if t not in vocab:
            vocab[t] = len(vocab)
    return vocab


def extract_prompt_text(rec: Dict[str, Any], prompt_mode: str, rng: Optional[random.Random] = None) -> Tuple[str, str]:
    """Return `(prompt_text, resolved_prompt_mode)` for `with_smiles` | `blind` | `mixed`."""
    if prompt_mode == "mixed":
        r = rng.random() if rng is not None else random.random()
        resolved = "with_smiles" if r < 0.5 else "blind"
    else:
        resolved = prompt_mode

    if resolved == "blind":
        prompt = rec.get("prompt_blind") or rec.get("prompt") or ""
    else:
        prompt = rec.get("prompt_with_smiles") or rec.get("prompt") or ""
    if not prompt:
        bm = canonical_benchmark(rec.get("benchmark", ""))
        prompt = f"Predict the molecular property for benchmark {bm}."
    return str(prompt), resolved


def extract_smiles_for_record(
    rec: Dict[str, Any],
    cache: FeatureCacheStore,
    resolved_prompt_mode: str,
) -> str:
    """Return SMILES string (empty string in `blind` mode to enforce zero text leakage)."""
    if resolved_prompt_mode == "blind":
        return ""
    meta = rec.get("metadata") or {}
    bm = canonical_benchmark(rec.get("benchmark", ""))
    # For chiral benchmarks, NEVER expose isomeric SMILES (strictly non-isomeric 2D graph!)
    if bm in ("chiral_mirror", "chiral_axial", "seechem_3d"):
        smi = meta.get("non_isomeric_smiles") or rec.get("non_isomeric_smiles") or ""
        if smi:
            return str(smi)
    smi = meta.get("smiles") or rec.get("smiles") or ""
    if smi:
        return str(smi)
    mol_ids = rec.get("mol_ids") or []
    if mol_ids:
        entry = cache.get(str(mol_ids[0]))
        return str(entry.get("canonical_smiles") or entry.get("smiles") or "")
    return ""


class QuantumMolDataset(Dataset):
    """Dataset yielding parsed task records + cached molecular feature dicts."""

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        cache: FeatureCacheStore,
        prompt_mode: str = "mixed",
        qm9_stats: Optional[QM9Stats] = None,
        target_vocab: Optional[Dict[str, int]] = None,
        mol_id_override: Optional[Sequence[List[str]]] = None,
        seed: int = 42,
        moleculeace_stats: Optional[MoleculeACEStats] = None,
    ) -> None:
        self.records = list(records)
        self.cache = cache
        self.prompt_mode = prompt_mode
        self.qm9_stats = qm9_stats or QM9Stats.default()
        self.target_vocab = target_vocab or {"<unk>": 0}
        self.mol_id_override = list(mol_id_override) if mol_id_override is not None else None
        self.seed = int(seed)
        self.moleculeace_stats = moleculeace_stats or MoleculeACEStats.identity()

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        bm = canonical_benchmark(rec.get("benchmark", ""))
        meta = rec.get("metadata") or {}
        orig_mol_ids = list(rec.get("mol_ids") or [])
        if not orig_mol_ids and "mol_id" in rec:
            orig_mol_ids = [str(rec["mol_id"])]
        mol_ids = (
            self.mol_id_override[idx]
            if self.mol_id_override is not None
            else orig_mol_ids
        )

        mol_a = self.cache.get(str(mol_ids[0])) if len(mol_ids) >= 1 else self.cache.get("missing")
        mol_b = self.cache.get(str(mol_ids[1])) if len(mol_ids) >= 2 else None

        # Deterministic per-item RNG for reproducible mixed prompt sampling when eval or non-shuffled
        rng = random.Random(self.seed + idx) if self.prompt_mode != "mixed" else None
        prompt_text, resolved_pm = extract_prompt_text(rec, self.prompt_mode, rng=rng)
        target_text = str(rec.get("target_text", ""))
        smiles = extract_smiles_for_record(rec, self.cache, resolved_pm)

        # Parse benchmark-specific structured numeric labels
        y_cls = float("nan")
        y_reg = float("nan")
        y_reg_raw = float("nan")
        y_qm9 = [0.0] * len(QM9_PROPERTIES)
        y_qm9_raw = [0.0] * len(QM9_PROPERTIES)
        y_qm9_mask = [False] * len(QM9_PROPERTIES)
        reactive_sites: List[int] = []
        candidate_sites: Optional[List[int]] = None
        target_id = 0
        target_name = str(meta.get("target_name", ""))
        cliff_mol = int(meta.get("cliff_mol", 0))

        tv = rec.get("target_value")
        if bm == "conformer_delta_e":
            if tv is not None:
                y_cls = float(int(tv))
            de = meta.get("pair_delta_e_kcal")
            if de is None and meta.get("energy_a_kcal") is not None and meta.get("energy_b_kcal") is not None:
                de = float(meta["energy_a_kcal"]) - float(meta["energy_b_kcal"])
            if de is not None:
                y_reg = float(de)
                y_reg_raw = float(de)
        elif bm in ("chiral_mirror", "chiral_axial", "seechem_3d"):
            if tv is not None:
                y_cls = float(int(tv))
        elif bm == "chem_instruct":
            pass
        elif bm == "qm9_electronic":
            raw_vec, raw_mask = parse_qm9_targets(rec)
            y_qm9_raw = raw_vec
            y_qm9 = self.qm9_stats.normalize(raw_vec)
            y_qm9_mask = raw_mask
        elif bm == "regiosqm":
            sites_raw = meta.get("reactive_atom_indices")
            if sites_raw is None:
                sites_raw = tv if isinstance(tv, list) else ([int(tv)] if tv is not None else [])
            reactive_sites = [int(i) for i in sites_raw]
            cand_raw = meta.get("candidate_atom_indices")
            if cand_raw is not None:
                candidate_sites = [int(i) for i in cand_raw]
        elif bm == "moleculeace":
            if tv is not None:
                y_reg_raw = float(tv)
            elif meta.get("y") is not None:
                y_reg_raw = float(meta["y"])
            y_reg = self.moleculeace_stats.normalize(y_reg_raw, target_name)
            target_id = int(self.target_vocab.get(target_name, 0))

        # Mirror pair grouping identifier for chiral Mirror Consistency Rate
        task_id = str(rec.get("task_id") or rec.get("id") or f"{bm}_{idx}")
        partner_tid = meta.get("mirror_partner_task_id")
        if partner_tid:
            pair_id = "|".join(sorted([task_id, str(partner_tid)]))
        elif meta.get("mirror_partner_id") and orig_mol_ids:
            pair_id = "|".join(sorted([str(orig_mol_ids[0]), str(meta["mirror_partner_id"])]))
        else:
            pair_id = str(rec.get("group_id") or task_id)

        return {
            "task_id": task_id,
            "benchmark": bm,
            "mol_ids": [str(m) for m in mol_ids],
            "mol_a": mol_a,
            "mol_b": mol_b,
            "prompt_text": prompt_text,
            "target_text": target_text,
            "resolved_prompt_mode": resolved_pm,
            "smiles": smiles,
            "y_cls": y_cls,
            "y_reg": y_reg,
            "y_reg_raw": y_reg_raw,
            "y_qm9": y_qm9,
            "y_qm9_raw": y_qm9_raw,
            "y_qm9_mask": y_qm9_mask,
            "reactive_sites": reactive_sites,
            "candidate_sites": candidate_sites,
            "target_id": target_id,
            "target_name": target_name,
            "cliff_mol": cliff_mol,
            "pair_id": pair_id,
            "subset": str(meta.get("subset", "")),
        }


class QuantumBatchCollator:
    """Collates variable-size molecules, structured targets, and optional LLM token sequences."""

    def __init__(
        self,
        mode: str = "fast_probe",
        tokenizer: Optional[Any] = None,
        max_seq_len: int = 384,
        include_targets_in_lm: bool = True,
    ) -> None:
        self.mode = mode
        self.tokenizer = tokenizer
        self.max_seq_len = int(max_seq_len)
        self.include_targets_in_lm = bool(include_targets_in_lm)

    def _format_prompt(self, prompt_text: str) -> str:
        return (
            "<|im_start|>system\n"
            "You are a quantum chemistry assistant analyzing 3D molecular representations."
            "<|im_end|>\n"
            f"<|im_start|>user\n{prompt_text}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

    def __call__(self, items: List[Dict[str, Any]]) -> Dict[str, Any]:
        B = len(items)
        benchmarks = [it["benchmark"] for it in items]
        mol_a = [it["mol_a"] for it in items]
        mol_b = [it["mol_b"] for it in items]

        # Build structured target tensors
        y_cls = torch.tensor([it["y_cls"] for it in items], dtype=torch.float32)
        y_reg = torch.tensor([it["y_reg"] for it in items], dtype=torch.float32)
        y_reg_raw = torch.tensor([it.get("y_reg_raw", it["y_reg"]) for it in items], dtype=torch.float32)
        y_qm9 = torch.tensor([it["y_qm9"] for it in items], dtype=torch.float32)
        y_qm9_raw = torch.tensor([it["y_qm9_raw"] for it in items], dtype=torch.float32)
        y_qm9_mask = torch.tensor([it["y_qm9_mask"] for it in items], dtype=torch.bool)
        target_ids = torch.tensor([it["target_id"] for it in items], dtype=torch.long)
        cliff_mols_t = torch.tensor([it["cliff_mol"] for it in items], dtype=torch.long)

        # Build atom-level site masks for regiosqm (padded to max atoms in mol_a)
        n_a_list: List[int] = []
        for ma in mol_a:
            z = ma.get("z")
            if z is not None:
                n_a_list.append(int(len(z)))
            elif ma.get("pos") is not None:
                n_a_list.append(int(len(ma["pos"])))
            else:
                n_a_list.append(1)
        n_a_max = max(max(n_a_list), 1)

        site_mask = torch.zeros((B, n_a_max), dtype=torch.bool)
        candidate_mask = torch.zeros((B, n_a_max), dtype=torch.bool)
        for b, it in enumerate(items):
            n_cur = n_a_list[b]
            for s_idx in it["reactive_sites"]:
                if 0 <= s_idx < n_a_max:
                    site_mask[b, s_idx] = True
            cands = it["candidate_sites"]
            if cands is not None and len(cands) > 0:
                for c_idx in cands:
                    if 0 <= c_idx < n_a_max:
                        candidate_mask[b, c_idx] = True
            else:
                # Default to all heavy atoms (Z > 1) if candidate indices not specified
                z_arr = mol_a[b].get("z")
                if z_arr is not None:
                    z_t = torch.as_tensor(z_arr)
                    for a_idx in range(min(len(z_t), n_a_max)):
                        if int(z_t[a_idx]) > 1:
                            candidate_mask[b, a_idx] = True
                if not candidate_mask[b].any():
                    candidate_mask[b, :n_cur] = True

        batch: Dict[str, Any] = {
            "task_ids": [it["task_id"] for it in items],
            "benchmarks": benchmarks,
            "mol_ids": [it["mol_ids"] for it in items],
            "mol_a": mol_a,
            "mol_b": mol_b,
            "smiles": [it["smiles"] for it in items],
            "prompt_texts": [it["prompt_text"] for it in items],
            "target_texts": [it["target_text"] for it in items],
            "resolved_prompt_modes": [it["resolved_prompt_mode"] for it in items],
            "pair_ids": [it["pair_id"] for it in items],
            "target_names": [it["target_name"] for it in items],
            "cliff_mols": [it["cliff_mol"] for it in items],
            "reactive_sites": [it["reactive_sites"] for it in items],
            "candidate_sites": [it["candidate_sites"] for it in items],
            "subsets": [it["subset"] for it in items],
            "targets": {
                "y_cls": y_cls,
                "y_cls_mask": torch.isfinite(y_cls),
                "y_reg": y_reg,
                "y_reg_raw": y_reg_raw,
                "y_reg_mask": torch.isfinite(y_reg),
                "y_qm9": y_qm9,
                "y_qm9_raw": y_qm9_raw,
                "y_qm9_mask": y_qm9_mask,
                "site_mask": site_mask,
                "candidate_mask": candidate_mask,
                "target_ids": target_ids,
                "cliff_mols": cliff_mols_t,
            },
        }

        if self.mode == "llm_full" and self.tokenizer is not None:
            eos_id = self.tokenizer.eos_token_id
            pad_id = (
                self.tokenizer.pad_token_id
                if self.tokenizer.pad_token_id is not None
                else (eos_id if eos_id is not None else 0)
            )
            full_ids_list: List[List[int]] = []
            labels_list: List[List[int]] = []
            prompt_last_idx: List[int] = []
            prompt_only_ids_list: List[List[int]] = []

            for it in items:
                p_str = self._format_prompt(it["prompt_text"])
                p_ids = self.tokenizer.encode(p_str, add_special_tokens=False)
                # Mask noisy 3-decimal ChEMBL assay digits on moleculeace (never evaluated via text gen!)
                use_lm_tgt = self.include_targets_in_lm and bool(it["target_text"]) and (it["benchmark"] != "moleculeace")
                if use_lm_tgt:
                    t_str = f"{it['target_text']}<|im_end|>"
                    t_ids = self.tokenizer.encode(t_str, add_special_tokens=False)
                    if eos_id is not None and (not t_ids or t_ids[-1] != eos_id):
                        t_ids = t_ids + [eos_id]
                else:
                    t_ids = []

                max_p = max(self.max_seq_len - len(t_ids), 16)
                if len(p_ids) > max_p:
                    # Keep tail of prompt so question & assistant tag stay intact
                    p_ids = p_ids[-max_p:]
                if not p_ids:
                    p_ids = [pad_id]

                seq_ids = (p_ids + t_ids)[: self.max_seq_len]
                p_len = min(len(p_ids), len(seq_ids))
                lbl = [-100] * p_len + seq_ids[p_len:]
                full_ids_list.append(seq_ids)
                labels_list.append(lbl)
                prompt_last_idx.append(max(p_len - 1, 0))
                prompt_only_ids_list.append(p_ids[: self.max_seq_len])

            max_len = max(len(x) for x in full_ids_list)
            input_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
            attention_mask = torch.zeros((B, max_len), dtype=torch.long)
            labels = torch.full((B, max_len), -100, dtype=torch.long)
            for b, (s_ids, lbl) in enumerate(zip(full_ids_list, labels_list)):
                L = len(s_ids)
                input_ids[b, :L] = torch.tensor(s_ids, dtype=torch.long)
                attention_mask[b, :L] = 1
                labels[b, :L] = torch.tensor(lbl, dtype=torch.long)

            max_p_len = max(len(x) for x in prompt_only_ids_list)
            p_input_ids = torch.full((B, max_p_len), pad_id, dtype=torch.long)
            p_attention_mask = torch.zeros((B, max_p_len), dtype=torch.long)
            for b, p_ids in enumerate(prompt_only_ids_list):
                L = len(p_ids)
                p_input_ids[b, :L] = torch.tensor(p_ids, dtype=torch.long)
                p_attention_mask[b, :L] = 1

            batch["input_ids"] = input_ids
            batch["attention_mask"] = attention_mask
            batch["labels"] = labels if self.include_targets_in_lm else None
            batch["prompt_last_idx"] = torch.tensor(prompt_last_idx, dtype=torch.long)
            batch["prompt_input_ids"] = p_input_ids
            batch["prompt_attention_mask"] = p_attention_mask

        return batch


class BalancedBenchmarkBatchSampler(Sampler[List[int]]):
    """Yields temperature-balanced homogeneous-or-mixed batches across multiple benchmarks
    so small benchmarks (e.g. RegioSQM20 / ChiDeK) are never drowned out by large ones (QM9).
    """

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        batch_size: int,
        seed: int = 42,
        temperature: float = 0.5,
        homogeneous_batches: bool = True,
    ) -> None:
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.temperature = float(temperature)
        self.homogeneous_batches = bool(homogeneous_batches)
        self.epoch = 0

        by_bm: Dict[str, List[int]] = defaultdict(list)
        for idx, rec in enumerate(records):
            by_bm[canonical_benchmark(rec.get("benchmark", ""))].append(idx)
        self.bm_names = sorted(by_bm.keys())
        self.by_bm = {k: by_bm[k] for k in self.bm_names}
        self.total_samples = len(records)

        # Temperature-smoothed benchmark sampling probabilities: p_b proportional to N_b^T
        weights = np.array([len(self.by_bm[b]) ** self.temperature for b in self.bm_names], dtype=np.float64)
        self.probs = weights / weights.sum()
        self.num_batches = max(self.total_samples // max(self.batch_size, 1), len(self.bm_names))

        # Precompute intra-target matched cliff/analog partners for MoleculeACE pairwise cliff loss!
        self._ace_by_target: Dict[str, List[int]] = defaultdict(list)
        self._ace_idx_to_target: Dict[int, str] = {}
        self._ace_partners: Dict[int, List[int]] = {}
        if "moleculeace" in self.by_bm and len(self.by_bm["moleculeace"]) >= 2:
            for g_idx in self.by_bm["moleculeace"]:
                meta = records[g_idx].get("metadata") or {}
                t_name = str(meta.get("target_name", ""))
                self._ace_by_target[t_name].append(g_idx)
                self._ace_idx_to_target[g_idx] = t_name
            self._build_moleculeace_cliff_partners(records)

    def _build_moleculeace_cliff_partners(self, records: Sequence[Dict[str, Any]]) -> None:
        """Build fast within-target structural neighbor / activity-cliff partner lookup via Morgan Tanimoto."""
        try:
            from rdkit import Chem, DataStructs, RDLogger  # type: ignore
            from rdkit.Chem import AllChem  # type: ignore

            RDLogger.DisableLog("rdApp.*")
        except Exception:
            return

        for t_name, idxs in self._ace_by_target.items():
            if len(idxs) < 2:
                continue
            fps = []
            ys = []
            valid_idxs = []
            for g_idx in idxs:
                meta = records[g_idx].get("metadata") or {}
                smi = str(meta.get("smiles") or records[g_idx].get("smiles") or "")
                mol = Chem.MolFromSmiles(smi) if smi else None
                if mol is None:
                    continue
                fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024))
                tv = records[g_idx].get("target_value")
                ys.append(float(tv) if tv is not None else float(meta.get("y", 7.0)))
                valid_idxs.append(g_idx)
            n_t = len(valid_idxs)
            if n_t < 2:
                continue
            ys_arr = np.asarray(ys, dtype=np.float64)
            for loc_i in range(n_t):
                sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fps[loc_i], fps), dtype=np.float64)
                sims[loc_i] = -1.0
                dy = np.abs(ys_arr - ys_arr[loc_i])
                cliff_score = np.where(sims >= 0.40, sims * (1.0 + 0.8 * np.minimum(dy, 3.0)), sims * 0.5)
                top_k = min(8, n_t - 1)
                top_loc = np.argpartition(-cliff_score, top_k - 1)[:top_k]
                top_loc = top_loc[np.argsort(-cliff_score[top_loc])]
                self._ace_partners[valid_idxs[loc_i]] = [valid_idxs[int(j)] for j in top_loc]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self):
        rng = np.random.default_rng(self.seed + 10007 * self.epoch)
        cursors = {b: 0 for b in self.bm_names}
        orders = {b: rng.permutation(self.by_bm[b]).tolist() for b in self.bm_names}

        def _draw(bm: str, k: int) -> List[int]:
            if bm == "moleculeace" and k >= 2 and self._ace_by_target:
                out_pairs: List[int] = []
                n_pairs = k // 2
                pool = self.by_bm[bm]
                for _ in range(n_pairs):
                    if cursors[bm] >= len(orders[bm]):
                        orders[bm] = rng.permutation(pool).tolist()
                        cursors[bm] = 0
                    anchor = orders[bm][cursors[bm]]
                    cursors[bm] += 1
                    partners = self._ace_partners.get(anchor)
                    partner: Optional[int] = None
                    if partners and rng.random() < 0.65:
                        partner = int(partners[int(rng.integers(0, len(partners)))])
                    else:
                        t_pool = self._ace_by_target.get(self._ace_idx_to_target.get(anchor, ""), [])
                        if len(t_pool) >= 2:
                            cand = int(t_pool[int(rng.integers(0, len(t_pool)))])
                            if cand == anchor:
                                cand = int(t_pool[(t_pool.index(anchor) + 1) % len(t_pool)])
                            partner = cand
                    out_pairs.append(anchor)
                    if partner is not None:
                        out_pairs.append(partner)
                while len(out_pairs) < k:
                    if cursors[bm] >= len(orders[bm]):
                        orders[bm] = rng.permutation(pool).tolist()
                        cursors[bm] = 0
                    out_pairs.append(orders[bm][cursors[bm]])
                    cursors[bm] += 1
                return out_pairs[:k]

            out: List[int] = []
            pool = self.by_bm[bm]
            while len(out) < k:
                rem = len(orders[bm]) - cursors[bm]
                if rem <= 0:
                    orders[bm] = rng.permutation(pool).tolist()
                    cursors[bm] = 0
                    rem = len(orders[bm])
                take = min(k - len(out), rem)
                out.extend(orders[bm][cursors[bm] : cursors[bm] + take])
                cursors[bm] += take
            return out

        for _ in range(self.num_batches):
            if self.homogeneous_batches or len(self.bm_names) == 1:
                bm = self.bm_names[int(rng.choice(len(self.bm_names), p=self.probs))]
                yield _draw(bm, self.batch_size)
            else:
                chosen = rng.choice(len(self.bm_names), size=self.batch_size, p=self.probs)
                batch = [_draw(self.bm_names[int(c)], 1)[0] for c in chosen]
                yield batch


# ---------------------------------------------------------------------------
# Fast Pure-NumPy Validation Metrics (Also Shared with `eval_suite.py`)
# ---------------------------------------------------------------------------

def safe_auroc(y_true: Sequence[float], y_score: Sequence[float]) -> float:
    """Exact rank-based Mann-Whitney U ROC-AUC with tie averaging (zero sklearn dependency)."""
    yt = np.asarray(y_true, dtype=np.float64)
    ys = np.asarray(y_score, dtype=np.float64)
    valid = np.isfinite(yt) & np.isfinite(ys)
    yt, ys = yt[valid], ys[valid]
    pos = yt >= 0.5
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(ys, kind="mergesort")
    sorted_s = ys[order]
    ranks = np.empty(len(ys), dtype=np.float64)
    i = 0
    n = len(ys)
    while i < n:
        j = i
        while j + 1 < n and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0  # 1-indexed average rank
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos_ranks = ranks[pos].sum()
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(np.clip(auc, 0.0, 1.0))


def safe_spearman(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Exact tie-averaged Spearman rank correlation coefficient."""
    a = np.asarray(y_true, dtype=np.float64)
    b = np.asarray(y_pred, dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    a, b = a[valid], b[valid]
    if len(a) < 2:
        return 0.0

    def _rank(x: np.ndarray) -> np.ndarray:
        order = np.argsort(x, kind="mergesort")
        sx = x[order]
        r = np.empty(len(x), dtype=np.float64)
        i, n = 0, len(x)
        while i < n:
            j = i
            while j + 1 < n and sx[j + 1] == sx[i]:
                j += 1
            r[order[i : j + 1]] = 0.5 * (i + j) + 1.0
            i = j + 1
        return r

    ra, rb = _rank(a), _rank(b)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.sqrt((ra * ra).sum() * (rb * rb).sum()))
    if denom < 1e-12:
        return 0.0
    return float(np.clip((ra * rb).sum() / denom, -1.0, 1.0))


@torch.no_grad()
def evaluate_validation(
    model: QuantumVisionLLM,
    val_loader: DataLoader,
    qm9_stats: QM9Stats,
    dtype_amp: torch.dtype,
    use_amp: bool,
    moleculeace_stats: Optional[MoleculeACEStats] = None,
) -> Dict[str, Any]:
    """Run fast validation pass and compute per-benchmark metrics + composite `val_score`."""
    was_training = model.training
    model.eval()
    device = next(model.heads.parameters()).device
    amp_device = "cuda" if device.type == "cuda" else "cpu"

    buckets: Dict[str, Dict[str, List[Any]]] = defaultdict(lambda: defaultdict(list))
    total_loss = 0.0
    n_batches = 0

    try:
        for batch in val_loader:
            with torch.amp.autocast(device_type=amp_device, dtype=dtype_amp, enabled=use_amp):
                out = model(batch, perturb_mode="none")
            model.clear_bridge_context()
            if out["loss"] is not None:
                total_loss += float(out["loss"].detach().float().item())
                n_batches += 1

            targets = batch["targets"]
            for bm, bpred in out["preds_by_benchmark"].items():
                idxs = bpred["indices"]
                if bm == "conformer_delta_e":
                    probs = torch.sigmoid(bpred["logits"]).cpu().numpy()
                    de_pred = bpred["delta_e"].cpu().numpy()
                    y_c = targets["y_cls"][idxs].numpy()
                    y_r = targets["y_reg"][idxs].numpy()
                    buckets[bm]["y_cls"].extend(y_c.tolist())
                    buckets[bm]["prob"].extend(probs.tolist())
                    buckets[bm]["y_reg"].extend(y_r.tolist())
                    buckets[bm]["de_pred"].extend(de_pred.tolist())
                elif bm in ("chiral_mirror", "chiral_axial", "seechem_3d"):
                    probs = torch.sigmoid(bpred["logits"]).cpu().numpy()
                    y_c = targets["y_cls"][idxs].numpy()
                    buckets[bm]["y_cls"].extend(y_c.tolist())
                    buckets[bm]["prob"].extend(probs.tolist())
                    buckets[bm]["pair_id"].extend([batch["pair_ids"][i] for i in idxs])
                elif bm == "chem_instruct":
                    if out.get("lm_loss_per_sample") is not None:
                        lm_sub = out["lm_loss_per_sample"][idxs].detach().cpu().numpy()
                        buckets[bm]["lm_nll"].extend(lm_sub.tolist())
                elif bm == "qm9_electronic":
                    pred_raw = qm9_stats.denormalize_tensor(bpred["preds"]).cpu().numpy()
                    true_raw = targets["y_qm9_raw"][idxs].numpy()
                    mask = targets["y_qm9_mask"][idxs].numpy()
                    buckets[bm]["pred"].append(pred_raw)
                    buckets[bm]["true"].append(true_raw)
                    buckets[bm]["mask"].append(mask)
                elif bm == "regiosqm":
                    logits = bpred["atom_logits"].cpu()
                    cand_m = targets["candidate_mask"][idxs]
                    n_a = logits.shape[1]
                    if cand_m.shape[1] > n_a:
                        cand_m = cand_m[:, :n_a]
                    elif cand_m.shape[1] < n_a:
                        cand_m = torch.cat(
                            [cand_m, torch.zeros((cand_m.shape[0], n_a - cand_m.shape[1]), dtype=torch.bool)],
                            dim=1,
                        )
                    for row_i, orig_i in enumerate(idxs):
                        sites = set(batch["reactive_sites"][orig_i])
                        if not sites:
                            continue
                        row_logits = logits[row_i]
                        row_cand = cand_m[row_i]
                        if row_cand.any():
                            row_logits = row_logits.masked_fill(~row_cand, -1e9)
                        k_top = min(2, row_logits.shape[0])
                        top_idx = torch.topk(row_logits, k=k_top).indices.tolist()
                        buckets[bm]["top1"].append(1.0 if top_idx[0] in sites else 0.0)
                        buckets[bm]["top2"].append(1.0 if any(t in sites for t in top_idx) else 0.0)
                elif bm == "moleculeace":
                    pred = bpred["pred"].cpu().numpy()
                    y_raw_t = targets.get("y_reg_raw", targets["y_reg"])[idxs].numpy()
                    cliffs = [batch["cliff_mols"][i] for i in idxs]
                    tnames = [batch["target_names"][i] for i in idxs]
                    mstats = moleculeace_stats or MoleculeACEStats.identity()
                    denorm_preds = [mstats.denormalize(float(p), tn) for p, tn in zip(pred.tolist(), tnames)]
                    buckets[bm]["pred"].extend(denorm_preds)
                    buckets[bm]["true"].extend(y_raw_t.tolist())
                    buckets[bm]["cliff"].extend(cliffs)
    finally:
        model.clear_bridge_context()
        if was_training:
            model.train()

    per_bm: Dict[str, Dict[str, float]] = {}
    score_terms: List[float] = []

    for bm, data in buckets.items():
        if bm == "conformer_delta_e":
            yt = np.asarray(data["y_cls"], dtype=np.float64)
            pr = np.asarray(data["prob"], dtype=np.float64)
            acc = float(((pr >= 0.5) == (yt >= 0.5)).mean()) if len(yt) else 0.5
            auc = safe_auroc(yt, pr)
            yr = np.asarray(data["y_reg"], dtype=np.float64)
            dp = np.asarray(data["de_pred"], dtype=np.float64)
            valid = np.isfinite(yr) & np.isfinite(dp)
            mae = float(np.abs(yr[valid] - dp[valid]).mean()) if valid.any() else 0.0
            per_bm[bm] = {"acc": acc, "auroc": auc, "delta_e_mae": mae}
            score_terms.append(0.5 * (acc + auc) - 0.1 * mae)
        elif bm in ("chiral_mirror", "chiral_axial", "seechem_3d"):
            yt = np.asarray(data["y_cls"], dtype=np.float64)
            pr = np.asarray(data["prob"], dtype=np.float64)
            acc = float(((pr >= 0.5) == (yt >= 0.5)).mean()) if len(yt) else 0.5
            auc = safe_auroc(yt, pr)
            per_bm[bm] = {"acc": acc, "auroc": auc}
            score_terms.append(0.5 * (acc + auc))
        elif bm == "chem_instruct":
            nlls = [float(x) for x in data.get("lm_nll", []) if math.isfinite(float(x))]
            mean_nll = float(np.mean(nlls)) if nlls else 0.0
            ppl = float(math.exp(min(mean_nll, 20.0)))
            per_bm[bm] = {"lm_nll": mean_nll, "perplexity": ppl}
            score_terms.append(-mean_nll)
        elif bm == "qm9_electronic":
            pred_all = np.concatenate(data["pred"], axis=0)
            true_all = np.concatenate(data["true"], axis=0)
            mask_all = np.concatenate(data["mask"], axis=0)
            std_maes = []
            bm_out: Dict[str, float] = {}
            for p_idx, prop in enumerate(QM9_PROPERTIES):
                m = mask_all[:, p_idx]
                if m.any():
                    mae_p = float(np.abs(pred_all[m, p_idx] - true_all[m, p_idx]).mean())
                    bm_out[f"mae_{prop}"] = mae_p
                    std_maes.append(mae_p / max(qm9_stats.stds[prop], 1e-6))
            std_mean = float(np.mean(std_maes)) if std_maes else 1.0
            bm_out["std_mean_mae"] = std_mean
            per_bm[bm] = bm_out
            score_terms.append(-std_mean)
        elif bm == "regiosqm":
            t1 = float(np.mean(data["top1"])) if data["top1"] else 0.0
            t2 = float(np.mean(data["top2"])) if data["top2"] else 0.0
            per_bm[bm] = {"top1_acc": t1, "top2_acc": t2}
            score_terms.append(t1)
        elif bm == "moleculeace":
            pred_a = np.asarray(data["pred"], dtype=np.float64)
            true_a = np.asarray(data["true"], dtype=np.float64)
            cliff_a = np.asarray(data["cliff"], dtype=np.int64)
            rmse_all = float(np.sqrt(np.mean((pred_a - true_a) ** 2))) if len(pred_a) else 1.0
            cm = cliff_a == 1
            rmse_cliff = float(np.sqrt(np.mean((pred_a[cm] - true_a[cm]) ** 2))) if cm.any() else rmse_all
            per_bm[bm] = {"rmse_overall": rmse_all, "rmse_cliff": rmse_cliff}
            score_terms.append(-rmse_cliff)

    val_score = float(np.mean(score_terms)) if score_terms else -total_loss / max(n_batches, 1)
    return {
        "val_loss": total_loss / max(n_batches, 1),
        "val_score": val_score,
        "per_benchmark": per_bm,
    }


# ---------------------------------------------------------------------------
# Counterfactual Step Selection & Optimizer Builder
# ---------------------------------------------------------------------------

def _choose_counterfactual_kwargs(
    batch: Dict[str, Any], cf_mode: str
) -> Dict[str, Any]:
    """Select sharp counterfactual perturbation keeping text prompt 100% identical.

    Physics guard: E/Z alkenes (`subset == "alkene_ez"`) are achiral diastereomers whose
    E/Z label is invariant under mirror reflection, so NEVER apply `mirror_flip=True` to them!
    """
    bms = set(batch["benchmarks"])
    has_pairs = any(m is not None for m in (batch.get("mol_b") or []))
    has_alkene_ez = ("seechem_3d" in bms) and ("alkene_ez" in (batch.get("subsets") or []))
    if cf_mode == "shuffle":
        return {"perturb_mode": "shuffle", "mirror_flip": False, "swap_pairs": False}
    if cf_mode == "mirror_or_swap":
        if has_pairs:
            return {"perturb_mode": "none", "mirror_flip": False, "swap_pairs": True}
        if bms <= {"chiral_mirror", "chiral_axial", "seechem_3d"} and not has_alkene_ez:
            return {"perturb_mode": "none", "mirror_flip": True, "swap_pairs": False}
        return {"perturb_mode": "shuffle", "mirror_flip": False, "swap_pairs": False}
    # Default "auto": swap conformers on pairs, mirror-flip on chiral tasks (excluding alkene_ez), shuffle otherwise
    if bms == {"conformer_delta_e"} and has_pairs:
        return {"perturb_mode": "none", "mirror_flip": False, "swap_pairs": True}
    if bms <= {"chiral_mirror", "chiral_axial", "seechem_3d"} and not has_alkene_ez:
        return {"perturb_mode": "none", "mirror_flip": True, "swap_pairs": False}
    return {"perturb_mode": "shuffle", "mirror_flip": False, "swap_pairs": has_pairs}


# ---------------------------------------------------------------------------
# Stage 3: Physics-Verified GRPO / RLVR (Group Relative Policy Optimization)
# ---------------------------------------------------------------------------

_ANSWER_TAG_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
_AXIAL_COMBINED_RE = re.compile(
    r"(?P<pos>\b(?:plus|positive|dextro|p)\b|(?<![A-Za-z0-9])\+(?![A-Za-z0-9]))"
    r"|(?P<neg>\b(?:minus|negative|levo|m)\b|(?<![A-Za-z0-9])-(?![A-Za-z0-9]))",
    re.IGNORECASE,
)


def parse_generated_answer(text: str, benchmark: str) -> Tuple[Optional[str], bool]:
    """Parse canonical answer token from generated text and report whether `<answer>...</answer>` was used."""
    bm = canonical_benchmark(benchmark)
    tag_matches = list(_ANSWER_TAG_RE.finditer(text or ""))
    has_tag = len(tag_matches) > 0
    raw = (tag_matches[-1].group(1) if has_tag else (text or "")).strip()
    cleaned = re.sub(r"'s\b", "", raw, flags=re.IGNORECASE)
    low = cleaned.lower()

    if bm == "conformer_delta_e":
        if low == "0":
            return "A", has_tag
        if low == "1":
            return "B", has_tag
        conf_matches = list(re.finditer(r"\bconformer\s*([ab])\b", cleaned, flags=re.IGNORECASE))
        if conf_matches:
            return conf_matches[-1].group(1).upper(), has_tag
        # Case-sensitive standalone uppercase A/B fallback so lowercase English "a" NEVER false-matches!
        ab_matches = list(re.finditer(r"(?<![A-Za-z])([AB])(?![A-Za-z])", cleaned))
        if ab_matches:
            return ab_matches[-1].group(1), has_tag
        return None, has_tag

    if bm in ("chiral_mirror", "seechem_3d"):
        pro_matches = list(re.finditer(r"\b(pro-r|pro-s)\b", cleaned, flags=re.IGNORECASE))
        if pro_matches:
            tok = pro_matches[-1].group(1).lower()
            return ("pro-R" if tok == "pro-r" else "pro-S"), has_tag
        upper_matches = list(re.finditer(r"(?<!['\w])([RSEZ])(?!\w)", cleaned))
        if upper_matches:
            return upper_matches[-1].group(1), has_tag
        ci_matches = list(re.finditer(r"(?<!['\w])\b([rsez])\b", cleaned, flags=re.IGNORECASE))
        if ci_matches:
            return ci_matches[-1].group(1).upper(), has_tag
        return None, has_tag

    if bm == "chiral_axial":
        ax_matches = list(_AXIAL_COMBINED_RE.finditer(cleaned))
        if ax_matches:
            last_m = ax_matches[-1]
            return ("P" if last_m.group("pos") is not None else "M"), has_tag
        return None, has_tag

    return (raw if raw else None), has_tag


def _canonical_target_answer(target_text: str, benchmark: str, y_cls: Optional[float] = None) -> Optional[str]:
    bm = canonical_benchmark(benchmark)
    parsed, _ = parse_generated_answer(target_text, bm)
    if parsed is not None:
        return parsed
    if y_cls is not None and math.isfinite(float(y_cls)):
        yi = int(round(float(y_cls)))
        if bm == "conformer_delta_e":
            return "A" if yi == 0 else "B"
        if bm in ("chiral_mirror", "seechem_3d"):
            return "R" if yi == 0 else "S"
        if bm == "chiral_axial":
            return "M" if yi == 0 else "P"
    return None


def compute_verifiable_reward(
    generated_text: str,
    target_text: str,
    benchmark: str,
    y_cls: Optional[float] = None,
    mirror_generated_text: Optional[str] = None,
) -> Dict[str, float]:
    """Compute exact physics-verifiable RLVR reward:
      - accuracy: +1.0 for exact canonical answer match, else 0.0
      - format: +0.2 for well-formed `<answer>...</answer>` tags
      - consistency: +0.5 when clean vs mirror/swap predictions are both valid and strictly opposite
                     (-0.25 if invariant/identical, penalizing chiral blindness or text shortcutting)
    """
    bm = canonical_benchmark(benchmark)
    pred, has_tag = parse_generated_answer(generated_text, bm)
    gold = _canonical_target_answer(target_text, bm, y_cls=y_cls)

    acc_r = 1.0 if (pred is not None and gold is not None and pred == gold) else 0.0
    fmt_r = 0.2 if has_tag else 0.0
    cons_r = 0.0
    if mirror_generated_text is not None and bm in ("chiral_mirror", "chiral_axial", "seechem_3d", "conformer_delta_e"):
        pred_mir, _ = parse_generated_answer(mirror_generated_text, bm)
        if pred is not None and pred_mir is not None:
            cons_r = 0.5 if pred != pred_mir else -0.25

    return {
        "total": float(acc_r + fmt_r + cons_r),
        "accuracy": float(acc_r),
        "format": float(fmt_r),
        "consistency": float(cons_r),
    }


def grpo_step(
    model: QuantumVisionLLM,
    ref_trainable_state: Dict[str, torch.Tensor],
    batch: Dict[str, Any],
    optimizer: torch.optim.Optimizer,
    *,
    group_size: int = 4,
    max_new_tokens: int = 24,
    temperature: float = 0.8,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
    max_grad_norm: float = 1.0,
    ref_param_refs: Optional[Dict[str, torch.nn.Parameter]] = None,
    amp_device: str = "cpu",
    dtype_amp: torch.dtype = torch.float32,
    use_amp: bool = False,
    scaler: Optional[Any] = None,
    anchor_batch: Optional[Dict[str, Any]] = None,
    sft_anchor_weight: float = 0.0,
) -> Dict[str, float]:
    """Execute one checkpoint-safe Physics-Verified GRPO optimization step.

    1. Sample `G = group_size` rollouts per prompt conditioned on clean 3D chemistry.
    2. For chiral (excluding achiral `alkene_ez`) / conformer-pair tasks, decode a
       mirror-flip / pair-swap counterfactual rollout to score physical anti-symmetry.
    3. Group-normalize verifiable rewards: `A_j = (r_j - mean(r)) / (std(r) + 1e-6)`.
    4. Compute PPO-clipped policy-gradient loss + Schulman unbiased KL penalty against frozen
       reference trainable state via fast in-place `p.copy_` swaps, wrapped in AMP autocast.
    """
    assert model.mode == "llm_full" and model.llm is not None and model.tokenizer is not None
    device = next(model.heads.parameters()).device
    B = len(batch["benchmarks"])
    G = max(int(group_size), 2)

    pad_id = getattr(model.tokenizer, "pad_token_id", None)
    eos_id = getattr(model.tokenizer, "eos_token_id", None)
    if isinstance(pad_id, (list, tuple)):
        pad_id = pad_id[0] if pad_id else None
    if isinstance(eos_id, (list, tuple)):
        eos_id = eos_id[0] if eos_id else None
    if pad_id is None:
        pad_id = eos_id if eos_id is not None else 0

    subsets = list(batch.get("subsets") or [""] * B)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        with torch.amp.autocast(device_type=amp_device, dtype=dtype_amp, enabled=use_amp):
            gen_texts, gen_ids = model.generate_text(
                batch,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                num_return_sequences=G,
                return_ids=True,
            )
            # Optional mirror-flip / pair-swap physical consistency decode (exclude alkene_ez!)
            bms_set = set(batch["benchmarks"])
            has_pairs = any(m is not None for m in (batch.get("mol_b") or []))
            has_non_ez_chiral = any(s != "alkene_ez" for s in subsets)
            mirror_texts: Optional[List[str]] = None
            if bms_set <= {"chiral_mirror", "chiral_axial", "seechem_3d"} and has_non_ez_chiral:
                mirror_texts = model.generate_text(
                    batch, max_new_tokens=max_new_tokens, mirror_flip=True, do_sample=False
                )  # type: ignore[assignment]
            elif has_pairs and bms_set <= {"conformer_delta_e"}:
                mirror_texts = model.generate_text(
                    batch, max_new_tokens=max_new_tokens, swap_pairs=True, do_sample=False
                )  # type: ignore[assignment]

    if gen_ids.ndim == 1:
        gen_ids = gen_ids.unsqueeze(0)
    if gen_ids.shape[1] == 0:
        gen_ids = torch.full((B * G, 1), pad_id, device=device, dtype=torch.long)

    # Build completion validity mask (stop after first EOS)
    comp_mask = torch.ones_like(gen_ids, dtype=torch.float32)
    if eos_id is not None:
        is_eos = (gen_ids == eos_id).cumsum(dim=1)
        comp_mask = (is_eos <= 1).float()
    if pad_id is not None and pad_id != eos_id:
        comp_mask = comp_mask * (gen_ids != pad_id).float()
    comp_mask[:, 0] = 1.0

    # Score every rollout with verifiable physics rewards and group-normalize advantages
    rewards = torch.zeros((B, G), device=device, dtype=torch.float32)
    acc_list: List[float] = []
    cons_list: List[float] = []
    targets_y_cls = batch.get("targets", {}).get("y_cls")
    for b in range(B):
        bm = batch["benchmarks"][b]
        tgt_txt = batch["target_texts"][b]
        yc = float(targets_y_cls[b].item()) if targets_y_cls is not None else None
        # Never score mirror-flip anti-symmetry on achiral alkene_ez diastereomers!
        mir_txt = None if subsets[b] == "alkene_ez" else (mirror_texts[b] if mirror_texts is not None else None)
        for g in range(G):
            idx = b * G + g
            r_dict = compute_verifiable_reward(
                generated_text=gen_texts[idx],
                target_text=tgt_txt,
                benchmark=bm,
                y_cls=yc,
                mirror_generated_text=mir_txt,
            )
            rewards[b, g] = r_dict["total"]
            acc_list.append(r_dict["accuracy"])
            cons_list.append(r_dict["consistency"])

    r_mean = rewards.mean(dim=1, keepdim=True)
    r_std = rewards.std(dim=1, unbiased=False, keepdim=True)
    advantages = ((rewards - r_mean) / (r_std + 1e-6)).reshape(B * G)  # (B*G,)

    # Expand prompts and molecules by G to score completions in parallel
    mol_a_exp = [m for m in batch["mol_a"] for _ in range(G)]
    mol_b_raw = batch.get("mol_b")
    mol_b_exp = [m for m in mol_b_raw for _ in range(G)] if mol_b_raw is not None else None
    p_ids_exp = batch["prompt_input_ids"].to(device).repeat_interleave(G, dim=0)
    p_mask_exp = batch["prompt_attention_mask"].to(device).repeat_interleave(G, dim=0)

    if ref_param_refs is None:
        ref_param_refs = {n: p for n, p in model.named_parameters() if n in ref_trainable_state}

    # 1. Old policy log-probs (detached)
    with torch.no_grad():
        with torch.amp.autocast(device_type=amp_device, dtype=dtype_amp, enabled=use_amp):
            old_logp = model.compute_completion_logprobs(
                mol_a_exp, mol_b_exp, p_ids_exp, p_mask_exp, gen_ids, comp_mask
            ).detach()
        model.clear_bridge_context()

        # 2. Reference policy log-probs via fast direct in-place p.copy_ over trainable params
        backup_params = {n: p.detach().clone() for n, p in ref_param_refs.items()}
        try:
            for n, p in ref_param_refs.items():
                p.copy_(ref_trainable_state[n].to(device=p.device, dtype=p.dtype))
            with torch.amp.autocast(device_type=amp_device, dtype=dtype_amp, enabled=use_amp):
                ref_logp = model.compute_completion_logprobs(
                    mol_a_exp, mol_b_exp, p_ids_exp, p_mask_exp, gen_ids, comp_mask
                ).detach()
            model.clear_bridge_context()
        finally:
            for n, p in ref_param_refs.items():
                p.copy_(backup_params[n])

    # 3. Current policy log-probs WITH gradients + PPO-clipped GRPO objective + KL penalty
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=amp_device, dtype=dtype_amp, enabled=use_amp):
        cur_logp = model.compute_completion_logprobs(
            mol_a_exp, mol_b_exp, p_ids_exp, p_mask_exp, gen_ids, comp_mask
        )
        ratio = torch.exp((cur_logp - old_logp).clamp(-10.0, 10.0))
        adv_tok = advantages.unsqueeze(1)
        surr1 = ratio * adv_tok
        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_tok
        pg_loss = -torch.minimum(surr1, surr2)

        # Schulman non-negative unbiased KL estimator: exp(ref - cur) - (ref - cur) - 1
        log_r = (ref_logp - cur_logp).clamp(-10.0, 10.0)
        kl_tok = torch.exp(log_r) - log_r - 1.0

        denom = comp_mask.sum().clamp_min(1.0)
        loss = ((pg_loss + kl_beta * kl_tok) * comp_mask).sum() / denom

    if scaler is not None:
        scaler.scale(loss).backward()
    else:
        loss.backward()
    model.clear_bridge_context()

    # Optional continuous-head SFT anchor (prevents QM9 / MoleculeACE / RegioSQM drift during GRPO!)
    anchor_loss_val = 0.0
    if anchor_batch is not None and sft_anchor_weight > 0.0:
        with torch.amp.autocast(device_type=amp_device, dtype=dtype_amp, enabled=use_amp):
            anc_out = model(anchor_batch, perturb_mode="none", lm_loss_weight=0.0, task_loss_weight=1.0)
            anc_task = anc_out.get("task_loss")
            if anc_task is not None and anc_task.requires_grad:
                anc_scaled = float(sft_anchor_weight) * anc_task
                anchor_loss_val = float(anc_task.detach().float().item())
            else:
                anc_scaled = None
        if anc_scaled is not None:
            if scaler is not None:
                scaler.scale(anc_scaled).backward()
            else:
                anc_scaled.backward()
        model.clear_bridge_context()

    if scaler is not None:
        scaler.unscale_(optimizer)
    trainable_params = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
    grad_norm = (
        float(torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm).item())
        if trainable_params
        else 0.0
    )
    if math.isfinite(float(loss.detach().item())) and math.isfinite(grad_norm):
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    if not was_training:
        model.eval()

    return {
        "grpo_loss": float(loss.detach().item()),
        "anchor_loss": anchor_loss_val,
        "mean_reward": float(rewards.mean().item()),
        "mean_accuracy": float(np.mean(acc_list)) if acc_list else 0.0,
        "mean_consistency": float(np.mean(cons_list)) if cons_list else 0.0,
        "mean_kl": float(((kl_tok.detach() * comp_mask).sum() / denom).item()),
        "grad_norm": grad_norm,
    }


def push_checkpoint_to_hub(out_dir: Path, repo_id: str) -> None:
    """Upload trainable checkpoint (`state/best.pt`), `config.json`, and `metrics.json` to HF Hub."""
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        logger.warning("--push-to-hub requested for %s but HF_TOKEN env var is not set; skipping upload.", repo_id)
        return
    try:
        from huggingface_hub import HfApi  # type: ignore

        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, exist_ok=True, repo_type="model")
        for rel in ("config.json", "metrics.json", "state/best.pt", "train_history.jsonl"):
            p = out_dir / rel
            if p.exists():
                api.upload_file(path_or_fileobj=str(p), path_in_repo=rel, repo_id=repo_id, repo_type="model")
        logger.info("Uploaded trainable checkpoint & artifacts to HuggingFace Hub: %s", repo_id)
    except Exception as exc:
        logger.warning("Failed to push checkpoint to HuggingFace Hub (%s): %s", repo_id, exc)


def build_optimizer_and_scheduler(
    model: QuantumVisionLLM,
    lr: float,
    bridge_lr_mult: float,
    weight_decay: float,
    max_steps: int,
    warmup_ratio: float,
    gate_lr_mult: float = 10.0,
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    """Separate LoRA, DeepStack gates (`gamma_*`), and Bridge/Packer/Head parameter groups
    with zero weight decay on norms/biases/gates."""
    lora_decay, lora_nodecay = [], []
    chem_decay, chem_nodecay = [], []
    gate_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "gamma_" in name:
            gate_params.append(param)
            continue
        is_no_decay = (
            param.ndim <= 1
            or "bias" in name.lower()
            or "norm" in name.lower()
            or "embed" in name.lower()
        )
        is_lora = "lora_" in name
        if is_lora:
            (lora_nodecay if is_no_decay else lora_decay).append(param)
        else:
            (chem_nodecay if is_no_decay else chem_decay).append(param)

    groups = []
    if lora_decay:
        groups.append({"params": lora_decay, "lr": lr, "weight_decay": weight_decay})
    if lora_nodecay:
        groups.append({"params": lora_nodecay, "lr": lr, "weight_decay": 0.0})
    chem_lr = lr * bridge_lr_mult
    if chem_decay:
        groups.append({"params": chem_decay, "lr": chem_lr, "weight_decay": weight_decay})
    if chem_nodecay:
        groups.append({"params": chem_nodecay, "lr": chem_lr, "weight_decay": 0.0})
    if gate_params:
        groups.append({"params": gate_params, "lr": lr * gate_lr_mult, "weight_decay": 0.0})

    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)

    warmup_steps = max(1, int(round(max_steps * warmup_ratio)))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(max_steps - warmup_steps, 1))
        progress = min(max(progress, 0.0), 1.0)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    return optimizer, scheduler


def train_stage3_grpo(
    args: argparse.Namespace,
    model: QuantumVisionLLM,
    train_loader: DataLoader,
    batch_sampler: BalancedBenchmarkBatchSampler,
    val_loader: Optional[DataLoader],
    out_dir: Path,
    state_dir: Path,
    config_payload: Dict[str, Any],
    benchmarks: Sequence[str],
    qm9_stats: QM9Stats,
    target_vocab: Dict[str, int],
    *,
    amp_device: str = "cpu",
    dtype_amp: torch.dtype = torch.float32,
    use_amp: bool = False,
    scaler: Optional[Any] = None,
    eval_every: int = 25,
    anchor_loader: Optional[DataLoader] = None,
    moleculeace_stats: Optional[MoleculeACEStats] = None,
) -> Dict[str, Any]:
    """Run Stage-3 Physics-Verified GRPO / RLVR training loop with atomic checkpointing."""
    lr = args.lr if args.lr is not None else 5e-5
    max_steps = int(args.max_steps) if (args.max_steps is not None and args.max_steps > 0) else 200
    eval_interval = max(1, int(eval_every))
    optimizer, scheduler = build_optimizer_and_scheduler(
        model=model,
        lr=lr,
        bridge_lr_mult=args.bridge_lr_mult,
        weight_decay=args.weight_decay,
        max_steps=max_steps,
        warmup_ratio=args.warmup_ratio,
        gate_lr_mult=args.gate_lr_mult,
    )
    ref_state = {k: v.detach().cpu().clone() for k, v in model.trainable_state_dict().items()}
    ref_param_refs = {n: p for n, p in model.named_parameters() if n in ref_state}
    history_path = out_dir / "train_history.jsonl"
    best_metric = -float("inf")
    ema_reward: Optional[float] = None
    global_step = 0
    epoch = 0
    t_start = time.time()

    def _save_grpo_ckpt(step: int, score_val: float, val_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return {
            "global_step": step,
            "epoch": epoch,
            "stage": 3,
            "seed": int(args.seed),
            "benchmarks": list(benchmarks),
            "model_config": model.cfg.to_dict(),
            "qm9_stats": qm9_stats.to_dict(),
            "moleculeace_stats": (moleculeace_stats or MoleculeACEStats.identity()).to_dict(),
            "target_vocab": target_vocab,
            "model_state": model.trainable_state_dict(),
            "best_grpo_reward": float(ema_reward if ema_reward is not None else score_val),
            "best_val_score": float(score_val),
            "val_info": val_info or {},
        }

    sft_anchor_w = float(getattr(args, "grpo_sft_anchor_weight", 0.30))
    anchor_iter = iter(anchor_loader) if (anchor_loader is not None and len(anchor_loader) > 0 and sft_anchor_w > 0.0) else None
    if anchor_iter is not None:
        logger.info("Stage-3 GRPO: continuous SFT anchor ENABLED (weight=%.3f, %d batches/epoch).", sft_anchor_w, len(anchor_loader))

    while global_step < max_steps:
        batch_sampler.set_epoch(epoch)
        for batch in train_loader:
            if global_step >= max_steps:
                break
            anc_batch: Optional[Dict[str, Any]] = None
            if anchor_iter is not None and anchor_loader is not None:
                try:
                    anc_batch = next(anchor_iter)
                except StopIteration:
                    anchor_iter = iter(anchor_loader)
                    anc_batch = next(anchor_iter)
            stats = grpo_step(
                model=model,
                ref_trainable_state=ref_state,
                batch=batch,
                optimizer=optimizer,
                group_size=args.grpo_group_size,
                max_new_tokens=args.grpo_max_new_tokens,
                temperature=args.grpo_temperature,
                clip_eps=args.grpo_clip_eps,
                kl_beta=args.grpo_kl_beta,
                max_grad_norm=args.max_grad_norm,
                ref_param_refs=ref_param_refs,
                amp_device=amp_device,
                dtype_amp=dtype_amp,
                use_amp=use_amp,
                scaler=scaler,
                anchor_batch=anc_batch,
                sft_anchor_weight=sft_anchor_w,
            )
            scheduler.step()
            global_step += 1
            ema_reward = (
                stats["mean_reward"]
                if ema_reward is None
                else (0.9 * ema_reward + 0.1 * stats["mean_reward"])
            )
            stats["ema_reward"] = float(ema_reward)

            if global_step % max(1, args.log_every) == 0 or global_step == 1:
                rec = {"step": global_step, "epoch": epoch, "stage": 3, **stats}
                logger.info(
                    "GRPO step %d/%d | %s",
                    global_step,
                    max_steps,
                    json.dumps({k: round(v, 4) for k, v in stats.items()}),
                )
                with open(history_path, "a", encoding="utf-8") as hf:
                    hf.write(json.dumps(rec) + "\n")

            if global_step % eval_interval == 0 or global_step == max_steps:
                val_info: Optional[Dict[str, Any]] = None
                if val_loader is not None and len(val_loader) > 0:
                    val_info = evaluate_validation(
                        model=model,
                        val_loader=val_loader,
                        qm9_stats=qm9_stats,
                        dtype_amp=dtype_amp,
                        use_amp=use_amp,
                        moleculeace_stats=moleculeace_stats,
                    )
                    cand_score = 0.5 * float(ema_reward) + 0.5 * float(val_info["val_score"])
                    val_rec = {
                        "step": global_step,
                        "stage": 3,
                        "ema_reward": round(float(ema_reward), 5),
                        "val_score": round(float(val_info["val_score"]), 5),
                        "per_benchmark": val_info["per_benchmark"],
                    }
                    logger.info("GRPO VAL step %d | %s", global_step, json.dumps(val_rec))
                    with open(history_path, "a", encoding="utf-8") as hf:
                        hf.write(json.dumps(val_rec) + "\n")
                else:
                    cand_score = float(ema_reward)

                ckpt_obj = _save_grpo_ckpt(global_step, cand_score, val_info=val_info)
                atomic_torch_save(state_dir / "latest", ckpt_obj)
                if cand_score >= best_metric:
                    best_metric = cand_score
                    atomic_torch_save(state_dir / "best.pt", ckpt_obj)
        epoch += 1

    if not (state_dir / "best.pt").exists():
        ckpt_obj = _save_grpo_ckpt(global_step, float(ema_reward or 0.0))
        atomic_torch_save(state_dir / "best.pt", ckpt_obj)
        atomic_torch_save(state_dir / "latest", ckpt_obj)

    config_payload.update(
        {
            "stage": 3,
            "completed_steps": global_step,
            "best_grpo_reward": float(ema_reward) if ema_reward is not None else 0.0,
            "best_val_score": best_metric if math.isfinite(best_metric) else 0.0,
            "train_seconds": round(time.time() - t_start, 2),
            "best_checkpoint": str(state_dir / "best.pt"),
        }
    )
    atomic_write_json(out_dir / "config.json", config_payload)
    if getattr(args, "push_to_hub", None):
        push_checkpoint_to_hub(out_dir, args.push_to_hub)
    return config_payload


# ---------------------------------------------------------------------------
# Main Training Function
# ---------------------------------------------------------------------------

def train(args: argparse.Namespace) -> Dict[str, Any]:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    seed_everything(args.seed)

    # Resolve --stage convenience shortcut
    stage = getattr(args, "stage", None)
    if stage == 1:
        args.mode = "fast_probe"
    elif stage in (2, 3):
        args.mode = "llm_full"

    benchmarks = parse_benchmark_list(args.benchmarks)
    data_dir = Path(args.data_dir)
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    out_dir = Path(args.out_dir or os.environ.get("RUN_DIR", "runs/quvis_run"))
    state_dir = out_dir / "state"
    state_dir.mkdir(parents=True, exist_ok=True)

    device, eff_dtype, dtype_amp, use_amp, use_scaler = resolve_device_and_dtype(
        getattr(args, "device", "auto"), args.dtype
    )
    amp_device = "cuda" if device.type == "cuda" else "cpu"
    use_4bit = bool(getattr(args, "load_in_4bit", False)) and (device.type == "cuda")
    if bool(getattr(args, "load_in_4bit", False)) and device.type != "cuda":
        logger.warning("--load-in-4bit requested on non-CUDA device %s; disabling 4-bit quantization.", device)
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_scaler else None

    logger.info(
        "Starting QuVis-Mol training | mode=%s arm=%s bridge=%s seed=%d benchmarks=%s device=%s dtype=%s 4bit=%s",
        args.mode,
        args.arm,
        args.bridge,
        args.seed,
        benchmarks,
        device,
        eff_dtype,
        use_4bit,
    )

    # 1. Load feature cache & dataset splits
    cache = FeatureCacheStore()
    cache.load_molecules_jsonl(data_dir, benchmarks)
    cache.load_cache_dir(cache_dir, benchmarks, arm=args.arm)
    fdims = cache.infer_feature_dims()

    all_train_records = load_task_records(data_dir, benchmarks, split="train")
    all_val_records = load_task_records(data_dir, benchmarks, split="val")
    # Fit QM9 & MoleculeACE standardizers and target vocab strictly on full train split (zero leakage!)
    qm9_stats = QM9Stats.fit(all_train_records)
    moleculeace_stats = MoleculeACEStats.fit(all_train_records)
    target_vocab = build_moleculeace_target_vocab(all_train_records)

    anchor_records: List[Dict[str, Any]] = []
    if stage == 3:
        train_records = [
            r for r in all_train_records
            if canonical_benchmark(r.get("benchmark", "")) in VERIFIABLE_GRPO_BENCHMARKS
        ]
        anchor_records = [
            r for r in all_train_records
            if canonical_benchmark(r.get("benchmark", "")) in {"qm9_electronic", "moleculeace", "regiosqm", "conformer_delta_e"}
        ]
        # Keep full val_records across all benchmarks so Stage-3 checkpoint selection guards QM9/MolACE/RegioSQM!
        val_records = list(all_val_records)
        logger.info(
            "Stage-3 GRPO filtered to verifiable benchmarks %s: train=%d, continuous_anchor=%d, full_val=%d",
            sorted(VERIFIABLE_GRPO_BENCHMARKS),
            len(train_records),
            len(anchor_records),
            len(val_records),
        )
    else:
        train_records = all_train_records
        val_records = all_val_records
    if not train_records:
        raise RuntimeError(f"No training records found under {data_dir} for benchmarks={benchmarks}")
    if not val_records:
        logger.warning("No val records found; carving 10%% deterministic validation slice from train.")
        rng_sp = random.Random(args.seed)
        shuffled = list(train_records)
        rng_sp.shuffle(shuffled)
        n_val = max(1, len(shuffled) // 10)
        val_records = shuffled[:n_val]
        train_records = shuffled[n_val:]

    # 2. Construct ModelConfig & QuantumVisionLLM
    model_cfg = ModelConfig(
        mode=args.mode,
        arm=args.arm,
        bridge=args.bridge,
        llm_name=args.llm_name,
        d_level=args.d_level,
        num_bridge_tokens=args.num_bridge_tokens,
        max_mol_tokens=args.max_mol_tokens,
        layer0_pool_mode=args.layer0_pool_mode,
        dropout=args.dropout,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        gradient_checkpointing=not args.no_grad_checkpointing,
        dtype=eff_dtype,
        load_in_4bit=use_4bit,
        use_raw_energy=args.use_raw_energy,
        use_extensive_stream=not args.no_extensive_stream,
        use_pareto_fusion=not getattr(args, "no_pareto_fusion", False),
        use_uncertainty_weighting=not getattr(args, "no_uncertainty_weighting", False),
        use_boltzmann_pool=bool(getattr(args, "use_boltzmann_pool", False)),
        drop_vision_tower=not getattr(args, "keep_vision_tower", False),
        num_moleculeace_targets=max(len(target_vocab) + 8, 64),
        random_encoder_seed=args.seed + 2026,
        feature_dims=fdims,
    )

    model = QuantumVisionLLM(model_cfg)
    if args.init_packer_from:
        init_path = Path(args.init_packer_from)
        if not init_path.exists():
            raise FileNotFoundError(f"--init-packer-from checkpoint not found: {init_path}")
        src_ckpt = torch.load(init_path, map_location="cpu", weights_only=False)
        src_state = src_ckpt.get("model_state", src_ckpt)
        cur_state = model.state_dict()
        # Transfer Stage-1 packer.* AND shape-compatible heads.moleculeace_* (2D ECFP + 3D heavy-atom cliff encoder!)
        transfer_state = {
            k: v
            for k, v in src_state.items()
            if (k.startswith("packer.") or k.startswith("heads.moleculeace_"))
            and k in cur_state
            and tuple(v.shape) == tuple(cur_state[k].shape)
        }
        missing_p, unexpected_p = model.load_state_dict(transfer_state, strict=False)
        n_packer = sum(1 for k in transfer_state if k.startswith("packer."))
        n_ace = sum(1 for k in transfer_state if k.startswith("heads.moleculeace_"))
        missing_packer = [k for k in missing_p if k.startswith("packer.")]
        logger.info(
            "Stage-2 Alignment: initialized %d packer + %d shape-matched MoleculeACE head tensors from %s "
            "(missing_packer=%d, unexpected=%d)",
            n_packer,
            n_ace,
            init_path,
            len(missing_packer),
            len(unexpected_p),
        )
    if args.freeze_packer:
        for p in model.packer.parameters():
            p.requires_grad = False
        logger.info("Stage-2 Alignment: froze Stage-1 aligned ChemFeaturePacker parameters.")
    model.to(device)
    param_counts = model.parameter_counts()
    logger.info("Model parameter counts: %s", json.dumps(param_counts))

    # 3. Datasets & DataLoaders
    train_ds = QuantumMolDataset(
        train_records,
        cache=cache,
        prompt_mode=args.prompt_mode,
        qm9_stats=qm9_stats,
        target_vocab=target_vocab,
        seed=args.seed,
        moleculeace_stats=moleculeace_stats,
    )
    val_prompt_mode = "blind" if args.prompt_mode == "blind" else "with_smiles"
    val_ds = QuantumMolDataset(
        val_records,
        cache=cache,
        prompt_mode=val_prompt_mode,
        qm9_stats=qm9_stats,
        target_vocab=target_vocab,
        seed=args.seed + 1,
        moleculeace_stats=moleculeace_stats,
    )
    train_collator = QuantumBatchCollator(
        mode=args.mode,
        tokenizer=model.tokenizer,
        max_seq_len=args.max_seq_len,
        include_targets_in_lm=True,
    )
    val_collator = QuantumBatchCollator(
        mode=args.mode,
        tokenizer=model.tokenizer,
        max_seq_len=args.max_seq_len,
        include_targets_in_lm=(args.mode == "llm_full"),
    )

    batch_sampler = BalancedBenchmarkBatchSampler(
        train_records,
        batch_size=args.batch_size,
        seed=args.seed,
        temperature=args.balance_temp,
        homogeneous_batches=True,
    )
    train_loader = DataLoader(
        train_ds,
        batch_sampler=batch_sampler,
        num_workers=args.num_workers,
        collate_fn=train_collator,
        worker_init_fn=_worker_init_fn,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.eval_batch_size or args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=val_collator,
        pin_memory=(device.type == "cuda"),
    )

    # 4. Compute exact equal step budget
    steps_per_epoch = max(len(train_loader) // max(args.grad_accum, 1), 1)
    if args.max_steps is not None and args.max_steps > 0:
        max_steps = int(args.max_steps)
    else:
        max_steps = int(args.epochs * steps_per_epoch)
    eval_every = max(1, int(args.eval_every if args.eval_every > 0 else max(max_steps // 10, 10)))

    lr = args.lr if args.lr is not None else (5e-5 if stage == 3 else (2e-4 if args.mode == "llm_full" else 1e-3))

    # 5. Optional resume from atomic `state/latest` (Stage 3 loads ONLY model_state, skipping Stage-2 optimizer!)
    global_step = 0
    best_val_score = -float("inf")
    best_step = 0
    no_improve_evals = 0
    epoch = 0

    resume_path = Path(args.resume) if args.resume else (state_dir / "latest")
    if stage == 3:
        if args.resume and resume_path.exists():
            logger.info("Stage-3 GRPO: loading model_state only from %s", resume_path)
            ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
            model.load_trainable_state_dict(ckpt["model_state"])
            if ckpt.get("qm9_stats"):
                qm9_stats = QM9Stats.from_dict(ckpt["qm9_stats"])
            if ckpt.get("moleculeace_stats"):
                moleculeace_stats = MoleculeACEStats.from_dict(ckpt["moleculeace_stats"])
                train_ds.moleculeace_stats = moleculeace_stats
                val_ds.moleculeace_stats = moleculeace_stats
            if ckpt.get("target_vocab"):
                target_vocab = dict(ckpt["target_vocab"])
        optimizer = None
        scheduler = None
    else:
        optimizer, scheduler = build_optimizer_and_scheduler(
            model=model,
            lr=lr,
            bridge_lr_mult=args.bridge_lr_mult,
            weight_decay=args.weight_decay,
            max_steps=max_steps,
            warmup_ratio=args.warmup_ratio,
            gate_lr_mult=args.gate_lr_mult,
        )
        if args.resume or (args.auto_resume and resume_path.exists()):
            if resume_path.exists():
                logger.info("Resuming training state from %s", resume_path)
                ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
                model.load_trainable_state_dict(ckpt["model_state"])
                if "optimizer_state" in ckpt:
                    optimizer.load_state_dict(ckpt["optimizer_state"])
                if "scheduler_state" in ckpt:
                    scheduler.load_state_dict(ckpt["scheduler_state"])
                global_step = int(ckpt.get("global_step", 0))
                best_val_score = float(ckpt.get("best_val_score", -float("inf")))
                best_step = int(ckpt.get("best_step", 0))
                no_improve_evals = int(ckpt.get("no_improve_evals", 0))
                epoch = int(ckpt.get("epoch", 0))

    # Write initial config.json before training begins (updated again at completion)
    config_payload: Dict[str, Any] = {
        "seed": int(args.seed),
        "stage": int(stage) if stage is not None else (1 if args.mode == "fast_probe" else 2),
        "mode": args.mode,
        "arm": args.arm,
        "bridge": args.bridge,
        "benchmarks": benchmarks,
        "prompt_mode": args.prompt_mode,
        "counterfactual_weight": float(args.counterfactual_weight),
        "counterfactual_margin": float(args.counterfactual_margin),
        "counterfactual_mode": args.counterfactual_mode,
        "cf_every": int(args.cf_every),
        "use_extensive_stream": not args.no_extensive_stream,
        "init_packer_from": str(args.init_packer_from) if args.init_packer_from else None,
        "freeze_packer": bool(args.freeze_packer),
        "gate_lr_mult": float(args.gate_lr_mult),
        "max_steps": max_steps,
        "batch_size": int(args.batch_size),
        "grad_accum": int(args.grad_accum),
        "effective_batch_size": int(args.batch_size * args.grad_accum),
        "lr": float(lr),
        "bridge_lr_mult": float(args.bridge_lr_mult),
        "weight_decay": float(args.weight_decay),
        "warmup_ratio": float(args.warmup_ratio),
        "max_grad_norm": float(args.max_grad_norm),
        "lm_loss_weight": float(args.lm_loss_weight),
        "task_loss_weight": float(args.task_loss_weight),
        "patience": int(args.patience),
        "eval_every": int(eval_every),
        "model_config": model_cfg.to_dict(),
        "parameter_counts": param_counts,
        "hooked_layers": list(model.hooked_layers),
        "qm9_stats": qm9_stats.to_dict(),
        "moleculeace_stats": moleculeace_stats.to_dict(),
        "target_vocab": target_vocab,
        "train_size": len(train_records),
        "val_size": len(val_records),
        "loaded_cache_files": cache.loaded_files,
    }
    atomic_write_json(out_dir / "config.json", config_payload)

    # Dispatch Stage-3 Physics-Verified GRPO / RLVR when --stage 3 is requested
    if stage == 3:
        anchor_loader: Optional[DataLoader] = None
        if anchor_records and float(getattr(args, "grpo_sft_anchor_weight", 0.30)) > 0.0:
            anchor_ds = QuantumMolDataset(
                anchor_records,
                cache=cache,
                prompt_mode=args.prompt_mode,
                qm9_stats=qm9_stats,
                target_vocab=target_vocab,
                seed=args.seed + 313,
                moleculeace_stats=moleculeace_stats,
            )
            anchor_sampler = BalancedBenchmarkBatchSampler(
                anchor_records,
                batch_size=max(args.batch_size, 4),
                seed=args.seed + 313,
                temperature=args.balance_temp,
                homogeneous_batches=True,
            )
            anchor_loader = DataLoader(
                anchor_ds,
                batch_sampler=anchor_sampler,
                num_workers=args.num_workers,
                collate_fn=train_collator,
                worker_init_fn=_worker_init_fn,
                pin_memory=(device.type == "cuda"),
            )
        return train_stage3_grpo(
            args=args,
            model=model,
            train_loader=train_loader,
            batch_sampler=batch_sampler,
            val_loader=val_loader,
            out_dir=out_dir,
            state_dir=state_dir,
            config_payload=config_payload,
            benchmarks=benchmarks,
            qm9_stats=qm9_stats,
            target_vocab=target_vocab,
            amp_device=amp_device,
            dtype_amp=dtype_amp,
            use_amp=use_amp,
            scaler=scaler,
            eval_every=eval_every,
            anchor_loader=anchor_loader,
            moleculeace_stats=moleculeace_stats,
        )

    assert optimizer is not None and scheduler is not None

    def _build_checkpoint(step: int, val_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return {
            "global_step": int(step),
            "epoch": int(epoch),
            "best_val_score": float(best_val_score),
            "best_step": int(best_step),
            "no_improve_evals": int(no_improve_evals),
            "seed": int(args.seed),
            "benchmarks": benchmarks,
            "model_config": model_cfg.to_dict(),
            "qm9_stats": qm9_stats.to_dict(),
            "moleculeace_stats": moleculeace_stats.to_dict(),
            "target_vocab": target_vocab,
            "model_state": model.trainable_state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "val_info": val_info or {},
            "gate_stats": model.bridge.gate_stats() if model.bridge is not None else {},
        }

    # 6. Training Loop (strict equal step budget)
    history_path = out_dir / "train_history.jsonl"
    use_cf = (args.counterfactual_weight > 0.0) and (args.arm != "smiles_only")
    t_start = time.time()

    model.train()
    optimizer.zero_grad(set_to_none=True)
    micro_step = 0
    accum_loss = 0.0
    accum_task_loss = 0.0
    accum_lm_loss = 0.0
    accum_cf_loss = 0.0
    cf_gen = torch.Generator(device="cpu").manual_seed(args.seed + 777)

    stop_training = False
    while global_step < max_steps and not stop_training:
        batch_sampler.set_epoch(epoch)
        for batch in train_loader:
            if global_step >= max_steps or stop_training:
                break

            cf_loss_val = 0.0
            cf_kwargs = _choose_counterfactual_kwargs(batch, args.counterfactual_mode)

            # Checkpoint-safe exact 2-pass decoupled Counterfactual Anti-Shortcut Margin Loss:
            #   Pass 0 (no_grad): evaluate s_cf under corrupted chemistry (same text prompt!)
            #   Pass 1 (grad):    evaluate clean chemistry, compute exact detached g = dL_cf/d(s_cf),
            #                     backward (L_task - (g * s_clean).sum()) while ctx_clean is active!
            #   Pass 2 (grad):    if g > 0, evaluate corrupted chemistry, backward +(g * s_cf).sum()
            #                     while ctx_cf is active! (Zero checkpoint recompute collision!)
            s_cf_detached: Optional[torch.Tensor] = None
            cf_gen_state: Optional[torch.Tensor] = None
            # Skip MolPO shuffle Pass-2 ascent on moleculeace (prevents actively anti-training SMILES SAR!)
            batch_bms_set = {canonical_benchmark(b) for b in batch["benchmarks"]}
            do_cf_now = (
                use_cf
                and ((global_step % max(int(args.cf_every), 1)) == 0)
                and (batch_bms_set != {"moleculeace"})
            )
            if do_cf_now:
                cf_gen_state = cf_gen.get_state()
                with torch.no_grad():
                    with torch.amp.autocast(device_type=amp_device, dtype=dtype_amp, enabled=use_amp):
                        out_cf_nograd = model(
                            batch,
                            lm_loss_weight=args.lm_loss_weight,
                            task_loss_weight=args.task_loss_weight,
                            generator=cf_gen,
                            **cf_kwargs,
                        )
                    s_cf_detached = out_cf_nograd["score_per_sample"].detach().float()
                    model.clear_bridge_context()

            with torch.amp.autocast(device_type=amp_device, dtype=dtype_amp, enabled=use_amp):
                out_clean = model(
                    batch,
                    perturb_mode="none",
                    lm_loss_weight=args.lm_loss_weight,
                    task_loss_weight=args.task_loss_weight,
                )
                clean_loss = out_clean["loss"]
                assert clean_loss is not None
                loss_pass1 = clean_loss

                g_vec: Optional[torch.Tensor] = None
                if do_cf_now and s_cf_detached is not None:
                    cf_loss_scalar, g_vec = compute_counterfactual_margin_weights(
                        s_clean=out_clean["score_per_sample"],
                        s_corrupted=s_cf_detached,
                        margin=args.counterfactual_margin,
                        weight=args.counterfactual_weight,
                    )
                    cf_loss_val = float(cf_loss_scalar.item())
                    # Pull up s_clean by -g * s_clean
                    loss_pass1 = loss_pass1 - (g_vec.to(device=device) * out_clean["score_per_sample"]).sum()

                scaled_pass1 = loss_pass1 / float(args.grad_accum)

            if scaler is not None:
                scaler.scale(scaled_pass1).backward()
            else:
                scaled_pass1.backward()
            model.clear_bridge_context()

            # Pass 2: push down corrupted score s_cf by +g * s_cf (anti-shortcut gradient!)
            if do_cf_now and g_vec is not None and bool((g_vec > 1e-6).any().item()):
                # Restore exact generator state from Pass 0 so shuffle derangement matches bit-for-bit
                if cf_gen_state is not None:
                    cf_gen.set_state(cf_gen_state)
                with torch.amp.autocast(device_type=amp_device, dtype=dtype_amp, enabled=use_amp):
                    out_cf = model(
                        batch,
                        lm_loss_weight=args.lm_loss_weight,
                        task_loss_weight=args.task_loss_weight,
                        generator=cf_gen,
                        **cf_kwargs,
                    )
                    loss_pass2 = (g_vec.to(device=device) * out_cf["score_per_sample"]).sum()
                    scaled_pass2 = loss_pass2 / float(args.grad_accum)

                if scaler is not None:
                    scaler.scale(scaled_pass2).backward()
                else:
                    scaled_pass2.backward()
                model.clear_bridge_context()

            accum_loss += float(clean_loss.detach().float().item()) / float(args.grad_accum)
            if out_clean.get("task_loss") is not None:
                accum_task_loss += float(out_clean["task_loss"].detach().float().item()) / float(args.grad_accum)
            if out_clean.get("lm_loss") is not None:
                accum_lm_loss += float(out_clean["lm_loss"].detach().float().item()) / float(args.grad_accum)
            accum_cf_loss += cf_loss_val / float(args.grad_accum)
            micro_step += 1

            if micro_step % args.grad_accum == 0:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                # Decoupled per-module gradient clipping so geometric SE(3) scalarizer Jacobians
                # can never starve LLM LoRA, ChemDeepStack gates, or readout heads!
                mod_groups = {
                    "packer": [p for n, p in model.named_parameters() if p.requires_grad and p.grad is not None and n.startswith("packer.")],
                    "bridge": [p for n, p in model.named_parameters() if p.requires_grad and p.grad is not None and n.startswith("bridge.")],
                    "heads": [p for n, p in model.named_parameters() if p.requires_grad and p.grad is not None and (n.startswith("heads.") or n.startswith("probe."))],
                    "uncertainty": [p for n, p in model.named_parameters() if p.requires_grad and p.grad is not None and n.startswith("uncertainty_loss.")],
                    "lora": [p for n, p in model.named_parameters() if p.requires_grad and p.grad is not None and "lora_" in n],
                }
                g_norms: List[float] = []
                for g_ps in mod_groups.values():
                    if g_ps:
                        g_norms.append(float(torch.nn.utils.clip_grad_norm_(g_ps, args.max_grad_norm).item()))
                grad_norm = max(g_norms) if g_norms else 0.0
                if not all(math.isfinite(x) for x in g_norms) or not math.isfinite(accum_loss):
                    logger.warning("Skipping non-finite optimizer step at global_step=%d (loss=%s, grad_norm=%s)", global_step, accum_loss, grad_norm)
                    optimizer.zero_grad(set_to_none=True)
                    accum_loss = 0.0
                    accum_task_loss = 0.0
                    accum_lm_loss = 0.0
                    accum_cf_loss = 0.0
                    continue
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if device.type == "mps" and global_step % 10 == 0:
                    torch.mps.empty_cache()

                if global_step % max(1, args.log_every) == 0 or global_step == 1:
                    cur_lr = scheduler.get_last_lr()[0]
                    gates = model.bridge.gate_stats() if model.bridge is not None else {}
                    log_rec = {
                        "step": global_step,
                        "epoch": epoch,
                        "train_loss": round(accum_loss, 5),
                        "task_loss": round(accum_task_loss, 5),
                        "lm_loss": round(accum_lm_loss, 5),
                        "cf_loss": round(accum_cf_loss, 5),
                        "grad_norm": round(grad_norm, 4),
                        "lr": cur_lr,
                        "elapsed_sec": round(time.time() - t_start, 2),
                        "gates": {k: round(v, 5) for k, v in gates.items()},
                    }
                    logger.info(
                        "step %d/%d | loss=%.4f (task=%.4f lm=%.4f) cf=%.4f grad=%.3f lr=%.2e gates=%s",
                        global_step,
                        max_steps,
                        accum_loss,
                        accum_task_loss,
                        accum_lm_loss,
                        accum_cf_loss,
                        grad_norm,
                        cur_lr,
                        log_rec["gates"],
                    )
                    with open(history_path, "a", encoding="utf-8") as hf:
                        hf.write(json.dumps(log_rec) + "\n")

                accum_loss = 0.0
                accum_task_loss = 0.0
                accum_lm_loss = 0.0
                accum_cf_loss = 0.0

                # Periodic Validation + Atomic Checkpointing + Early Stopping
                if global_step % eval_every == 0 or global_step == max_steps:
                    val_info = evaluate_validation(
                        model=model,
                        val_loader=val_loader,
                        qm9_stats=qm9_stats,
                        dtype_amp=dtype_amp,
                        use_amp=use_amp,
                        moleculeace_stats=moleculeace_stats,
                    )
                    val_score = float(val_info["val_score"])
                    improved = val_score > best_val_score + 1e-6
                    if improved:
                        best_val_score = val_score
                        best_step = global_step
                        no_improve_evals = 0
                    else:
                        no_improve_evals += 1

                    ckpt_obj = _build_checkpoint(global_step, val_info=val_info)
                    # Atomic latest checkpoint (`state/latest` per factory contract)
                    atomic_torch_save(state_dir / "latest", ckpt_obj)
                    if improved:
                        atomic_torch_save(state_dir / "best.pt", ckpt_obj)

                    val_log = {
                        "step": global_step,
                        "val_score": round(val_score, 5),
                        "val_loss": round(float(val_info["val_loss"]), 5),
                        "best_val_score": round(best_val_score, 5),
                        "improved": improved,
                        "per_benchmark": val_info["per_benchmark"],
                    }
                    logger.info("VAL step %d | %s", global_step, json.dumps(val_log))
                    with open(history_path, "a", encoding="utf-8") as hf:
                        hf.write(json.dumps(val_log) + "\n")

                    if args.patience > 0 and no_improve_evals >= args.patience:
                        logger.info(
                            "Early stopping at step %d (best_step=%d, best_val_score=%.5f)",
                            global_step,
                            best_step,
                            best_val_score,
                        )
                        stop_training = True
                        break
        epoch += 1

    # Ensure best.pt exists even if training stopped before an improvement
    best_path = state_dir / "best.pt"
    if not best_path.exists():
        atomic_torch_save(best_path, _build_checkpoint(global_step))
    if not (state_dir / "latest").exists():
        atomic_torch_save(state_dir / "latest", _build_checkpoint(global_step))

    elapsed = round(time.time() - t_start, 2)
    final_gates = model.bridge.gate_stats() if model.bridge is not None else {}
    config_payload.update(
        {
            "completed_steps": int(global_step),
            "best_step": int(best_step),
            "best_val_score": float(best_val_score) if math.isfinite(best_val_score) else 0.0,
            "train_seconds": elapsed,
            "final_gate_stats": final_gates,
            "best_checkpoint": str(best_path),
            "latest_checkpoint": str(state_dir / "latest"),
        }
    )
    atomic_write_json(out_dir / "config.json", config_payload)
    logger.info("Training finished in %.1fs | best_step=%d | best_val_score=%.5f", elapsed, best_step, best_val_score)

    # Optional immediate evaluation via `eval_suite.py`
    if args.run_eval_after:
        from quvis_mol.eval_suite import run_evaluation

        eval_res = run_evaluation(
            checkpoint_path=best_path,
            data_dir=data_dir,
            cache_dir=cache_dir,
            out_dir=out_dir,
            benchmarks=benchmarks,
            run_tag=args.run_tag or f"{args.mode}_{args.arm}_{args.bridge}_s{args.seed}",
            batch_size=args.eval_batch_size or args.batch_size,
            max_seq_len=args.max_seq_len,
            seed=args.seed,
            metric_prefix=args.metric_prefix,
            device_pref=getattr(args, "device", "auto"),
            existing_model=model,
            existing_cache=cache,
        )
        config_payload["eval_summary"] = eval_res.get("summary", {})
        atomic_write_json(out_dir / "config.json", config_payload)

    if getattr(args, "push_to_hub", None):
        push_checkpoint_to_hub(out_dir, args.push_to_hub)

    return config_payload


# ---------------------------------------------------------------------------
# CLI Argument Parser
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train Quantum-Vision Molecular LLM (`QuVis-Mol`).")
    p.add_argument("--mode", choices=VALID_MODES, default="fast_probe")
    p.add_argument("--stage", type=int, choices=(1, 2, 3), default=None, help="Training stage: 1=fast_probe, 2=LLM SFT+MolPO, 3=Physics-Verified GRPO.")
    p.add_argument("--arm", choices=VALID_ARMS, default="quantum_vision")
    p.add_argument("--bridge", choices=VALID_BRIDGES, default="chem_deepstack")
    p.add_argument("--benchmarks", nargs="+", default=["all"], help="Benchmark names (space or comma separated) or 'all'.")
    p.add_argument("--data-dir", type=str, required=True, help="Processed dataset directory from quvis_mol/datasets.py.")
    p.add_argument("--cache-dir", type=str, default=None, help="Cached encoder .pt directory from quvis_mol/encoders.py.")
    p.add_argument("--out-dir", type=str, default=None, help="Run output directory (defaults to $RUN_DIR).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prompt-mode", choices=("with_smiles", "blind", "mixed"), default="mixed")
    p.add_argument("--counterfactual-weight", type=float, default=0.5)
    p.add_argument("--counterfactual-margin", type=float, default=0.5)
    p.add_argument("--counterfactual-mode", choices=("auto", "shuffle", "mirror_or_swap"), default="auto")
    p.add_argument("--cf-every", type=int, default=1, help="Apply counterfactual margin loss every N optimizer steps.")

    # Stage-3 GRPO hyperparameters
    p.add_argument("--grpo-group-size", type=int, default=4, help="Number of rollouts G per prompt in Stage-3 GRPO.")
    p.add_argument("--grpo-clip-eps", type=float, default=0.2, help="PPO clipping epsilon in Stage-3 GRPO.")
    p.add_argument("--grpo-kl-beta", type=float, default=0.04, help="KL regularization beta against frozen Stage-2 adapter.")
    p.add_argument("--grpo-max-new-tokens", type=int, default=32)
    p.add_argument("--grpo-temperature", type=float, default=0.8)
    p.add_argument(
        "--grpo-sft-anchor-weight",
        type=float,
        default=0.30,
        help="Continuous SFT anchor weight (QM9/MoleculeACE/RegioSQM/Conformer) during Stage-3 GRPO to prevent regression drift.",
    )

    # Backbone & bridge hyperparameters (held identical across arms!)
    p.add_argument("--llm-name", type=str, default="Qwen/Qwen4-35B-A3B")
    p.add_argument("--d-level", type=int, default=256)
    p.add_argument("--num-bridge-tokens", type=int, default=16)
    p.add_argument("--max-mol-tokens", type=int, default=32)
    p.add_argument("--layer0-pool-mode", choices=("attn_pool", "atom_cap"), default="attn_pool")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--no-grad-checkpointing", action="store_true")
    p.add_argument("--use-raw-energy", action="store_true")
    p.add_argument(
        "--no-extensive-stream",
        action="store_true",
        help="Disable Extensive-Intensive Dual-Stream Bridge (ablation for H4 Extensive-Normalization Bottleneck).",
    )
    p.add_argument(
        "--no-pareto-fusion",
        action="store_true",
        help="Disable Zero-Gated Residual Pareto Fusion (ablation comparing v2 split residual vs v1 concat).",
    )
    p.add_argument(
        "--no-uncertainty-weighting",
        action="store_true",
        help="Disable Kendall-Gal homoscedastic MultiTaskUncertaintyLoss.",
    )
    p.add_argument(
        "--use-boltzmann-pool",
        action="store_true",
        help="Enable Boltzmann multi-conformer thermodynamic descriptor projector (reads encoder_conformer_energies_kcal).",
    )
    p.add_argument(
        "--keep-vision-tower",
        action="store_true",
        help="Keep unused multimodal vision tower in VRAM instead of dropping it.",
    )
    p.add_argument(
        "--push-to-hub",
        type=str,
        default=None,
        help="Optional HuggingFace Hub repo_id to upload trainable adapter/bridge/config/metrics (uses HF_TOKEN).",
    )
    p.add_argument(
        "--init-packer-from",
        type=str,
        default=None,
        help="Optional Stage-1 checkpoint path to initialize ChemFeaturePacker weights (LLaVA/Qwen-VL 2-stage alignment).",
    )
    p.add_argument(
        "--freeze-packer",
        action="store_true",
        help="Freeze Stage-1 aligned ChemFeaturePacker parameters during Stage-2 LLM training.",
    )
    p.add_argument(
        "--gate-lr-mult",
        type=float,
        default=10.0,
        help="LR multiplier for zero-initialized ChemDeepStack tanh(gamma) gates.",
    )

    # Optimization & schedule (strict equal step budget)
    p.add_argument("--max-steps", type=int, default=None, help="Exact optimizer step budget (overrides --epochs).")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=None, help="Base LR (default 2e-4 llm_full, 1e-3 fast_probe).")
    p.add_argument("--bridge-lr-mult", type=float, default=2.0)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.08)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--lm-loss-weight", type=float, default=0.5)
    p.add_argument("--task-loss-weight", type=float, default=1.0)
    p.add_argument("--balance-temp", type=float, default=0.5)
    p.add_argument("--max-seq-len", type=int, default=384)
    p.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    p.add_argument("--device", type=str, default="auto", help="Execution device (auto, cuda, mps, cpu).")
    p.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="Load Qwen3-4B base weights in 4-bit NF4 QLoRA via bitsandbytes (recommended for 16GB T4).",
    )
    p.add_argument("--num-workers", type=int, default=0)

    # Checkpointing, logging & post-eval
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--eval-every", type=int, default=0, help="Steps between validation (0 = auto ~10x/run).")
    p.add_argument("--patience", type=int, default=5, help="Early stopping patience in val intervals (0 = disabled).")
    p.add_argument("--resume", type=str, default=None, help="Explicit checkpoint path to resume from.")
    p.add_argument("--auto-resume", action="store_true", help="Resume automatically if out-dir/state/latest exists.")
    p.add_argument("--run-eval-after", action="store_true", help="Run full eval_suite + anti-illusion controls after training.")
    p.add_argument("--run-tag", type=str, default=None)
    p.add_argument("--metric-prefix", type=str, default="")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
