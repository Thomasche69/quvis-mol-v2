"""Deterministic, zero-leakage dataset downloaders & builders for QuVis-Mol.

Benchmarks supported (all live-verified ungated URLs):
  1. conformer_delta_e : TorsionNet500 (500 fragments x 24 DFT conformers,
                         identical-SMILES pairwise lower-energy & delta-E).
  2. chiral_mirror     : Exact z -> -z mirror-image single-stereocenter (R)/(S)
                         enantiomers sourced from QM9 (gdb9.sdf) with verified
                         RDKit 3D CIP flip and non-isomeric SMILES.
  3. chiral_axial      : ChiDeK real 3D axial chirality (optical rotation sign)
                         + guaranteed synthetic o,o'-tetrasubstituted biaryl
                         atropisomer exact P/M (+75/-75 deg) mirror pairs.
  4. qm9_electronic    : QM9 electronic properties (mu [Debye], homo/lumo/gap
                         [eV], alpha [Bohr^3]) with strict scaffold split.
  5. regiosqm          : RegioSQM20 heteroaromatic EAS reactive C-atom selection
                         with deterministic ETKDGv3+MMFF94 3D conformers &
                         strict Murcko scaffold split.
  6. moleculeace       : MoleculeACE activity cliffs across 6 diverse ChEMBL
                         targets respecting official train/test splits with
                         cliff-stratified 10% train->val split and 3D conformers.

CLI Usage:
  python -m quvis_mol.datasets --out-dir data/processed --benchmarks all --seed 42
  python -m quvis_mol.datasets --self-test
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import pickle
import random
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

logger = logging.getLogger("quvis.datasets")

# ---------------------------------------------------------------------------
# Constants & Live-Verified Ungated Data URLs
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"
HARTREE_TO_EV = 27.211386245988

TORSIONNET500_URL = (
    "https://media.githubusercontent.com/media/pfizer-opensource/TorsionNet/"
    "main/data/TorsionNet500_qm_opt_geometries.sdf"
)

QM9_DEEPCHEM_URL = (
    "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/molnet_publish/qm9.zip"
)
QM9_PYG_FALLBACK_URL = "https://data.pyg.org/datasets/qm9_v3.zip"

CHIDEK_REPO_URL = "https://github.com/Meteor-han/ChiDeK.git"
CHIDEK_RAW_BASE = "https://raw.githubusercontent.com/Meteor-han/ChiDeK/main/data"

REGIOSQM20_REPO_URL = "https://github.com/jensengroup/SI_RegioSQM20.git"
REGIOSQM20_SMILES_URL = (
    "https://raw.githubusercontent.com/jensengroup/SI_RegioSQM20/"
    "master/RegioSQM20/compounds.smiles"
)

MOLECULEACE_REPO_URL = "https://github.com/molML/MoleculeACE.git"
MOLECULEACE_RAW_BASE = (
    "https://raw.githubusercontent.com/molML/MoleculeACE/main/"
    "MoleculeACE/Data/benchmark_data"
)

DEFAULT_MOLECULEACE_TARGETS: Tuple[str, ...] = (
    "CHEMBL204_Ki",
    "CHEMBL214_Ki",
    "CHEMBL234_Ki",
    "CHEMBL237_Ki",
    "CHEMBL262_Ki",
    "CHEMBL287_Ki",
)

ALL_MOLECULEACE_TARGETS: Tuple[str, ...] = (
    "CHEMBL1862_Ki",
    "CHEMBL1871_Ki",
    "CHEMBL2034_Ki",
    "CHEMBL204_Ki",
    "CHEMBL2047_EC50",
    "CHEMBL214_Ki",
    "CHEMBL2147_Ki",
    "CHEMBL218_EC50",
    "CHEMBL219_Ki",
    "CHEMBL228_Ki",
    "CHEMBL231_Ki",
    "CHEMBL233_Ki",
    "CHEMBL234_Ki",
    "CHEMBL235_EC50",
    "CHEMBL236_Ki",
    "CHEMBL237_EC50",
    "CHEMBL237_Ki",
    "CHEMBL238_Ki",
    "CHEMBL239_EC50",
    "CHEMBL244_Ki",
    "CHEMBL262_Ki",
    "CHEMBL264_Ki",
    "CHEMBL2835_Ki",
    "CHEMBL287_Ki",
    "CHEMBL2971_Ki",
    "CHEMBL3979_EC50",
    "CHEMBL4005_Ki",
    "CHEMBL4203_Ki",
    "CHEMBL4616_EC50",
    "CHEMBL4792_Ki",
)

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

BENCHMARK_ALIASES: Dict[str, str] = {
    "torsionnet": "conformer_delta_e",
    "torsionnet500": "conformer_delta_e",
    "conformer": "conformer_delta_e",
    "mirror": "chiral_mirror",
    "chiral": "chiral_mirror",
    "axial": "chiral_axial",
    "chidek": "chiral_axial",
    "qm9": "qm9_electronic",
    "regiosqm20": "regiosqm",
    "ace": "moleculeace",
    "seechem": "seechem_3d",
    "spice2": "spice2_conformers",
    "mol_llama_instruct": "chem_instruct",
    "instruct": "chem_instruct",
}


# ---------------------------------------------------------------------------
# Pure-Python Deterministic Hashing, IO, Math & Validation Utilities
# ---------------------------------------------------------------------------


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def deterministic_hash_key(group_id: str, seed: int) -> str:
    """Platform-independent deterministic sort key (never uses salted hash())."""
    return sha256_str(f"seed={seed}|group={group_id}")


def deterministic_int_seed(tag: str, seed: int) -> int:
    """Derive a positive 31-bit deterministic integer seed from tag + seed."""
    digest = hashlib.sha256(f"{seed}:{tag}".encode("utf-8")).digest()
    val = int.from_bytes(digest[:4], "big") & 0x7FFFFFFF
    return val if val > 0 else 1


def deterministic_group_split(
    group_ids: Iterable[str],
    seed: int = 42,
    ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1),
) -> Dict[str, str]:
    """Deterministically assign unique group IDs to train/val/test with zero overlap.

    Guarantees exact split ratios (up to integer rounding) and non-empty val/test
    whenever at least 3 unique groups are provided.
    """
    train_r, val_r, test_r = ratios
    if abs((train_r + val_r + test_r) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")

    unique_groups = sorted(set(group_ids), key=lambda g: deterministic_hash_key(g, seed))
    n = len(unique_groups)
    if n == 0:
        return {}
    if n == 1:
        return {unique_groups[0]: "train"}
    if n == 2:
        return {unique_groups[0]: "train", unique_groups[1]: "test"}

    n_val = max(1, int(round(n * val_r)))
    n_test = max(1, int(round(n * test_r)))
    n_train = n - n_val - n_test
    if n_train < 1:
        n_train = 1
        rem = n - n_train
        n_val = max(1, rem // 2)
        n_test = rem - n_val

    mapping: Dict[str, str] = {}
    for idx, gid in enumerate(unique_groups):
        if idx < n_train:
            mapping[gid] = "train"
        elif idx < n_train + n_val:
            mapping[gid] = "val"
        else:
            mapping[gid] = "test"
    return mapping


def stratified_train_val_split(
    group_to_stratum: Dict[str, Any],
    seed: int = 42,
    val_ratio: float = 0.1,
) -> Dict[str, str]:
    """Carve a stratified val split from training groups deterministically."""
    buckets: Dict[Any, List[str]] = defaultdict(list)
    for gid, stratum in group_to_stratum.items():
        buckets[stratum].append(gid)

    mapping: Dict[str, str] = {}
    for stratum in sorted(buckets.keys(), key=str):
        gids = sorted(
            buckets[stratum],
            key=lambda g: deterministic_hash_key(f"{stratum}:{g}", seed),
        )
        n = len(gids)
        if n <= 1:
            for g in gids:
                mapping[g] = "train"
            continue
        n_val = max(1, int(round(n * val_ratio)))
        if n_val >= n:
            n_val = n - 1
        for idx, g in enumerate(gids):
            mapping[g] = "val" if idx < n_val else "train"
    return mapping


def write_jsonl(path: Path, records: Sequence[Dict[str, Any]]) -> str:
    """Write JSONL deterministically and return its SHA-256 checksum."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=False) + "\n")
    os.replace(tmp_path, path)
    return sha256_file(path)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def download_file(
    url: str,
    dest: Path,
    *,
    min_bytes: int = 32,
    retries: int = 3,
    timeout: int = 120,
    reject_git_lfs_pointer: bool = False,
) -> Path:
    """Atomically download a URL to dest with retry and basic integrity checks."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        if reject_git_lfs_pointer and _is_git_lfs_pointer(dest):
            logger.warning("Cached file %s is a Git LFS pointer; re-downloading.", dest)
            dest.unlink(missing_ok=True)
        else:
            logger.info("Using cached download: %s (%d bytes)", dest, dest.stat().st_size)
            return dest

    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        tmp_path = dest.with_suffix(dest.suffix + f".part.{os.getpid()}")
        try:
            logger.info("Downloading [%d/%d] %s -> %s", attempt, retries, url, dest)
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "QuVis-Mol-DataPipeline/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(
                tmp_path, "wb"
            ) as out_f:
                shutil.copyfileobj(resp, out_f, length=1 << 20)
            size = tmp_path.stat().st_size
            if size < min_bytes:
                raise IOError(f"Downloaded file too small ({size} < {min_bytes} bytes)")
            if reject_git_lfs_pointer and _is_git_lfs_pointer(tmp_path):
                raise IOError(
                    f"URL {url} returned a Git LFS pointer stub instead of raw data."
                )
            os.replace(tmp_path, dest)
            logger.info("Downloaded %s (%d bytes)", dest.name, size)
            return dest
        except Exception as exc:
            last_err = exc
            tmp_path.unlink(missing_ok=True)
            logger.warning("Download attempt %d failed for %s: %s", attempt, url, exc)
            if attempt < retries:
                time.sleep(min(2 ** attempt, 10))
    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_err}")


def _is_git_lfs_pointer(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            head = f.read(128)
        return head.startswith(b"version https://git-lfs.github.com/spec/v1")
    except OSError:
        return False


def git_clone_shallow(repo_url: str, dest: Path, timeout: int = 180) -> bool:
    """Clone a git repository with --depth 1 if not already cached. Returns True on success."""
    if (dest / ".git").exists():
        logger.info("Using cached git repo: %s", dest)
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = dest.parent / f".{dest.name}.clone.{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    try:
        logger.info("Shallow cloning %s -> %s", repo_url, dest)
        res = subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, str(tmp_dir)],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if res.returncode != 0:
            logger.warning("git clone failed (%d): %s", res.returncode, res.stderr.strip())
            shutil.rmtree(tmp_dir, ignore_errors=True)
            return False
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        os.replace(tmp_dir, dest)
        return True
    except Exception as exc:
        logger.warning("git clone error for %s: %s", repo_url, exc)
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return False


# Pure-Python 3D geometry verification helpers (zero third-party dependency)


def _vec_sub(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vec_dot(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vec_cross(
    a: Tuple[float, float, float], b: Tuple[float, float, float]
) -> Tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _vec_norm(a: Tuple[float, float, float]) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def dihedral_deg_from_coords(
    p0: Sequence[float],
    p1: Sequence[float],
    p2: Sequence[float],
    p3: Sequence[float],
) -> float:
    """Compute signed IUPAC dihedral angle in degrees in (-180, 180]."""
    b0 = _vec_sub(p0, p1)
    b1 = _vec_sub(p2, p1)
    b2 = _vec_sub(p3, p2)
    b1_norm = _vec_norm(b1)
    if b1_norm < 1e-12:
        return 0.0
    u1 = (b1[0] / b1_norm, b1[1] / b1_norm, b1[2] / b1_norm)
    # Orthogonal components to b1
    d0 = _vec_dot(b0, u1)
    v = (b0[0] - d0 * u1[0], b0[1] - d0 * u1[1], b0[2] - d0 * u1[2])
    d2 = _vec_dot(b2, u1)
    w = (b2[0] - d2 * u1[0], b2[1] - d2 * u1[1], b2[2] - d2 * u1[2])
    x = _vec_dot(v, w)
    y = _vec_dot(_vec_cross(u1, v), w)
    return math.degrees(math.atan2(y, x))


def pairwise_distance_max_diff(
    coords_a: Sequence[Sequence[float]],
    coords_b: Sequence[Sequence[float]],
) -> float:
    """Maximum absolute difference in pairwise Euclidean distances (exact O(3) check)."""
    n = len(coords_a)
    if n != len(coords_b):
        return float("inf")
    max_diff = 0.0
    for i in range(n):
        ai = coords_a[i]
        bi = coords_b[i]
        for j in range(i + 1, n):
            aj = coords_a[j]
            bj = coords_b[j]
            da = math.sqrt(
                (ai[0] - aj[0]) ** 2 + (ai[1] - aj[1]) ** 2 + (ai[2] - aj[2]) ** 2
            )
            db = math.sqrt(
                (bi[0] - bj[0]) ** 2 + (bi[1] - bj[1]) ** 2 + (bi[2] - bj[2]) ** 2
            )
            diff = abs(da - db)
            if diff > max_diff:
                max_diff = diff
    return max_diff


def min_interatomic_distance(coords: Sequence[Sequence[float]]) -> float:
    n = len(coords)
    if n < 2:
        return float("inf")
    min_d = float("inf")
    for i in range(n):
        ai = coords[i]
        for j in range(i + 1, n):
            aj = coords[j]
            d = math.sqrt(
                (ai[0] - aj[0]) ** 2 + (ai[1] - aj[1]) ** 2 + (ai[2] - aj[2]) ** 2
            )
            if d < min_d:
                min_d = d
    return min_d


def verify_coords_finite(coords: Sequence[Sequence[float]]) -> bool:
    if not coords:
        return False
    for pt in coords:
        if len(pt) != 3:
            return False
        if not (math.isfinite(pt[0]) and math.isfinite(pt[1]) and math.isfinite(pt[2])):
            return False
    return True


def verify_zero_leakage(
    tasks_by_split: Dict[str, List[Dict[str, Any]]],
    molecules: Sequence[Dict[str, Any]],
    benchmark_name: str,
    *,
    forbid_stereo_smiles: bool = False,
) -> Dict[str, Any]:
    """Run strict zero-leakage and schema integrity assertions on a benchmark."""
    mol_by_id = {m["mol_id"]: m for m in molecules}
    if len(mol_by_id) != len(molecules):
        raise AssertionError(f"[{benchmark_name}] Duplicate mol_id detected in molecules!")

    for m in molecules:
        n_atoms = len(m["atoms"])
        if n_atoms == 0 or len(m["atomic_numbers"]) != n_atoms or len(m["coords"]) != n_atoms:
            raise AssertionError(f"[{benchmark_name}] Atom/coord shape mismatch in {m['mol_id']}")
        if not verify_coords_finite(m["coords"]):
            raise AssertionError(f"[{benchmark_name}] Non-finite coordinates in {m['mol_id']}")

    groups_by_split: Dict[str, Set[str]] = {
        s: set() for s in ("train", "val", "test")
    }
    mol_ids_by_split: Dict[str, Set[str]] = {
        s: set() for s in ("train", "val", "test")
    }
    seen_task_ids: Set[str] = set()

    for split in ("train", "val", "test"):
        for t in tasks_by_split.get(split, []):
            tid = t["task_id"]
            if tid in seen_task_ids:
                raise AssertionError(f"[{benchmark_name}] Duplicate task_id: {tid}")
            seen_task_ids.add(tid)
            if t["split"] != split:
                raise AssertionError(
                    f"[{benchmark_name}] Task {tid} has split={t['split']} in {split}"
                )
            groups_by_split[split].add(str(t["group_id"]))
            for mid in t["mol_ids"]:
                if mid not in mol_by_id:
                    raise AssertionError(
                        f"[{benchmark_name}] Task {tid} references missing mol_id {mid}"
                    )
                mol_ids_by_split[split].add(mid)
            if forbid_stereo_smiles:
                if "@" in t.get("prompt_with_smiles", ""):
                    raise AssertionError(
                        f"[{benchmark_name}] Stereo '@' leaked into prompt_with_smiles for {tid}"
                    )
                non_iso_meta = str((t.get("metadata") or {}).get("non_isomeric_smiles", ""))
                if any(ch in non_iso_meta for ch in ("@", "/", "\\")):
                    raise AssertionError(
                        f"[{benchmark_name}] Stereo tag leaked into metadata.non_isomeric_smiles for {tid}: {non_iso_meta}"
                    )

    train_val = len(groups_by_split["train"] & groups_by_split["val"])
    train_test = len(groups_by_split["train"] & groups_by_split["test"])
    val_test = len(groups_by_split["val"] & groups_by_split["test"])

    assert train_val == 0, f"[{benchmark_name}] Group leakage train/val: {train_val}"
    assert train_test == 0, f"[{benchmark_name}] Group leakage train/test: {train_test}"
    assert val_test == 0, f"[{benchmark_name}] Group leakage val/test: {val_test}"

    return {
        "train_val_group_overlap": train_val,
        "train_test_group_overlap": train_test,
        "val_test_group_overlap": val_test,
        "unique_groups": {s: len(groups_by_split[s]) for s in ("train", "val", "test")},
        "unique_mols_referenced": {
            s: len(mol_ids_by_split[s]) for s in ("train", "val", "test")
        },
        "passed": True,
    }


def write_benchmark_bundle(
    out_dir: Path,
    benchmark_name: str,
    molecules: List[Dict[str, Any]],
    tasks_by_split: Dict[str, List[Dict[str, Any]]],
    *,
    forbid_stereo_smiles: bool = False,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Validate, filter to referenced molecules (preserving mirror partners), write JSONL + meta."""
    referenced_ids: Set[str] = set()
    for split in ("train", "val", "test"):
        for t in tasks_by_split.get(split, []):
            for mid in t["mol_ids"]:
                referenced_ids.add(mid)
            partner = t.get("metadata", {}).get("mirror_partner_id")
            if partner:
                referenced_ids.add(partner)

    filtered_mols = [m for m in molecules if m["mol_id"] in referenced_ids]
    overlap_report = verify_zero_leakage(
        tasks_by_split,
        filtered_mols,
        benchmark_name,
        forbid_stereo_smiles=forbid_stereo_smiles,
    )

    bench_dir = out_dir / benchmark_name
    bench_dir.mkdir(parents=True, exist_ok=True)

    checksums: Dict[str, str] = {}
    checksums["molecules.jsonl"] = write_jsonl(bench_dir / "molecules.jsonl", filtered_mols)
    task_counts: Dict[str, int] = {}
    for split in ("train", "val", "test"):
        split_tasks = tasks_by_split.get(split, [])
        fname = f"tasks_{split}.jsonl"
        checksums[fname] = write_jsonl(bench_dir / fname, split_tasks)
        task_counts[split] = len(split_tasks)

    summary: Dict[str, Any] = {
        "benchmark": benchmark_name,
        "schema_version": SCHEMA_VERSION,
        "num_molecules": len(filtered_mols),
        "task_counts": task_counts,
        "total_tasks": sum(task_counts.values()),
        "overlap_checks": overlap_report,
        "checksums_sha256": checksums,
        "extra": extra_meta or {},
    }
    meta_path = bench_dir / "meta.json"
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["checksums_sha256"]["meta.json"] = sha256_file(meta_path)
    logger.info(
        "[%s] Wrote %d molecules and tasks train=%d val=%d test=%d (zero-leakage verified)",
        benchmark_name,
        len(filtered_mols),
        task_counts["train"],
        task_counts["val"],
        task_counts["test"],
    )
    return summary


# ---------------------------------------------------------------------------
# RDKit Helpers (Lazy-imported so CLI/self-test work without RDKit installed)
# ---------------------------------------------------------------------------


def _import_rdkit():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem, rdMolTransforms
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    return Chem, AllChem, rdMolTransforms, MurckoScaffold


def canonical_non_isomeric_smiles(mol: Any) -> str:
    """Return canonical SMILES stripped of all tetrahedral/cis-trans stereo tags."""
    Chem, _, _, _ = _import_rdkit()
    m = Chem.RemoveHs(mol)
    smi = Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
    # Extra safeguard: remove any residual @ markers
    if "@" in smi:
        m2 = Chem.Mol(m)
        Chem.RemoveStereochemistry(m2)
        smi = Chem.MolToSmiles(m2, isomericSmiles=False, canonical=True)
    return smi


def canonical_isomeric_smiles(mol: Any) -> str:
    Chem, _, _, _ = _import_rdkit()
    m = Chem.RemoveHs(mol)
    return Chem.MolToSmiles(m, isomericSmiles=True, canonical=True)


def murcko_scaffold_or_smiles(mol: Any) -> str:
    """Return Murcko scaffold SMILES (non-isomeric) or fallback to canonical SMILES."""
    Chem, _, _, MurckoScaffold = _import_rdkit()
    try:
        m = Chem.RemoveHs(mol)
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
        if scaf:
            return scaf
    except Exception:
        pass
    return canonical_non_isomeric_smiles(mol)


def extract_mol_record(
    mol: Any,
    *,
    mol_id: str,
    benchmark: str,
    group_id: str,
    split: str,
    smiles: str,
    canonical_smi: str,
    isomeric_smi: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Convert an RDKit Mol with a 3D conformer to our canonical JSONL record."""
    conf = mol.GetConformer()
    atoms: List[str] = []
    atomic_numbers: List[int] = []
    coords: List[List[float]] = []
    total_charge = 0
    num_heavy = 0

    for idx in range(mol.GetNumAtoms()):
        atom = mol.GetAtomWithIdx(idx)
        z = int(atom.GetAtomicNum())
        atoms.append(atom.GetSymbol())
        atomic_numbers.append(z)
        total_charge += int(atom.GetFormalCharge())
        if z > 1:
            num_heavy += 1
        pos = conf.GetAtomPosition(idx)
        coords.append([round(float(pos.x), 6), round(float(pos.y), 6), round(float(pos.z), 6)])

    return {
        "mol_id": mol_id,
        "benchmark": benchmark,
        "group_id": group_id,
        "split": split,
        "smiles": smiles,
        "canonical_smiles": canonical_smi,
        "isomeric_smiles": isomeric_smi,
        "atoms": atoms,
        "atomic_numbers": atomic_numbers,
        "coords": coords,
        "formal_charge": total_charge,
        "num_atoms": len(atoms),
        "num_heavy_atoms": num_heavy,
        "metadata": metadata or {},
    }


def embed_3d_deterministic(
    mol_no_h: Any,
    *,
    seed: int = 42,
    optimize: bool = True,
    max_iters: int = 500,
) -> Optional[Any]:
    """Deterministically embed 3D coordinates (ETKDGv3 + MMFF94 w/ UFF fallback).

    Preserves exact heavy-atom indices 0..N_heavy-1 by appending Hs via Chem.AddHs.
    """
    Chem, AllChem, _, _ = _import_rdkit()
    mol_h = Chem.AddHs(mol_no_h)
    rdkit_seed = int(seed & 0x7FFFFFFF) or 1

    def _try_embed(use_random_coords: bool) -> int:
        params = AllChem.ETKDGv3()
        params.randomSeed = rdkit_seed
        params.useRandomCoords = use_random_coords
        params.useSmallRingTorsions = True
        params.numThreads = 1
        return AllChem.EmbedMolecule(mol_h, params)

    status = _try_embed(False)
    if status != 0:
        status = _try_embed(True)
    if status != 0 or mol_h.GetNumConformers() == 0:
        return None

    if optimize:
        try:
            if AllChem.MMFFHasAllMoleculeParams(mol_h):
                AllChem.MMFFOptimizeMolecule(mol_h, maxIters=max_iters)
            else:
                AllChem.UFFOptimizeMolecule(mol_h, maxIters=max_iters)
        except Exception:
            try:
                AllChem.UFFOptimizeMolecule(mol_h, maxIters=max_iters)
            except Exception:
                pass

    # Verify finite coordinates
    conf = mol_h.GetConformer()
    for i in range(mol_h.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        if not (math.isfinite(p.x) and math.isfinite(p.y) and math.isfinite(p.z)):
            return None
    return mol_h


def mirror_mol_z(mol: Any) -> Any:
    """Return an exact z -> -z mirror-image copy of a 3D RDKit Mol and re-assign CIP 3D stereo."""
    Chem, _, _, _ = _import_rdkit()
    from rdkit.Geometry import Point3D

    mirror = Chem.Mol(mol)
    conf = mirror.GetConformer()
    for i in range(mirror.GetNumAtoms()):
        pos = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, Point3D(float(pos.x), float(pos.y), float(-pos.z)))

    for atom in mirror.GetAtoms():
        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        if atom.HasProp("_CIPCode"):
            atom.ClearProp("_CIPCode")
        if atom.HasProp("_ChiralityPossible"):
            atom.ClearProp("_ChiralityPossible")
    Chem.AssignStereochemistryFrom3D(mirror, replaceExistingTags=True)
    return mirror


# ---------------------------------------------------------------------------
# Shared QM9 Downloader / Extractor
# ---------------------------------------------------------------------------


def ensure_qm9_files(cache_dir: Path) -> Tuple[Path, Path]:
    """Download and extract QM9 (gdb9.sdf + gdb9.sdf.csv) into cache_dir/qm9."""
    qm9_dir = cache_dir / "qm9"
    qm9_dir.mkdir(parents=True, exist_ok=True)

    sdf_path = _find_file_recursive(qm9_dir, "gdb9.sdf")
    csv_path = _find_file_recursive(qm9_dir, "gdb9.sdf.csv")
    if sdf_path and csv_path:
        return sdf_path, csv_path

    zip_path = qm9_dir / "qm9.zip"
    try:
        download_file(QM9_DEEPCHEM_URL, zip_path, min_bytes=1_000_000)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(qm9_dir)
    except Exception as exc:
        logger.warning(
            "DeepChem QM9 download failed (%s); attempting PyG mirror %s",
            exc,
            QM9_PYG_FALLBACK_URL,
        )
        pyg_zip = qm9_dir / "qm9_v3.zip"
        download_file(QM9_PYG_FALLBACK_URL, pyg_zip, min_bytes=1_000_000)
        with zipfile.ZipFile(pyg_zip, "r") as zf:
            zf.extractall(qm9_dir)

    sdf_path = _find_file_recursive(qm9_dir, "gdb9.sdf")
    csv_path = _find_file_recursive(qm9_dir, "gdb9.sdf.csv")
    if not sdf_path or not csv_path:
        raise FileNotFoundError(
            f"Expected gdb9.sdf and gdb9.sdf.csv inside {qm9_dir}; "
            f"found files: {[p.name for p in qm9_dir.rglob('*') if p.is_file()][:20]}"
        )
    return sdf_path, csv_path


def _find_file_recursive(root: Path, filename: str) -> Optional[Path]:
    direct = root / filename
    if direct.exists():
        return direct
    for p in root.rglob(filename):
        if p.is_file():
            return p
    return None


# ---------------------------------------------------------------------------
# Benchmark 1: conformer_delta_e (TorsionNet500)
# ---------------------------------------------------------------------------


def _get_prop_ci(mol: Any, candidates: Sequence[str]) -> Optional[str]:
    props = {k.lower(): k for k in mol.GetPropNames()}
    for c in candidates:
        key = props.get(c.lower())
        if key is not None:
            return mol.GetProp(key)
    return None


def build_conformer_delta_e(
    out_dir: Path,
    cache_dir: Path,
    *,
    seed: int = 42,
    min_delta_e: float = 0.25,
    max_pairs_per_fragment: int = 12,
) -> Dict[str, Any]:
    """Build TorsionNet500 identical-SMILES conformer relative energy benchmark."""
    Chem, _, _, _ = _import_rdkit()
    sdf_path = cache_dir / "torsionnet500" / "TorsionNet500_qm_opt_geometries.sdf"
    download_file(
        TORSIONNET500_URL,
        sdf_path,
        min_bytes=1_000_000,
        reject_git_lfs_pointer=True,
    )

    logger.info("[conformer_delta_e] Parsing %s ...", sdf_path)
    supplier = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=True)

    # Group conformers by (canonical_non_iso -> split group_id, canonical_iso -> exact pair group)
    conformers_by_iso: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    skipped = 0
    for idx, mol in enumerate(supplier):
        if mol is None or mol.GetNumConformers() == 0:
            skipped += 1
            continue
        e_str = _get_prop_ci(mol, ("Energy", "QM_Energy", "DFT_Energy", "energy_kcal"))
        if e_str is None:
            skipped += 1
            continue
        try:
            energy_kcal = float(e_str.strip())
        except ValueError:
            skipped += 1
            continue
        if not math.isfinite(energy_kcal):
            skipped += 1
            continue

        t_angle_str = _get_prop_ci(mol, ("TORSION_ANGLE", "torsion_angle"))
        torsion_angle = None
        if t_angle_str is not None:
            try:
                torsion_angle = float(t_angle_str.strip())
            except ValueError:
                torsion_angle = None
        torsion_atoms = _get_prop_ci(mol, ("TORSION_ATOMS_FRAGMENT", "torsion_atoms"))
        mol_name = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else f"conf_{idx:05d}"

        non_iso = canonical_non_isomeric_smiles(mol)
        iso = canonical_isomeric_smiles(mol)
        conformers_by_iso[iso].append(
            {
                "sdf_idx": idx,
                "mol_name": mol_name,
                "mol": mol,
                "energy_kcal": energy_kcal,
                "torsion_angle": torsion_angle,
                "torsion_atoms": torsion_atoms,
                "group_id": non_iso,
                "canonical_smiles": non_iso,
                "isomeric_smiles": iso,
            }
        )

    all_groups = [entries[0]["group_id"] for entries in conformers_by_iso.values() if len(entries) >= 2]
    split_map = deterministic_group_split(all_groups, seed=seed, ratios=(0.8, 0.1, 0.1))

    molecules: List[Dict[str, Any]] = []
    tasks_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    rng = random.Random(deterministic_int_seed("conformer_delta_e_pairs", seed))

    label_counts = {0: 0, 1: 0}
    fragments_used = 0
    for iso_smi in sorted(conformers_by_iso.keys()):
        entries = conformers_by_iso[iso_smi]
        if len(entries) < 2:
            continue
        group_id = entries[0]["group_id"]
        split = split_map[group_id]
        frag_hash = sha256_str(iso_smi)[:10]

        # Register molecules for this fragment
        entry_records: List[Tuple[str, Dict[str, Any]]] = []
        for c_idx, entry in enumerate(entries):
            mol_id = f"conformer_delta_e__{frag_hash}__c{c_idx:03d}"
            rec = extract_mol_record(
                entry["mol"],
                mol_id=mol_id,
                benchmark="conformer_delta_e",
                group_id=group_id,
                split=split,
                smiles=iso_smi,
                canonical_smi=entry["canonical_smiles"],
                isomeric_smi=iso_smi,
                metadata={
                    "sdf_idx": entry["sdf_idx"],
                    "mol_name": entry["mol_name"],
                    "energy_kcal": entry["energy_kcal"],
                    "torsion_angle": entry["torsion_angle"],
                    "torsion_atoms": entry["torsion_atoms"],
                },
            )
            molecules.append(rec)
            entry_records.append((mol_id, entry))

        # Enumerate all pairs with |Delta E| >= min_delta_e
        valid_pairs: List[Tuple[int, int, float]] = []
        n_c = len(entry_records)
        for i in range(n_c):
            ei = entry_records[i][1]["energy_kcal"]
            for j in range(i + 1, n_c):
                ej = entry_records[j][1]["energy_kcal"]
                diff = abs(ei - ej)
                if diff >= min_delta_e:
                    valid_pairs.append((i, j, diff))

        if not valid_pairs:
            continue
        fragments_used += 1

        # Deterministic shuffle then select up to max_pairs_per_fragment
        rng.shuffle(valid_pairs)
        selected = valid_pairs[:max_pairs_per_fragment]

        # Enforce balanced A/B randomization per fragment
        flip_flags = [k % 2 for k in range(len(selected))]
        rng.shuffle(flip_flags)

        for p_idx, ((i, j, _), want_b_lower) in enumerate(zip(selected, flip_flags)):
            mid_i, ent_i = entry_records[i]
            mid_j, ent_j = entry_records[j]
            # Order so low_ent has strictly lower energy
            if ent_i["energy_kcal"] < ent_j["energy_kcal"]:
                low_mid, low_ent = mid_i, ent_i
                high_mid, high_ent = mid_j, ent_j
            else:
                low_mid, low_ent = mid_j, ent_j
                high_mid, high_ent = mid_i, ent_i

            if want_b_lower == 0:
                mid_a, ent_a = low_mid, low_ent
                mid_b, ent_b = high_mid, high_ent
                target_val, target_txt = 0, "A"
            else:
                mid_a, ent_a = high_mid, high_ent
                mid_b, ent_b = low_mid, low_ent
                target_val, target_txt = 1, "B"

            delta_e = float(ent_a["energy_kcal"] - ent_b["energy_kcal"])
            label_counts[target_val] += 1

            task_id = f"conformer_delta_e__{frag_hash}__p{p_idx:03d}"
            tasks_by_split[split].append(
                {
                    "task_id": task_id,
                    "benchmark": "conformer_delta_e",
                    "split": split,
                    "group_id": group_id,
                    "task_type": "binary_pair",
                    "mol_ids": [mid_a, mid_b],
                    "prompt_with_smiles": (
                        f"Two 3D conformers (A and B) share the exact same molecular graph "
                        f"(SMILES: {iso_smi}). Based on their 3D quantum geometries, which "
                        f"conformer has the lower DFT conformational energy? "
                        f"Answer with a single letter: A or B."
                    ),
                    "prompt_blind": (
                        "Two 3D conformers (A and B) of the same molecule are provided via "
                        "their 3D molecular embeddings. Based solely on their 3D quantum "
                        "geometries, which conformer has the lower DFT conformational energy? "
                        "Answer with a single letter: A or B."
                    ),
                    "target_value": target_val,
                    "target_text": target_txt,
                    "metadata": {
                        "smiles": iso_smi,
                        "fragment_hash": frag_hash,
                        "mol_name_a": ent_a["mol_name"],
                        "mol_name_b": ent_b["mol_name"],
                        "energy_a_kcal": ent_a["energy_kcal"],
                        "energy_b_kcal": ent_b["energy_kcal"],
                        "pair_delta_e_kcal": round(delta_e, 6),
                        "abs_delta_e_kcal": round(abs(delta_e), 6),
                        "torsion_angle_a": ent_a["torsion_angle"],
                        "torsion_angle_b": ent_b["torsion_angle"],
                        "torsion_atoms": ent_a["torsion_atoms"],
                    },
                }
            )

    return write_benchmark_bundle(
        out_dir,
        "conformer_delta_e",
        molecules,
        tasks_by_split,
        extra_meta={
            "source_url": TORSIONNET500_URL,
            "min_delta_e_kcal": min_delta_e,
            "max_pairs_per_fragment": max_pairs_per_fragment,
            "fragments_used": fragments_used,
            "skipped_sdf_entries": skipped,
            "label_balance": {"A": label_counts[0], "B": label_counts[1]},
        },
    )


# ---------------------------------------------------------------------------
# Benchmark 2: chiral_mirror (Exact z -> -z Mirror Pairs from QM9)
# ---------------------------------------------------------------------------


def build_chiral_mirror(
    out_dir: Path,
    cache_dir: Path,
    *,
    seed: int = 42,
    max_chiral_pairs: int = 2000,
) -> Dict[str, Any]:
    """Build exact mirror-image (R)/(S) single-stereocenter enantiomers from QM9."""
    Chem, _, _, _ = _import_rdkit()
    sdf_path, _ = ensure_qm9_files(cache_dir)

    logger.info("[chiral_mirror] Scanning %s for single-stereocenter chiral molecules ...", sdf_path)
    supplier = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=True)

    # First pass: collect single-stereocenter molecules keyed by non-isomeric SMILES
    # so we deduplicate 2D graphs and sample deterministically across all QM9 sizes.
    raw_candidates: Dict[str, Tuple[int, str, Any, int, str]] = {}
    scanned = 0
    for idx, mol in enumerate(supplier):
        scanned += 1
        if scanned % 10000 == 0:
            logger.info("[chiral_mirror] Scanned %d QM9 mols (%d single-chiral candidates)...", scanned, len(raw_candidates))
        if mol is None or mol.GetNumConformers() == 0:
            continue
        try:
            Chem.AssignStereochemistryFrom3D(mol, replaceExistingTags=True)
            # Fast legacy pre-filter before expensive exact CIP assignment (~10x faster)
            centers_fast = Chem.FindMolChiralCenters(
                mol, includeUnassigned=True, useLegacyImplementation=True
            )
            if len(centers_fast) != 1:
                continue
            centers_all = Chem.FindMolChiralCenters(
                mol, includeUnassigned=True, useLegacyImplementation=False
            )
            if len(centers_all) != 1:
                continue
            center_idx, cip = centers_all[0]
            if cip not in ("R", "S"):
                continue

            # Deduplicate by non-isomeric canonical SMILES so train/test have zero 2D graph overlap
            non_iso = canonical_non_isomeric_smiles(mol)
            if "@" in non_iso or non_iso in raw_candidates:
                continue

            qm9_name = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else f"gdb_{idx}"
            raw_candidates[non_iso] = (idx, qm9_name, mol, center_idx, cip)
            if len(raw_candidates) >= max(max_chiral_pairs * 4, 4000):
                break
        except Exception:
            continue

    # Second pass: verify exact z -> -z mirror CIP flip in deterministic hash order up to max_chiral_pairs
    ordered_keys = sorted(
        raw_candidates.keys(), key=lambda smi: deterministic_hash_key(smi, seed)
    )
    candidates: Dict[str, Tuple[int, str, Any, Any, int, str, str]] = {}
    for non_iso in ordered_keys:
        if len(candidates) >= max_chiral_pairs:
            break
        idx, qm9_name, mol, center_idx, cip = raw_candidates[non_iso]
        try:
            mirror = mirror_mol_z(mol)
            m_centers = Chem.FindMolChiralCenters(
                mirror, includeUnassigned=False, useLegacyImplementation=False
            )
            if len(m_centers) != 1:
                continue
            m_idx, m_cip = m_centers[0]
            if m_idx != center_idx or m_cip not in ("R", "S") or m_cip == cip:
                continue
            candidates[non_iso] = (idx, qm9_name, mol, mirror, center_idx, cip, m_cip)
        except Exception:
            continue

    selected_keys = list(candidates.keys())
    logger.info(
        "[chiral_mirror] Selected %d verified mirror pairs (from %d single-stereocenter QM9 parents / %d scanned)",
        len(selected_keys),
        len(raw_candidates),
        scanned,
    )

    split_map = deterministic_group_split(selected_keys, seed=seed, ratios=(0.8, 0.1, 0.1))

    molecules: List[Dict[str, Any]] = []
    tasks_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    max_isometry_err = 0.0

    for non_iso in selected_keys:
        sdf_idx, qm9_name, mol_orig, mol_mir, center_idx, cip_orig, cip_mir = candidates[non_iso]
        split = split_map[non_iso]
        parent_hash = sha256_str(non_iso)[:10]

        mol_id_orig = f"chiral_mirror__{parent_hash}__{cip_orig}"
        mol_id_mir = f"chiral_mirror__{parent_hash}__{cip_mir}"
        task_id_orig = f"task__{mol_id_orig}"
        task_id_mir = f"task__{mol_id_mir}"

        iso_orig = canonical_isomeric_smiles(mol_orig)
        iso_mir = canonical_isomeric_smiles(mol_mir)

        rec_orig = extract_mol_record(
            mol_orig,
            mol_id=mol_id_orig,
            benchmark="chiral_mirror",
            group_id=non_iso,
            split=split,
            smiles=non_iso,  # strictly non-isomeric!
            canonical_smi=non_iso,
            isomeric_smi=iso_orig,
            metadata={
                "qm9_id": qm9_name,
                "qm9_sdf_idx": sdf_idx,
                "cip_label": cip_orig,
                "chiral_atom_idx": int(center_idx),
                "is_reflected": False,
                "mirror_partner_id": mol_id_mir,
            },
        )
        rec_mir = extract_mol_record(
            mol_mir,
            mol_id=mol_id_mir,
            benchmark="chiral_mirror",
            group_id=non_iso,
            split=split,
            smiles=non_iso,  # strictly non-isomeric!
            canonical_smi=non_iso,
            isomeric_smi=iso_mir,
            metadata={
                "qm9_id": qm9_name,
                "qm9_sdf_idx": sdf_idx,
                "cip_label": cip_mir,
                "chiral_atom_idx": int(center_idx),
                "is_reflected": True,
                "mirror_partner_id": mol_id_orig,
            },
        )

        # Verify exact E(3) distance preservation between mirror pair
        iso_err = pairwise_distance_max_diff(rec_orig["coords"], rec_mir["coords"])
        if iso_err > 1e-4:
            raise AssertionError(f"Mirror pair {parent_hash} broke E(3) isometry: {iso_err}")
        if iso_err > max_isometry_err:
            max_isometry_err = iso_err

        molecules.extend([rec_orig, rec_mir])

        for mol_id, task_id, partner_mol_id, partner_task_id, cip, is_refl, iso_smi in (
            (mol_id_orig, task_id_orig, mol_id_mir, task_id_mir, cip_orig, False, iso_orig),
            (mol_id_mir, task_id_mir, mol_id_orig, task_id_orig, cip_mir, True, iso_mir),
        ):
            target_val = 0 if cip == "R" else 1
            tasks_by_split[split].append(
                {
                    "task_id": task_id,
                    "benchmark": "chiral_mirror",
                    "split": split,
                    "group_id": non_iso,
                    "task_type": "binary_cls",
                    "mol_ids": [mol_id],
                    "prompt_with_smiles": (
                        f"Determine the absolute 3D stereochemical configuration (CIP label R or S) "
                        f"at the single tetrahedral stereocenter of this molecule "
                        f"(non-isomeric 2D SMILES: {non_iso}). Answer with a single letter: R or S."
                    ),
                    "prompt_blind": (
                        "Determine the absolute 3D stereochemical configuration (CIP label R or S) "
                        "at the single tetrahedral stereocenter of the molecule encoded by its "
                        "3D molecular embeddings. Answer with a single letter: R or S."
                    ),
                    "target_value": target_val,
                    "target_text": cip,
                    "metadata": {
                        "non_isomeric_smiles": non_iso,
                        "isomeric_smiles": iso_smi,
                        "cip_label": cip,
                        "chiral_atom_idx": int(center_idx),
                        "is_reflected": is_refl,
                        "mirror_partner_id": partner_mol_id,
                        "mirror_partner_task_id": partner_task_id,
                        "qm9_id": qm9_name,
                    },
                }
            )

    return write_benchmark_bundle(
        out_dir,
        "chiral_mirror",
        molecules,
        tasks_by_split,
        forbid_stereo_smiles=True,
        extra_meta={
            "source_url": QM9_DEEPCHEM_URL,
            "num_verified_parent_pairs": len(selected_keys),
            "total_qm9_candidates_found": len(raw_candidates),
            "max_mirror_distance_error_angstrom": max_isometry_err,
            "class_mapping": {"R": 0, "S": 1},
        },
    )


# ---------------------------------------------------------------------------
# Benchmark 3: chiral_axial (ChiDeK Axial Chirality + Biaryl Atropisomer Pairs)
# ---------------------------------------------------------------------------


def _ensure_chidek_data(cache_dir: Path) -> Path:
    """Clone ChiDeK repo or fetch key data files directly."""
    repo_dir = cache_dir / "ChiDeK"
    data_dir = repo_dir / "data"
    if git_clone_shallow(CHIDEK_REPO_URL, repo_dir) and data_dir.exists():
        return data_dir

    data_dir.mkdir(parents=True, exist_ok=True)
    for fname in (
        "axial_650.xlsx",
        "hct_ecd_axial.pkl",
        "optical_rotation_589nm.csv",
        "ecd_axial_index_split.pkl",
    ):
        try:
            download_file(f"{CHIDEK_RAW_BASE}/{fname}", data_dir / fname, min_bytes=64)
        except Exception as exc:
            logger.warning("[chiral_axial] Could not download ChiDeK/%s: %s", fname, exc)
    return data_dir


def _load_chidek_axial_records(
    data_dir: Path,
    seed: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Defensively parse ChiDeK real 3D axial chirality (optical rotation sign)."""
    Chem, _, _, _ = _import_rdkit()
    molecules: List[Dict[str, Any]] = []
    tasks_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    stats: Dict[str, Any] = {"chidek_status": "not_loaded", "chidek_count": 0}

    pkl_path = data_dir / "hct_ecd_axial.pkl"
    or_path = data_dir / "optical_rotation_589nm.csv"
    xlsx_path = data_dir / "axial_650.xlsx"

    # Load optional axial_650.xlsx metadata defensively
    chiral_type_by_id: Dict[int, str] = {}
    axis_label_by_id: Dict[int, Any] = {}
    if xlsx_path.exists():
        try:
            import pandas as pd

            df_xl = pd.read_excel(xlsx_path)
            cols_lower = {str(c).strip().lower(): c for c in df_xl.columns}
            ct_col = cols_lower.get("chiral_type")
            lbl_col = cols_lower.get("label")
            for row_idx in range(len(df_xl)):
                if ct_col is not None:
                    chiral_type_by_id[row_idx] = str(df_xl[ct_col].iloc[row_idx])
                if lbl_col is not None:
                    axis_label_by_id[row_idx] = str(df_xl[lbl_col].iloc[row_idx])
            stats["axial_650_columns"] = [str(c) for c in df_xl.columns]
            stats["axial_650_rows"] = len(df_xl)
        except Exception as exc:
            logger.warning("[chiral_axial] Could not parse axial_650.xlsx (%s); continuing.", exc)
            stats["axial_650_warning"] = str(exc)

    # Primary path: hct_ecd_axial.pkl + optical_rotation_589nm.csv (real 3D axial geometries)
    if pkl_path.exists() and or_path.exists():
        try:
            id2or: Dict[int, float] = {}
            with open(or_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    try:
                        k = int(row["id"])
                        v = float(row["OR_589nm"])
                        if math.isfinite(v) and abs(v) > 1e-9:
                            id2or[k] = v
                    except Exception:
                        continue

            df_or_list: Any = None
            try:
                import pandas as pd

                df_or_list = pd.read_pickle(pkl_path)
            except Exception:
                with open(pkl_path, "rb") as f:
                    df_or_list = pickle.load(f)

            rows: List[Tuple[int, Any]]
            if hasattr(df_or_list, "iterrows"):
                rows = [(i, r) for i, (_, r) in enumerate(df_or_list.iterrows())]
            else:
                rows = list(enumerate(df_or_list))

            parsed_entries: List[Dict[str, Any]] = []
            seen_chidek_pairs: Set[Tuple[int, bool]] = set()
            for row_idx, row in rows:
                try:
                    raw_id = str(row["id"])
                    suffix = raw_id.split("_")[-1]
                    is_neg = "-" in suffix
                    parent_num = abs(int(suffix))
                    if parent_num not in id2or or (parent_num, is_neg) in seen_chidek_pairs:
                        continue
                    mol = row["rdkit_mol"]
                    if mol is None or mol.GetNumConformers() == 0:
                        continue
                    # Ensure explicit Hs with 3D coordinates for quantum encoders
                    if any(a.GetNumImplicitHs() > 0 for a in mol.GetAtoms()):
                        mol = Chem.AddHs(mol, addCoords=True)
                    base_or = id2or[parent_num]
                    signed_or = -base_or if is_neg else base_or
                    label_int = 1 if signed_or > 0 else 0
                    or_sign = "+" if signed_or > 0 else "-"
                    non_iso = canonical_non_isomeric_smiles(mol)
                    iso = canonical_isomeric_smiles(mol)
                    seen_chidek_pairs.add((parent_num, is_neg))
                    parsed_entries.append(
                        {
                            "row_idx": row_idx,
                            "raw_id": raw_id,
                            "parent_num": parent_num,
                            "is_neg": is_neg,
                            "mol": mol,
                            "signed_or": signed_or,
                            "label_int": label_int,
                            "label_txt": or_sign,
                            "or_sign": or_sign,
                            "non_iso": non_iso,
                            "iso": iso,
                            "group_id": f"chidek_parent_{parent_num}",
                            "chiral_type": chiral_type_by_id.get(parent_num, "axial"),
                            "axis_label": axis_label_by_id.get(parent_num),
                        }
                    )
                except Exception:
                    continue

            if parsed_entries:
                # Strict parent-grouped 80/10/10 split so mirror enantiomers never cross splits
                parent_groups = [e["group_id"] for e in parsed_entries]
                split_map = deterministic_group_split(parent_groups, seed=seed, ratios=(0.8, 0.1, 0.1))

                # Index partner IDs by (parent_num, is_neg)
                by_parent: Dict[int, Dict[bool, str]] = defaultdict(dict)
                for e in parsed_entries:
                    sign_tag = "neg" if e["is_neg"] else "pos"
                    e["mol_id"] = f"chiral_axial__chidek_{e['parent_num']:04d}__{sign_tag}"
                    e["task_id"] = f"task__{e['mol_id']}"
                    by_parent[e["parent_num"]][e["is_neg"]] = e["mol_id"]

                for e in parsed_entries:
                    split = split_map[e["group_id"]]
                    partner_mol_id = by_parent[e["parent_num"]].get(not e["is_neg"])
                    partner_task_id = f"task__{partner_mol_id}" if partner_mol_id else None
                    rec = extract_mol_record(
                        e["mol"],
                        mol_id=e["mol_id"],
                        benchmark="chiral_axial",
                        group_id=e["group_id"],
                        split=split,
                        smiles=e["non_iso"],
                        canonical_smi=e["non_iso"],
                        isomeric_smi=e["iso"],
                        metadata={
                            "subset": "chidek_optical",
                            "raw_id": e["raw_id"],
                            "parent_num": e["parent_num"],
                            "is_mirror_enantiomer": e["is_neg"],
                            "optical_rotation_589nm": e["signed_or"],
                            "optical_rotation_sign": e["or_sign"],
                            "chiral_type": e["chiral_type"],
                            "axis_label": e["axis_label"],
                            "mirror_partner_id": partner_mol_id,
                        },
                    )
                    molecules.append(rec)
                    tasks_by_split[split].append(
                        {
                            "task_id": e["task_id"],
                            "benchmark": "chiral_axial",
                            "split": split,
                            "group_id": e["group_id"],
                            "task_type": "binary_cls",
                            "mol_ids": [e["mol_id"]],
                            "prompt_with_smiles": (
                                f"Predict the optical rotation sign at 589 nm (- for negative / "
                                f"levorotatory, + for positive / dextrorotatory) of this axially "
                                f"chiral molecule (non-isomeric 2D SMILES: {e['non_iso']}). "
                                f"Answer with a single symbol: + or -."
                            ),
                            "prompt_blind": (
                                "Predict the optical rotation sign at 589 nm (- for negative / "
                                "levorotatory, + for positive / dextrorotatory) of the axially "
                                "chiral molecule encoded by its 3D molecular embeddings. "
                                "Answer with a single symbol: + or -."
                            ),
                            "target_value": e["label_int"],
                            "target_text": e["label_txt"],
                            "metadata": {
                                "subset": "chidek_optical",
                                "optical_rotation_589nm": e["signed_or"],
                                "optical_rotation_sign": e["or_sign"],
                                "chiral_type": e["chiral_type"],
                                "axis_label": e["axis_label"],
                                "non_isomeric_smiles": e["non_iso"],
                                "mirror_partner_id": partner_mol_id,
                                "mirror_partner_task_id": partner_task_id,
                            },
                        }
                    )
                stats["chidek_status"] = "ok_hct_ecd_axial"
                stats["chidek_count"] = len(parsed_entries)
                return molecules, tasks_by_split, stats
        except Exception as exc:
            logger.warning(
                "[chiral_axial] Failed parsing ChiDeK hct_ecd_axial.pkl (%s); "
                "falling back to biaryl atropisomer mirror suite.",
                exc,
            )
            stats["chidek_status"] = f"fallback:{type(exc).__name__}"
            stats["chidek_error"] = str(exc)

    return molecules, tasks_by_split, stats


def _find_biaryl_axis_and_priority_orthos(mol: Any) -> Optional[Tuple[int, int, int, int]]:
    """Find the unique biaryl C(ar)-C(ar) bond and canonical higher-priority ortho carbons.

    Returns (a1, c_ax1, c_ax2, a4) such that dihedral(a1 - c_ax1 - c_ax2 - a4) is
    unambiguously defined purely by atomic priority on each ring and invariant under
    head-to-tail ring swap.
    """
    Chem, _, _, _ = _import_rdkit()
    axis_bonds = []
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
            continue
        a = bond.GetBeginAtom()
        b = bond.GetEndAtom()
        if (
            a.GetAtomicNum() == 6
            and b.GetAtomicNum() == 6
            and a.GetIsAromatic()
            and b.GetIsAromatic()
            and a.IsInRing()
            and b.IsInRing()
        ):
            axis_bonds.append((a.GetIdx(), b.GetIdx()))

    if len(axis_bonds) != 1:
        return None
    c1_idx, c2_idx = axis_bonds[0]

    def _ortho_priority(ring_c_idx: int, other_c_idx: int) -> Optional[int]:
        c_atom = mol.GetAtomWithIdx(ring_c_idx)
        orthos = [
            nb.GetIdx()
            for nb in c_atom.GetNeighbors()
            if nb.GetIdx() != other_c_idx and nb.IsInRing() and nb.GetIsAromatic()
        ]
        if len(orthos) != 2:
            return None

        def _substituent_rank(ortho_idx: int) -> Tuple[int, int, int]:
            o_atom = mol.GetAtomWithIdx(ortho_idx)
            ext = [nb for nb in o_atom.GetNeighbors() if not nb.IsInRing()]
            if not ext:
                return (1, 0, 0)
            s = ext[0]
            # First-shell atomic number, sum of neighbor atomic numbers, degree
            nb_z_sum = sum(n.GetAtomicNum() for n in s.GetNeighbors() if n.GetIdx() != ortho_idx)
            return (int(s.GetAtomicNum()), int(nb_z_sum), int(s.GetDegree()))

        r0 = _substituent_rank(orthos[0])
        r1 = _substituent_rank(orthos[1])
        if r0 == r1:
            return None  # Achiral symmetric ring -> reject!
        return orthos[0] if r0 > r1 else orthos[1]

    a1 = _ortho_priority(c1_idx, c2_idx)
    a4 = _ortho_priority(c2_idx, c1_idx)
    if a1 is None or a4 is None:
        return None
    return (a1, c1_idx, c2_idx, a4)


def _generate_biaryl_atropisomer_smiles(max_scaffolds: int, seed: int) -> List[str]:
    """Generate chemically diverse o,o'-tetrasubstituted biaryls with ZERO tetrahedral centers."""
    # Substituents ordered strictly by distinct first-atom priority (Br > Cl > F > O > N > C)
    # so every (hi, lo) pair on a ring breaks symmetry unambiguously.
    ortho_groups: List[Tuple[int, str]] = [
        (35, "Br"),
        (17, "Cl"),
        (9, "F"),
        (8, "OC"),
        (8, "O"),
        (7, "NC"),
        (7, "N"),
        (6, "C(F)(F)F"),
        (6, "C#N"),
        (6, "C"),
    ]
    para_groups: List[str] = ["", "C", "F", "Cl", "OC", "C#N"]

    # Build strictly priority-ordered ortho pairs (a > b with different first-atom Z)
    ortho_pairs: List[Tuple[str, str]] = []
    for i in range(len(ortho_groups)):
        for j in range(i + 1, len(ortho_groups)):
            if ortho_groups[i][0] > ortho_groups[j][0]:
                ortho_pairs.append((ortho_groups[i][1], ortho_groups[j][1]))

    raw_smiles: List[str] = []
    for x, y in ortho_pairs:
        for a, b in ortho_pairs:
            for p1 in para_groups:
                for p2 in para_groups:
                    p1_s = f"({p1})" if p1 else ""
                    p2_s = f"({p2})" if p2 else ""
                    smi = f"c1{p1_s}cc({x})c(-c2c({a})cc{p2_s}cc2({b}))c({y})c1"
                    raw_smiles.append(smi)

    # Deterministic shuffle and cap well above max_scaffolds to allow canonical dedup
    rng = random.Random(deterministic_int_seed("biaryl_enum", seed))
    rng.shuffle(raw_smiles)
    return raw_smiles[: max_scaffolds * 4]


def _build_biaryl_atropisomer_pairs(
    seed: int,
    max_pairs: int = 250,
) -> Tuple[List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Build exact +75/-75 deg P/M mirror-pair biaryl atropisomers (0 tetrahedral centers!)."""
    Chem, AllChem, rdMolTransforms, _ = _import_rdkit()
    raw_candidates = _generate_biaryl_atropisomer_smiles(max_pairs, seed=seed)

    built_parents: List[Dict[str, Any]] = []
    seen_canonical: Set[str] = set()
    max_isometry_err = 0.0

    for idx, smi in enumerate(raw_candidates):
        if len(built_parents) >= max_pairs:
            break
        mol_no_h = Chem.MolFromSmiles(smi)
        if mol_no_h is None:
            continue
        # Require ZERO tetrahedral chiral centers
        if len(Chem.FindMolChiralCenters(mol_no_h, includeUnassigned=True)) != 0:
            continue
        non_iso = canonical_non_isomeric_smiles(mol_no_h)
        if "@" in non_iso or non_iso in seen_canonical:
            continue

        mol_h = embed_3d_deterministic(
            mol_no_h, seed=deterministic_int_seed(f"biaryl:{non_iso}", seed), optimize=False
        )
        if mol_h is None:
            continue

        axis_quad = _find_biaryl_axis_and_priority_orthos(mol_h)
        if axis_quad is None:
            continue
        a1, c1, c2, a4 = axis_quad

        # Set exact +75 deg P-helix dihedral, then gently optimize with torsion constraint
        conf = mol_h.GetConformer()
        rdMolTransforms.SetDihedralDeg(conf, a1, c1, c2, a4, 75.0)
        try:
            if AllChem.MMFFHasAllMoleculeParams(mol_h):
                mp = AllChem.MMFFGetMoleculeProperties(mol_h)
                ff = AllChem.MMFFGetMoleculeForceField(mol_h, mp)
                if ff is not None:
                    ff.MMFFAddTorsionConstraint(a1, c1, c2, a4, False, 65.0, 85.0, 100.0)
                    ff.Minimize(maxIts=300)
            else:
                ff = AllChem.UFFGetMoleculeForceField(mol_h)
                if ff is not None:
                    ff.UFFAddTorsionConstraint(a1, c1, c2, a4, False, 65.0, 85.0, 100.0)
                    ff.Minimize(maxIts=300)
        except Exception:
            pass

        phi_p = float(rdMolTransforms.GetDihedralDeg(mol_h.GetConformer(), a1, c1, c2, a4))
        if not (50.0 <= phi_p <= 130.0):
            # Force exact 75 deg if optimizer drifted
            rdMolTransforms.SetDihedralDeg(mol_h.GetConformer(), a1, c1, c2, a4, 75.0)
            phi_p = float(rdMolTransforms.GetDihedralDeg(mol_h.GetConformer(), a1, c1, c2, a4))
        if not (50.0 <= phi_p <= 130.0):
            continue

        # Double-check still zero tetrahedral chiral centers after 3D assignment
        Chem.AssignStereochemistryFrom3D(mol_h, replaceExistingTags=True)
        if len(Chem.FindMolChiralCenters(mol_h, includeUnassigned=True)) != 0:
            continue

        # Reject pathological atomic clashes before accepting parent
        conf_p = mol_h.GetConformer()
        pts_p = [
            [float(conf_p.GetAtomPosition(i).x), float(conf_p.GetAtomPosition(i).y), float(conf_p.GetAtomPosition(i).z)]
            for i in range(mol_h.GetNumAtoms())
        ]
        if min_interatomic_distance(pts_p) < 0.70:
            continue

        # Exact z -> -z mirror reflection gives M-helix (-phi_p) with identical E(3) distances
        mol_m = mirror_mol_z(mol_h)
        phi_m = float(rdMolTransforms.GetDihedralDeg(mol_m.GetConformer(), a1, c1, c2, a4))
        if abs(phi_p + phi_m) > 1e-2 or not (-130.0 <= phi_m <= -50.0):
            continue

        seen_canonical.add(non_iso)
        built_parents.append(
            {
                "non_iso": non_iso,
                "mol_p": mol_h,
                "mol_m": mol_m,
                "phi_p": phi_p,
                "phi_m": phi_m,
                "axis_quad": [int(a1), int(c1), int(c2), int(a4)],
            }
        )

    split_map = deterministic_group_split(
        [f"biaryl::{p['non_iso']}" for p in built_parents],
        seed=seed,
        ratios=(0.8, 0.1, 0.1),
    )

    molecules: List[Dict[str, Any]] = []
    tasks_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}

    for p in built_parents:
        non_iso = p["non_iso"]
        group_id = f"biaryl::{non_iso}"
        split = split_map[group_id]
        h_id = sha256_str(non_iso)[:10]

        mid_p = f"chiral_axial__biaryl_{h_id}__P"
        mid_m = f"chiral_axial__biaryl_{h_id}__M"
        tid_p = f"task__{mid_p}"
        tid_m = f"task__{mid_m}"

        rec_p = extract_mol_record(
            p["mol_p"],
            mol_id=mid_p,
            benchmark="chiral_axial",
            group_id=group_id,
            split=split,
            smiles=non_iso,
            canonical_smi=non_iso,
            isomeric_smi=non_iso,
            metadata={
                "subset": "biaryl_atropisomer",
                "axial_label": "P",
                "dihedral_deg": round(p["phi_p"], 4),
                "axis_quad_indices": p["axis_quad"],
                "num_tetrahedral_centers": 0,
                "is_reflected": False,
                "mirror_partner_id": mid_m,
            },
        )
        rec_m = extract_mol_record(
            p["mol_m"],
            mol_id=mid_m,
            benchmark="chiral_axial",
            group_id=group_id,
            split=split,
            smiles=non_iso,
            canonical_smi=non_iso,
            isomeric_smi=non_iso,
            metadata={
                "subset": "biaryl_atropisomer",
                "axial_label": "M",
                "dihedral_deg": round(p["phi_m"], 4),
                "axis_quad_indices": p["axis_quad"],
                "num_tetrahedral_centers": 0,
                "is_reflected": True,
                "mirror_partner_id": mid_p,
            },
        )

        # Verify exact E(3) distance preservation
        iso_err = pairwise_distance_max_diff(rec_p["coords"], rec_m["coords"])
        if iso_err > 1e-4:
            raise AssertionError(f"Biaryl mirror {h_id} broke E(3) isometry: {iso_err}")
        if iso_err > max_isometry_err:
            max_isometry_err = iso_err

        molecules.extend([rec_p, rec_m])
        for mid, tid, partner_mid, partner_tid, lbl, val, phi, is_refl in (
            (mid_m, tid_m, mid_p, tid_p, "M", 0, p["phi_m"], True),
            (mid_p, tid_p, mid_m, tid_m, "P", 1, p["phi_p"], False),
        ):
            tasks_by_split[split].append(
                {
                    "task_id": tid,
                    "benchmark": "chiral_axial",
                    "split": split,
                    "group_id": group_id,
                    "task_type": "binary_cls",
                    "mol_ids": [mid],
                    "prompt_with_smiles": (
                        f"Determine the axial chirality helicity (M for left-handed negative twist, "
                        f"P for right-handed positive twist) along the biaryl axis of this "
                        f"atropisomer (2D SMILES: {non_iso}). Answer with a single letter: M or P."
                    ),
                    "prompt_blind": (
                        "Determine the axial chirality helicity (M for left-handed negative twist, "
                        "P for right-handed positive twist) along the biaryl axis of the "
                        "atropisomer encoded by its 3D molecular embeddings. "
                        "Answer with a single letter: M or P."
                    ),
                    "target_value": val,
                    "target_text": lbl,
                    "metadata": {
                        "subset": "biaryl_atropisomer",
                        "axial_label": lbl,
                        "dihedral_deg": round(phi, 4),
                        "axis_quad_indices": p["axis_quad"],
                        "num_tetrahedral_centers": 0,
                        "non_isomeric_smiles": non_iso,
                        "is_reflected": is_refl,
                        "mirror_partner_id": partner_mid,
                        "mirror_partner_task_id": partner_tid,
                    },
                }
            )

    stats = {
        "biaryl_pairs_built": len(built_parents),
        "biaryl_total_mols": len(molecules),
        "biaryl_max_mirror_distance_error_angstrom": max_isometry_err,
    }
    return molecules, tasks_by_split, stats


def build_chiral_axial(
    out_dir: Path,
    cache_dir: Path,
    *,
    seed: int = 42,
    max_biaryl_pairs: int = 250,
    include_chidek: bool = True,
) -> Dict[str, Any]:
    """Build axial chirality benchmark: ChiDeK real 3D axial + Biaryl atropisomer mirror pairs."""
    all_molecules: List[Dict[str, Any]] = []
    all_tasks: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    extra_meta: Dict[str, Any] = {
        "class_mapping": {
            "chidek_optical": {"-": 0, "+": 1},
            "biaryl_atropisomer": {"M": 0, "P": 1},
        }
    }

    if include_chidek:
        try:
            data_dir = _ensure_chidek_data(cache_dir)
            cd_mols, cd_tasks, cd_stats = _load_chidek_axial_records(data_dir, seed=seed)
            all_molecules.extend(cd_mols)
            for s in ("train", "val", "test"):
                all_tasks[s].extend(cd_tasks[s])
            extra_meta.update(cd_stats)
        except Exception as exc:
            logger.warning("[chiral_axial] ChiDeK stage skipped cleanly due to error: %s", exc)
            extra_meta["chidek_status"] = f"skipped:{type(exc).__name__}"
            extra_meta["chidek_error"] = str(exc)

    bi_mols, bi_tasks, bi_stats = _build_biaryl_atropisomer_pairs(
        seed=seed, max_pairs=max_biaryl_pairs
    )
    all_molecules.extend(bi_mols)
    for s in ("train", "val", "test"):
        all_tasks[s].extend(bi_tasks[s])
    extra_meta.update(bi_stats)

    return write_benchmark_bundle(
        out_dir,
        "chiral_axial",
        all_molecules,
        all_tasks,
        forbid_stereo_smiles=True,
        extra_meta=extra_meta,
    )


# ---------------------------------------------------------------------------
# Benchmark 4: qm9_electronic (QM9 Electronic Properties)
# ---------------------------------------------------------------------------


def build_qm9_electronic(
    out_dir: Path,
    cache_dir: Path,
    *,
    seed: int = 42,
    max_qm9_mols: int = 6000,
) -> Dict[str, Any]:
    """Build QM9 electronic properties benchmark (mu, homo, lumo, gap, alpha)."""
    Chem, _, _, _ = _import_rdkit()
    sdf_path, csv_path = ensure_qm9_files(cache_dir)

    # Load gdb9.sdf.csv indexed by mol_id AND row index
    csv_by_id: Dict[str, Dict[str, float]] = {}
    csv_by_idx: List[Optional[Dict[str, float]]] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                mu = float(row["mu"])
                alpha = float(row["alpha"])
                homo_ha = float(row["homo"])
                lumo_ha = float(row["lumo"])
                gap_ha = float(row["gap"])
                if not all(math.isfinite(x) for x in (mu, alpha, homo_ha, lumo_ha, gap_ha)):
                    csv_by_idx.append(None)
                    continue
                entry = {
                    "mu": mu,
                    "alpha": alpha,
                    "homo_ha": homo_ha,
                    "lumo_ha": lumo_ha,
                    "gap_ha": gap_ha,
                    "homo": homo_ha * HARTREE_TO_EV,
                    "lumo": lumo_ha * HARTREE_TO_EV,
                    "gap": gap_ha * HARTREE_TO_EV,
                }
                mid = str(row.get("mol_id", "")).strip()
                if mid:
                    csv_by_id[mid] = entry
                csv_by_idx.append(entry)
            except Exception:
                csv_by_idx.append(None)

    logger.info(
        "[qm9_electronic] Loaded %d QM9 target rows; selecting %d molecules deterministically ...",
        len(csv_by_id),
        max_qm9_mols,
    )

    # Deterministic pre-selection over SDF indices so we avoid holding 130k RDKit Mols in RAM.
    # Oversample by 1.35x to absorb any RDKit sanitization failures cleanly.
    total_rows = len(csv_by_idx)
    idx_order = sorted(
        range(total_rows),
        key=lambda i: deterministic_hash_key(f"qm9_idx_{i}", seed),
    )
    target_indices = set(idx_order[: int(max_qm9_mols * 1.35) + 500])

    supplier = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=True)
    selected_items: List[Dict[str, Any]] = []
    seen_canonical: Set[str] = set()

    for idx, mol in enumerate(supplier):
        if idx not in target_indices:
            continue
        if mol is None or mol.GetNumConformers() == 0:
            continue
        qm9_id = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else ""
        props = csv_by_id.get(qm9_id)
        if props is None and idx < len(csv_by_idx):
            props = csv_by_idx[idx]
        if props is None:
            continue

        non_iso = canonical_non_isomeric_smiles(mol)
        if non_iso in seen_canonical:
            continue
        seen_canonical.add(non_iso)

        iso = canonical_isomeric_smiles(mol)
        scaffold = murcko_scaffold_or_smiles(mol)
        selected_items.append(
            {
                "sdf_idx": idx,
                "qm9_id": qm9_id or f"gdb_{idx}",
                "mol": mol,
                "non_iso": non_iso,
                "iso": iso,
                "group_id": scaffold,
                "props": props,
            }
        )

    # Deterministically trim to exact max_qm9_mols
    selected_items.sort(key=lambda x: deterministic_hash_key(x["qm9_id"], seed))
    selected_items = selected_items[:max_qm9_mols]

    split_map = deterministic_group_split(
        [x["group_id"] for x in selected_items], seed=seed, ratios=(0.8, 0.1, 0.1)
    )

    target_names = ["mu", "homo", "lumo", "gap", "alpha"]
    molecules: List[Dict[str, Any]] = []
    tasks_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}

    for item in selected_items:
        split = split_map[item["group_id"]]
        qid = item["qm9_id"]
        mol_id = f"qm9_electronic__{qid}"
        task_id = f"task__{mol_id}"
        p = item["props"]

        targets = {
            "mu": round(p["mu"], 6),
            "homo": round(p["homo"], 6),
            "lumo": round(p["lumo"], 6),
            "gap": round(p["gap"], 6),
            "alpha": round(p["alpha"], 6),
        }
        target_vector = [targets[k] for k in target_names]
        target_text = (
            f"mu: {targets['mu']:.3f} D; "
            f"homo: {targets['homo']:.3f} eV; "
            f"lumo: {targets['lumo']:.3f} eV; "
            f"gap: {targets['gap']:.3f} eV; "
            f"alpha: {targets['alpha']:.3f} Bohr^3"
        )

        rec = extract_mol_record(
            item["mol"],
            mol_id=mol_id,
            benchmark="qm9_electronic",
            group_id=item["group_id"],
            split=split,
            smiles=item["iso"],
            canonical_smi=item["non_iso"],
            isomeric_smi=item["iso"],
            metadata={
                "qm9_id": qid,
                "qm9_sdf_idx": item["sdf_idx"],
                "scaffold": item["group_id"],
                "targets": targets,
                "homo_hartree": p["homo_ha"],
                "lumo_hartree": p["lumo_ha"],
                "gap_hartree": p["gap_ha"],
            },
        )
        molecules.append(rec)
        tasks_by_split[split].append(
            {
                "task_id": task_id,
                "benchmark": "qm9_electronic",
                "split": split,
                "group_id": item["group_id"],
                "task_type": "multi_regression",
                "mol_ids": [mol_id],
                "prompt_with_smiles": (
                    f"Predict the DFT electronic properties of this molecule (SMILES: {item['iso']}): "
                    f"dipole moment mu (Debye), HOMO energy (eV), LUMO energy (eV), "
                    f"HOMO-LUMO gap (eV), and isotropic polarizability alpha (Bohr^3)."
                ),
                "prompt_blind": (
                    "Predict the DFT electronic properties of the molecule encoded by its 3D "
                    "molecular embeddings: dipole moment mu (Debye), HOMO energy (eV), "
                    "LUMO energy (eV), HOMO-LUMO gap (eV), and isotropic polarizability alpha (Bohr^3)."
                ),
                "target_value": targets,
                "target_text": target_text,
                "metadata": {
                    "qm9_id": qid,
                    "smiles": item["iso"],
                    "scaffold": item["group_id"],
                    "target_names": target_names,
                    "target_vector": target_vector,
                    "units": {
                        "mu": "Debye",
                        "homo": "eV",
                        "lumo": "eV",
                        "gap": "eV",
                        "alpha": "Bohr^3",
                    },
                },
            }
        )

    return write_benchmark_bundle(
        out_dir,
        "qm9_electronic",
        molecules,
        tasks_by_split,
        extra_meta={
            "source_url": QM9_DEEPCHEM_URL,
            "target_names": target_names,
            "hartree_to_ev": HARTREE_TO_EV,
            "max_qm9_mols": max_qm9_mols,
        },
    )


# ---------------------------------------------------------------------------
# Benchmark 5: regiosqm (RegioSQM20 Heteroaromatic EAS Site Reactivity)
# ---------------------------------------------------------------------------


def build_regiosqm(
    out_dir: Path,
    cache_dir: Path,
    *,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build RegioSQM20 electrophilic aromatic substitution reactive site benchmark."""
    Chem, _, _, _ = _import_rdkit()
    regio_dir = cache_dir / "SI_RegioSQM20"
    smiles_path = regio_dir / "RegioSQM20" / "compounds.smiles"

    if not smiles_path.exists():
        cloned = git_clone_shallow(REGIOSQM20_REPO_URL, regio_dir)
        if not cloned or not smiles_path.exists():
            smiles_path.parent.mkdir(parents=True, exist_ok=True)
            download_file(REGIOSQM20_SMILES_URL, smiles_path, min_bytes=1024)

    logger.info("[regiosqm] Parsing %s ...", smiles_path)
    parsed_items: List[Dict[str, Any]] = []
    skipped = 0
    seen_smiles: Set[str] = set()
    seen_comp_ids: Set[str] = set()

    with open(smiles_path, "r", encoding="utf-8", errors="replace") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 3:
                skipped += 1
                continue
            comp_id, smi, idx_spec = parts[0], parts[1], parts[2]
            if comp_id in seen_comp_ids:
                comp_id = f"{comp_id}_L{line_no}"
            try:
                reactive_indices = sorted(
                    {int(tok.strip()) for tok in idx_spec.split(",") if tok.strip()}
                )
            except ValueError:
                skipped += 1
                continue
            if not reactive_indices:
                skipped += 1
                continue

            mol_no_h = Chem.MolFromSmiles(smi)
            if mol_no_h is None:
                skipped += 1
                continue
            n_heavy = mol_no_h.GetNumAtoms()
            if any(idx < 0 or idx >= n_heavy for idx in reactive_indices):
                skipped += 1
                continue

            non_iso = canonical_non_isomeric_smiles(mol_no_h)
            if non_iso in seen_smiles:
                continue

            # Candidate unsubstituted aromatic CH carbons (preserving original SMILES atom indices)
            candidates = sorted(
                {
                    a.GetIdx()
                    for a in mol_no_h.GetAtoms()
                    if a.GetAtomicNum() == 6 and a.GetIsAromatic() and a.GetTotalNumHs() > 0
                }
                | set(reactive_indices)
            )
            if len(candidates) < 2:
                skipped += 1
                continue

            # Embed 3D with explicit Hs appended at indices [n_heavy..N_total-1]
            mol_3d = embed_3d_deterministic(
                mol_no_h,
                seed=deterministic_int_seed(f"regiosqm:{comp_id}:{smi}", seed),
                optimize=True,
            )
            if mol_3d is None:
                skipped += 1
                continue

            # Strictly verify heavy-atom indices 0..n_heavy-1 were preserved identically
            if any(
                mol_3d.GetAtomWithIdx(i).GetAtomicNum() != mol_no_h.GetAtomWithIdx(i).GetAtomicNum()
                for i in range(n_heavy)
            ):
                skipped += 1
                continue

            seen_smiles.add(non_iso)
            seen_comp_ids.add(comp_id)
            scaffold = murcko_scaffold_or_smiles(mol_no_h)
            parsed_items.append(
                {
                    "comp_id": comp_id,
                    "raw_smiles": smi,
                    "non_iso": non_iso,
                    "iso": canonical_isomeric_smiles(mol_no_h),
                    "group_id": scaffold,
                    "mol_3d": mol_3d,
                    "reactive_indices": reactive_indices,
                    "candidate_indices": candidates,
                    "n_heavy": n_heavy,
                }
            )

    split_map = deterministic_group_split(
        [x["group_id"] for x in parsed_items], seed=seed, ratios=(0.8, 0.1, 0.1)
    )

    molecules: List[Dict[str, Any]] = []
    tasks_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}

    for item in parsed_items:
        split = split_map[item["group_id"]]
        cid = item["comp_id"]
        mol_id = f"regiosqm__{cid}"
        task_id = f"task__{mol_id}"
        cand_str = ", ".join(str(i) for i in item["candidate_indices"])
        target_str = ", ".join(str(i) for i in item["reactive_indices"])

        rec = extract_mol_record(
            item["mol_3d"],
            mol_id=mol_id,
            benchmark="regiosqm",
            group_id=item["group_id"],
            split=split,
            smiles=item["raw_smiles"],  # preserves exact 0-indexed heavy-atom ordering!
            canonical_smi=item["non_iso"],
            isomeric_smi=item["iso"],
            metadata={
                "comp_id": cid,
                "scaffold": item["group_id"],
                "reactive_atom_indices": item["reactive_indices"],
                "candidate_atom_indices": item["candidate_indices"],
                "num_heavy_atoms": item["n_heavy"],
            },
        )
        molecules.append(rec)
        tasks_by_split[split].append(
            {
                "task_id": task_id,
                "benchmark": "regiosqm",
                "split": split,
                "group_id": item["group_id"],
                "task_type": "atom_select",
                "mol_ids": [mol_id],
                "prompt_with_smiles": (
                    f"Identify the most reactive aromatic carbon atom index (0-indexed heavy atom "
                    f"in the provided SMILES order) for electrophilic aromatic substitution (EAS) "
                    f"in this heteroaromatic molecule (SMILES: {item['raw_smiles']}). "
                    f"Candidate aromatic CH atom indices: [{cand_str}]. "
                    f"Answer with the reactive atom index (or comma-separated indices)."
                ),
                "prompt_blind": (
                    "Identify the most reactive aromatic carbon atom index (0-indexed heavy atom) "
                    "for electrophilic aromatic substitution (EAS) from the 3D molecular "
                    f"embeddings. Candidate aromatic CH atom indices: [{cand_str}]. "
                    "Answer with the reactive atom index (or comma-separated indices)."
                ),
                "target_value": item["reactive_indices"],
                "target_text": target_str,
                "metadata": {
                    "comp_id": cid,
                    "smiles": item["raw_smiles"],
                    "scaffold": item["group_id"],
                    "reactive_atom_indices": item["reactive_indices"],
                    "candidate_atom_indices": item["candidate_indices"],
                    "num_heavy_atoms": item["n_heavy"],
                },
            }
        )

    return write_benchmark_bundle(
        out_dir,
        "regiosqm",
        molecules,
        tasks_by_split,
        extra_meta={
            "source_url": REGIOSQM20_SMILES_URL,
            "num_valid_compounds": len(parsed_items),
            "skipped_lines": skipped,
        },
    )


# ---------------------------------------------------------------------------
# Benchmark 6: moleculeace (MoleculeACE Activity Cliffs)
# ---------------------------------------------------------------------------


def _ensure_moleculeace_csvs(
    cache_dir: Path,
    targets: Optional[Sequence[str]],
    all_targets: bool = False,
) -> List[Tuple[str, Path]]:
    """Clone MoleculeACE repo (or direct-fetch target CSVs) and select targets."""
    repo_dir = cache_dir / "MoleculeACE"
    bench_dir = repo_dir / "MoleculeACE" / "Data" / "benchmark_data"

    use_auto = targets is not None and len(targets) == 1 and targets[0].lower() == "auto"
    if all_targets or (targets is not None and len(targets) == 1 and targets[0].lower() == "all"):
        requested = list(ALL_MOLECULEACE_TARGETS)
    else:
        requested = list(DEFAULT_MOLECULEACE_TARGETS) if (not targets or use_auto) else list(targets)

    cloned = git_clone_shallow(MOLECULEACE_REPO_URL, repo_dir)
    if cloned and bench_dir.exists():
        if all_targets:
            all_csvs = sorted(bench_dir.glob("*.csv"))
            if all_csvs:
                return [(p.stem, p) for p in all_csvs]
        if use_auto:
            # Dynamically pick top 6 targets with both train/test and highest cliff count
            scored: List[Tuple[int, str, Path]] = []
            for p in sorted(bench_dir.glob("*.csv")):
                tname = p.stem
                n_cliffs = 0
                splits_seen: Set[str] = set()
                try:
                    with open(p, "r", encoding="utf-8") as f:
                        for row in csv.DictReader(f):
                            s = str(row.get("split", "")).strip().lower()
                            if s:
                                splits_seen.add(s)
                            if str(row.get("cliff_mol", "0")).strip() in ("1", "1.0", "True"):
                                n_cliffs += 1
                except Exception:
                    continue
                if {"train", "test"}.issubset(splits_seen):
                    scored.append((n_cliffs, tname, p))
            scored.sort(key=lambda x: (-x[0], x[1]))
            return [(tname, p) for _, tname, p in scored[:6]]

        resolved: List[Tuple[str, Path]] = []
        for t in requested:
            tname = t[:-4] if t.endswith(".csv") else t
            p = bench_dir / f"{tname}.csv"
            if p.exists():
                resolved.append((tname, p))
            else:
                logger.warning("[moleculeace] Requested target %s not found in %s", tname, bench_dir)
        if resolved:
            return resolved

    # Direct HTTP fallback for requested targets
    bench_dir.mkdir(parents=True, exist_ok=True)
    resolved = []
    for t in requested:
        tname = t[:-4] if t.endswith(".csv") else t
        dest = bench_dir / f"{tname}.csv"
        download_file(f"{MOLECULEACE_RAW_BASE}/{tname}.csv", dest, min_bytes=512)
        resolved.append((tname, dest))
    return resolved


MOLECULEACE_TARGET_CONTEXT: Dict[str, str] = {
    "CHEMBL204_Ki": "Thrombin (serine protease; S1 Asp189 salt-bridge pocket)",
    "CHEMBL214_Ki": "Serotonin 5-HT1A receptor (aminergic GPCR; Asp3.32 salt bridge)",
    "CHEMBL234_Ki": "Dopamine D3 receptor (aminergic GPCR; Asp3.32 + extended secondary pocket)",
    "CHEMBL237_Ki": "Kappa opioid receptor (aminergic GPCR; Asp3.32 pocket)",
    "CHEMBL262_Ki": "GSK-3beta serine/threonine kinase (ATP-hinge H-bond pocket)",
    "CHEMBL287_Ki": "Sigma-1 receptor (Glu172 basic-amine pocket)",
    "CHEMBL1871_Ki": "Androgen receptor (nuclear hormone steroid pocket)",
    "CHEMBL218_EC50": "Cannabinoid CB1 receptor (lipid GPCR pocket)",
    "CHEMBL219_Ki": "Dopamine D4 receptor (aminergic GPCR; Asp3.32 pocket)",
    "CHEMBL228_Ki": "Serotonin transporter SERT (monoamine uptake site)",
    "CHEMBL231_Ki": "Histamine H1 receptor (aminergic GPCR)",
    "CHEMBL233_Ki": "Mu opioid receptor (GPCR; Asp3.32 pocket)",
    "CHEMBL235_EC50": "PPAR-gamma nuclear receptor (acidic headgroup pocket)",
    "CHEMBL236_Ki": "Delta opioid receptor (GPCR; Asp3.32 pocket)",
    "CHEMBL238_Ki": "Dopamine transporter DAT (monoamine uptake site)",
    "CHEMBL239_EC50": "12-lipoxygenase (non-heme iron active site)",
    "CHEMBL244_Ki": "Coagulation factor Xa (serine protease; S1 Asp189 pocket)",
    "CHEMBL264_Ki": "Histamine H3 receptor (aminergic GPCR)",
    "CHEMBL2835_Ki": "JAK1 tyrosine kinase (ATP-hinge pocket)",
    "CHEMBL2971_Ki": "JAK2 tyrosine kinase (ATP-hinge pocket)",
    "CHEMBL3979_EC50": "PPAR-alpha nuclear receptor",
    "CHEMBL4005_Ki": "PI3K-alpha lipid kinase (ATP-hinge + affinity pocket)",
    "CHEMBL4203_Ki": "CLK4 kinase (ATP-hinge pocket)",
    "CHEMBL4616_EC50": "Ghrelin receptor (peptide GPCR)",
    "CHEMBL4792_Ki": "Orexin-2 receptor (GPCR)",
    "CHEMBL1862_Ki": "ABL1 tyrosine kinase (ATP-hinge pocket)",
    "CHEMBL2034_Ki": "Glucocorticoid receptor (nuclear hormone pocket)",
    "CHEMBL2147_Ki": "PIM1 serine/threonine kinase (ATP-hinge pocket)",
    "CHEMBL2366517_EC50": "Protease-activated receptor / GPCR target",
    "CHEMBL2047_EC50": "Farnesoid X receptor FXR (nuclear receptor)",
}


def build_moleculeace(
    out_dir: Path,
    cache_dir: Path,
    *,
    seed: int = 42,
    targets: Optional[Sequence[str]] = None,
    all_targets: bool = False,
    max_per_target: Optional[int] = None,
) -> Dict[str, Any]:
    """Build MoleculeACE activity-cliff benchmark across selected ChEMBL targets."""
    Chem, _, _, _ = _import_rdkit()
    target_files = _ensure_moleculeace_csvs(cache_dir, targets, all_targets=all_targets)

    molecules: List[Dict[str, Any]] = []
    tasks_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    # Cache 3D RDKit Mol by canonical isomeric SMILES across targets to speed up embedding
    conformer_cache: Dict[str, Optional[Any]] = {}
    target_stats: Dict[str, Dict[str, int]] = {}

    for target_name, csv_path in target_files:
        logger.info("[moleculeace] Processing %s (%s) ...", target_name, csv_path.name)
        target_desc = MOLECULEACE_TARGET_CONTEXT.get(target_name, target_name)
        target_label_str = f"{target_name} ({target_desc})" if target_desc != target_name else target_name
        rows_raw: List[Dict[str, Any]] = []
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r_idx, row in enumerate(reader):
                smi = str(row.get("smiles", "")).strip()
                off_split = str(row.get("split", "")).strip().lower()
                if not smi or off_split not in ("train", "test"):
                    continue
                try:
                    y_raw = float(row["y"])
                    exp_nm_str = row.get("exp_mean [nM]")
                    exp_nm = float(exp_nm_str) if exp_nm_str else None
                    y_pki_str = row.get("y [pEC50/pKi]")
                    if y_pki_str is not None and str(y_pki_str).strip() != "":
                        y_pki = float(y_pki_str)
                    elif exp_nm is not None and exp_nm > 0.0:
                        y_pki = -math.log10(exp_nm * 1e-9)
                    else:
                        # Standard MoleculeACE y is -log10(nM); pKi/pEC50 = y + 9.0 unconditionally
                        y_pki = y_raw + 9.0
                    cliff_mol = int(float(row.get("cliff_mol", 0)))
                except Exception:
                    continue
                if not math.isfinite(y_pki):
                    continue
                rows_raw.append(
                    {
                        "row_idx": r_idx,
                        "smiles": smi,
                        "official_split": off_split,
                        "y_raw": y_raw,
                        "y_pki": y_pki,
                        "cliff_mol": 1 if cliff_mol else 0,
                        "exp_mean_nm": exp_nm,
                    }
                )

        # Deduplicate per-target by canonical SMILES so zero-leakage between train/val/test holds
        dedup_by_group: Dict[str, Dict[str, Any]] = {}
        embed_failed = 0
        split_collisions = 0
        for r in rows_raw:
            mol_no_h = Chem.MolFromSmiles(r["smiles"])
            if mol_no_h is None:
                embed_failed += 1
                continue
            non_iso = canonical_non_isomeric_smiles(mol_no_h)
            iso = canonical_isomeric_smiles(mol_no_h)
            group_id = f"{target_name}::{non_iso}"
            if group_id in dedup_by_group:
                if dedup_by_group[group_id]["official_split"] != r["official_split"]:
                    split_collisions += 1
                continue
            r["non_iso"] = non_iso
            r["iso"] = iso
            r["group_id"] = group_id
            r["mol_no_h"] = mol_no_h
            dedup_by_group[group_id] = r
        if split_collisions:
            logger.warning(
                "[moleculeace] %s had %d canonical-SMILES collisions across official train/test (deduplicated)",
                target_name,
                split_collisions,
            )

        entries = list(dedup_by_group.values())
        if max_per_target is not None and max_per_target > 0 and len(entries) > max_per_target:
            # Exact 4-stratum stratified subsample preserving official train/test & cliff_mol ratios
            def _strat_take(pool: List[Dict[str, Any]], quota: int) -> List[Dict[str, Any]]:
                if len(pool) <= quota:
                    return pool
                c1 = [e for e in pool if e["cliff_mol"] == 1]
                c0 = [e for e in pool if e["cliff_mol"] == 0]
                c1.sort(key=lambda x: deterministic_hash_key(x["group_id"], seed))
                c0.sort(key=lambda x: deterministic_hash_key(x["group_id"], seed + 17))
                n1 = min(len(c1), max(1 if c1 else 0, int(round(quota * len(c1) / max(1, len(pool))))))
                n0 = min(len(c0), quota - n1)
                return c1[:n1] + c0[:n0]

            train_e = [e for e in entries if e["official_split"] == "train"]
            test_e = [e for e in entries if e["official_split"] == "test"]
            n_test = max(2, int(round(max_per_target * len(test_e) / max(1, len(entries)))))
            n_train = max(2, max_per_target - n_test)
            entries = _strat_take(train_e, n_train) + _strat_take(test_e, n_test)

        # Carve 10% of official train into val, stratified by cliff_mol
        train_group_to_cliff = {
            e["group_id"]: e["cliff_mol"]
            for e in entries
            if e["official_split"] == "train"
        }
        train_val_map = stratified_train_val_split(
            train_group_to_cliff, seed=seed, val_ratio=0.1
        )

        t_counts = {"train": 0, "val": 0, "test": 0, "cliff_test": 0, "embed_failed": embed_failed}
        for e_idx, e in enumerate(entries):
            if e_idx > 0 and e_idx % 200 == 0:
                logger.info("[moleculeace] %s: embedded %d/%d molecules...", target_name, e_idx, len(entries))
            iso = e["iso"]
            if iso not in conformer_cache:
                conformer_cache[iso] = embed_3d_deterministic(
                    e["mol_no_h"],
                    seed=deterministic_int_seed(f"moleculeace:{iso}", seed),
                    optimize=True,
                    max_iters=400,
                )
            mol_3d = conformer_cache[iso]
            if mol_3d is None:
                t_counts["embed_failed"] += 1
                continue

            split = "test" if e["official_split"] == "test" else train_val_map[e["group_id"]]
            gid_hash = sha256_str(e["group_id"])[:10]
            mol_id = f"moleculeace__{target_name}__{gid_hash}"
            task_id = f"task__{mol_id}"

            rec = extract_mol_record(
                mol_3d,
                mol_id=mol_id,
                benchmark="moleculeace",
                group_id=e["group_id"],
                split=split,
                smiles=iso,
                canonical_smi=e["non_iso"],
                isomeric_smi=iso,
                metadata={
                    "target_name": target_name,
                    "target_description": target_desc,
                    "cliff_mol": e["cliff_mol"],
                    "y": round(e["y_pki"], 6),
                    "y_raw": round(e["y_raw"], 6),
                    "exp_mean_nm": e["exp_mean_nm"],
                    "official_split": e["official_split"],
                },
            )
            molecules.append(rec)
            tasks_by_split[split].append(
                {
                    "task_id": task_id,
                    "benchmark": "moleculeace",
                    "split": split,
                    "group_id": e["group_id"],
                    "task_type": "regression",
                    "mol_ids": [mol_id],
                    "prompt_with_smiles": (
                        f"Predict the binding potency (pKi / pEC50) of this compound against "
                        f"target {target_label_str} (SMILES: {iso}). "
                        f"Answer with a single numerical value."
                    ),
                    "prompt_blind": (
                        f"Predict the binding potency (pKi / pEC50) of the compound encoded by "
                        f"its molecular embeddings against target {target_label_str}. "
                        f"Answer with a single numerical value."
                    ),
                    "target_value": round(e["y_pki"], 6),
                    "target_text": f"{e['y_pki']:.3f}",
                    "metadata": {
                        "target_name": target_name,
                        "target_description": target_desc,
                        "cliff_mol": e["cliff_mol"],
                        "y": round(e["y_pki"], 6),
                        "y_raw": round(e["y_raw"], 6),
                        "exp_mean_nm": e["exp_mean_nm"],
                        "official_split": e["official_split"],
                        "smiles": iso,
                    },
                }
            )
            t_counts[split] += 1
            if split == "test" and e["cliff_mol"] == 1:
                t_counts["cliff_test"] += 1

        target_stats[target_name] = t_counts

    return write_benchmark_bundle(
        out_dir,
        "moleculeace",
        molecules,
        tasks_by_split,
        extra_meta={
            "source_url": MOLECULEACE_REPO_URL,
            "targets": [t for t, _ in target_files],
            "per_target_counts": target_stats,
        },
    )


# ---------------------------------------------------------------------------
# Benchmark 7: seechem_3d (3D CIP R/S + E/Z Alkene + Prochiral Stereochemistry)
# ---------------------------------------------------------------------------

_SEECHEM_RS_SEEDS: Tuple[str, ...] = (
    "C[C@H](O)F",
    "C[C@H](N)C(=O)O",
    "C[C@H](O)C(=O)O",
    "C[C@H](Cl)Br",
    "CC[C@H](C)O",
    "CC[C@H](C)N",
    "CC[C@H](C)Cl",
    "CC[C@H](C)F",
    "CCC[C@H](C)O",
    "CC(C)[C@H](N)C(=O)O",
    "O=C(O)[C@H](N)Cc1ccccc1",
    "O=C(O)[C@H](N)CO",
    "O=C(O)[C@H](N)CS",
    "C[C@H](O)c1ccccc1",
    "C[C@H](N)c1ccccc1",
    "C[C@H](Cl)c1ccccc1",
    "C[C@H](F)c1ccncc1",
    "C[C@H](O)c1ccco1",
    "C[C@H](O)c1cccs1",
    "C[C@H](C#N)c1ccccc1",
    "CO[C@H](C)c1ccccc1",
    "CC(=O)[C@H](C)O",
    "FC(F)(F)[C@H](O)C",
    "FC(F)(F)[C@H](N)c1ccccc1",
)

_SEECHEM_EZ_SEEDS: Tuple[Tuple[str, str], ...] = (
    ("F/C=C/Cl", "F/C=C\\Cl"),
    ("C/C=C/Cl", "C/C=C\\Cl"),
    ("C/C=C/Br", "C/C=C\\Br"),
    ("C/C=C/F", "C/C=C\\F"),
    ("C/C=C/C", "C/C=C\\C"),
    ("CC/C=C/C", "CC/C=C\\C"),
    ("C/C=C/C(=O)O", "C/C=C\\C(=O)O"),
    ("C/C=C/c1ccccc1", "C/C=C\\c1ccccc1"),
    ("F/C=C/c1ccccc1", "F/C=C\\c1ccccc1"),
    ("Cl/C=C/c1ccncc1", "Cl/C=C\\c1ccncc1"),
    ("CO/C=C/C(=O)O", "CO/C=C\\C(=O)O"),
    ("C/C=C/C#N", "C/C=C\\C#N"),
)

_SEECHEM_PROCHIRAL_SEEDS: Tuple[str, ...] = (
    "CC(F)C(=O)O",
    "CC(Br)c1ccccc1",
    "CCCC(C)N",
    "CC(O)c1ccccn1",
    "CC(O)c1ccncc1",
    "CC(N)c1ccco1",
)


def _strip_all_stereo_smiles(mol: Any) -> str:
    """Strictly remove tetrahedral (`@`) AND cis/trans (`/`, `\\`) tags from SMILES."""
    smi = canonical_non_isomeric_smiles(mol)
    return smi.replace("/", "").replace("\\", "").replace("@", "")


def build_seechem_3d(
    out_dir: Path,
    cache_dir: Path,
    *,
    seed: int = 42,
    max_pairs: int = 600,
    use_qm9: bool = True,
) -> Dict[str, Any]:
    """Build SeeChem-3D: 3D CIP R/S + E/Z alkene + prochiral stereochemistry benchmark.

    Guarantees strictly non-isomeric SMILES (zero `@`, `/`, `\\` leakage), blind prompts,
    exact mirror/isomer partner IDs, unified zero-leakage Murcko scaffold splits across all
    subsets, cross-subset `non_iso` deduplication, and zero QM9 overlap with `chiral_mirror`.
    """
    Chem, _, _, _ = _import_rdkit()

    pair_items: List[Dict[str, Any]] = []
    seen_non_iso: Set[str] = set()

    # Load chiral_mirror canonical_smiles if present so QM9 expansion has zero cross-benchmark overlap
    chiral_mirror_non_iso: Set[str] = set()
    cm_mols_path = Path(out_dir) / "chiral_mirror" / "molecules.jsonl"
    if cm_mols_path.exists():
        try:
            for rec in read_jsonl(cm_mols_path):
                cs = rec.get("canonical_smiles") or rec.get("smiles")
                if cs:
                    chiral_mirror_non_iso.add(str(cs))
        except Exception:
            pass

    # 1. Built-in verified R/S single-stereocenter mirror pairs (guaranteed offline & fast!)
    for idx, smi_r in enumerate(_SEECHEM_RS_SEEDS):
        if len(pair_items) >= max_pairs:
            break
        mol_base = Chem.MolFromSmiles(smi_r)
        if mol_base is None:
            continue
        mol_3d = embed_3d_deterministic(mol_base, seed=deterministic_int_seed(f"seechem_rs:{idx}", seed))
        if mol_3d is None:
            continue
        Chem.AssignStereochemistryFrom3D(mol_3d, replaceExistingTags=True)
        c1 = Chem.FindMolChiralCenters(mol_3d, includeUnassigned=False, useLegacyImplementation=False)
        if len(c1) != 1:
            continue
        mol_mir = mirror_mol_z(mol_3d)
        c2 = Chem.FindMolChiralCenters(mol_mir, includeUnassigned=False, useLegacyImplementation=False)
        if len(c2) != 1 or c1[0][1] == c2[0][1]:
            continue
        non_iso = _strip_all_stereo_smiles(mol_3d)
        if non_iso in seen_non_iso:
            continue
        seen_non_iso.add(non_iso)
        scaf = murcko_scaffold_or_smiles(mol_3d)
        gid = f"scaf::{scaf}"
        m_r, m_s = (mol_3d, mol_mir) if c1[0][1] == "R" else (mol_mir, mol_3d)
        pair_items.append(
            {
                "subset": "cip_rs",
                "group_id": gid,
                "scaffold": scaf,
                "non_iso": non_iso,
                "mol_0": m_r,
                "mol_1": m_s,
                "label_0": "R",
                "label_1": "S",
                "question_suffix": "Is the stereocenter in the (R) or (S) CIP configuration? Answer R or S.",
            }
        )

    # 2. Optional QM9 single-stereocenter expansion (disjoint from chiral_mirror's top-2000 deterministic selection!)
    if use_qm9 and len(pair_items) < max_pairs:
        try:
            sdf_path, _ = ensure_qm9_files(cache_dir)
            suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=True)
            qm9_raw: Dict[str, Tuple[Any, str]] = {}
            qm9_target_pool = 2000 + max(max_pairs * 2, 1200)
            for q_idx, mol in enumerate(suppl):
                if q_idx > 0 and q_idx % 10000 == 0:
                    logger.info("[seechem_3d] Scanned %d QM9 mols (%d candidates)...", q_idx, len(qm9_raw))
                if mol is None or mol.GetNumConformers() == 0:
                    continue
                Chem.AssignStereochemistryFrom3D(mol, replaceExistingTags=True)
                c_fast = Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=True)
                if len(c_fast) != 1:
                    continue
                c1 = Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)
                if len(c1) != 1 or c1[0][1] not in ("R", "S"):
                    continue
                non_iso = _strip_all_stereo_smiles(mol)
                if non_iso in qm9_raw:
                    continue
                qm9_raw[non_iso] = (mol, c1[0][1])
                if len(qm9_raw) >= qm9_target_pool:
                    break

            # Match chiral_mirror's deterministic ordering and skip the first 2000 keys to guarantee zero overlap!
            ordered_qm9 = sorted(qm9_raw.keys(), key=lambda smi: deterministic_hash_key(smi, seed))
            budget_qm9 = max(0, max_pairs - len(_SEECHEM_EZ_SEEDS) - len(_SEECHEM_PROCHIRAL_SEEDS))
            for non_iso in ordered_qm9[2000:]:
                if len(pair_items) >= budget_qm9:
                    break
                if non_iso in seen_non_iso or non_iso in chiral_mirror_non_iso:
                    continue
                mol, cip1 = qm9_raw[non_iso]
                mol_mir = mirror_mol_z(mol)
                c2 = Chem.FindMolChiralCenters(mol_mir, includeUnassigned=False, useLegacyImplementation=False)
                if len(c2) != 1 or c2[0][1] == cip1:
                    continue
                seen_non_iso.add(non_iso)
                scaf = murcko_scaffold_or_smiles(mol)
                gid = f"scaf::{scaf}"
                m_r, m_s = (mol, mol_mir) if cip1 == "R" else (mol_mir, mol)
                pair_items.append(
                    {
                        "subset": "cip_rs_qm9",
                        "group_id": gid,
                        "scaffold": scaf,
                        "non_iso": non_iso,
                        "mol_0": m_r,
                        "mol_1": m_s,
                        "label_0": "R",
                        "label_1": "S",
                        "question_suffix": "Is the stereocenter in the (R) or (S) CIP configuration? Answer R or S.",
                    }
                )
        except Exception as exc:
            logger.warning("[seechem_3d] QM9 expansion unavailable (%s); continuing with RDKit 3D seeds.", exc)

    # 3. E/Z geometric alkene stereoisomer pairs (identical non-isomeric SMILES!)
    for idx, (smi_e, smi_z) in enumerate(_SEECHEM_EZ_SEEDS):
        if len(pair_items) >= max_pairs:
            break
        m_e_base = Chem.MolFromSmiles(smi_e)
        m_z_base = Chem.MolFromSmiles(smi_z)
        if m_e_base is None or m_z_base is None:
            continue
        m_e = embed_3d_deterministic(m_e_base, seed=deterministic_int_seed(f"seechem_e:{idx}", seed))
        m_z = embed_3d_deterministic(m_z_base, seed=deterministic_int_seed(f"seechem_z:{idx}", seed))
        if m_e is None or m_z is None:
            continue
        non_iso = _strip_all_stereo_smiles(m_e)
        if non_iso in seen_non_iso:
            continue
        seen_non_iso.add(non_iso)
        scaf = murcko_scaffold_or_smiles(m_e)
        gid = f"scaf::{scaf}"
        pair_items.append(
            {
                "subset": "alkene_ez",
                "group_id": gid,
                "scaffold": scaf,
                "non_iso": non_iso,
                "mol_0": m_e,
                "mol_1": m_z,
                "label_0": "E",
                "label_1": "Z",
                "question_suffix": "Is the alkene double bond in the (E) or (Z) configuration? Answer E or Z.",
            }
        )

    # 4. Prochiral enantiotopic mirror-handedness tasks (pro-R vs pro-S 3D descriptor)
    for idx, raw_smi in enumerate(_SEECHEM_PROCHIRAL_SEEDS):
        if len(pair_items) >= max_pairs:
            break
        m_base = Chem.MolFromSmiles(raw_smi)
        if m_base is None:
            continue
        m_a = embed_3d_deterministic(m_base, seed=deterministic_int_seed(f"seechem_pro:{idx}", seed))
        if m_a is None:
            continue
        Chem.AssignStereochemistryFrom3D(m_a, replaceExistingTags=True)
        ca = Chem.FindMolChiralCenters(m_a, includeUnassigned=False, useLegacyImplementation=False)
        if len(ca) != 1:
            continue
        m_b = mirror_mol_z(m_a)
        cb = Chem.FindMolChiralCenters(m_b, includeUnassigned=False, useLegacyImplementation=False)
        if len(cb) != 1 or ca[0][1] == cb[0][1]:
            continue
        non_iso = _strip_all_stereo_smiles(m_a)
        if non_iso in seen_non_iso:
            continue
        seen_non_iso.add(non_iso)
        scaf = murcko_scaffold_or_smiles(m_a)
        gid = f"scaf::{scaf}"
        m_pr, m_ps = (m_a, m_b) if ca[0][1] == "R" else (m_b, m_a)
        pair_items.append(
            {
                "subset": "prochiral_3d",
                "group_id": gid,
                "scaffold": scaf,
                "non_iso": non_iso,
                "mol_0": m_pr,
                "mol_1": m_ps,
                "label_0": "pro-R",
                "label_1": "pro-S",
                "question_suffix": "Determine the 3D stereochemical handedness (pro-R vs pro-S). Answer pro-R or pro-S.",
            }
        )

    split_map = deterministic_group_split([it["group_id"] for it in pair_items], seed=seed, ratios=(0.8, 0.1, 0.1))

    molecules: List[Dict[str, Any]] = []
    tasks_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for p_idx, it in enumerate(pair_items):
        sp = split_map[it["group_id"]]
        base_id = f"seechem_3d__{it['subset']}__{p_idx:05d}"
        mid_0 = f"{base_id}__0"
        mid_1 = f"{base_id}__1"
        tid_0 = f"task__{mid_0}"
        tid_1 = f"task__{mid_1}"
        for mid, partner_mid, tid, partner_tid, mol_obj, lbl, y_val in (
            (mid_0, mid_1, tid_0, tid_1, it["mol_0"], it["label_0"], 0),
            (mid_1, mid_0, tid_1, tid_0, it["mol_1"], it["label_1"], 1),
        ):
            iso_smi = canonical_isomeric_smiles(mol_obj)
            molecules.append(
                extract_mol_record(
                    mol_obj,
                    mol_id=mid,
                    benchmark="seechem_3d",
                    group_id=it["group_id"],
                    split=sp,
                    smiles=it["non_iso"],
                    canonical_smi=it["non_iso"],
                    isomeric_smi=iso_smi,
                    metadata={
                        "subset": it["subset"],
                        "stereo_label": lbl,
                        "mirror_partner_id": partner_mid,
                        "scaffold": it["scaffold"],
                    },
                )
            )
            tasks_by_split[sp].append(
                {
                    "task_id": tid,
                    "benchmark": "seechem_3d",
                    "split": sp,
                    "group_id": it["group_id"],
                    "task_type": "binary_cls",
                    "mol_ids": [mid],
                    "prompt_with_smiles": (
                        f"Analyze the 3D molecular geometry for this compound "
                        f"(non-isomeric SMILES: {it['non_iso']}). {it['question_suffix']}"
                    ),
                    "prompt_blind": (
                        f"Analyze the 3D molecular embeddings of this compound. {it['question_suffix']}"
                    ),
                    "target_value": y_val,
                    "target_text": lbl,
                    "metadata": {
                        "subset": it["subset"],
                        "non_isomeric_smiles": it["non_iso"],
                        "mirror_partner_id": partner_mid,
                        "mirror_partner_task_id": partner_tid,
                        "scaffold": it["scaffold"],
                    },
                }
            )

    return write_benchmark_bundle(
        out_dir,
        "seechem_3d",
        molecules,
        tasks_by_split,
        forbid_stereo_smiles=True,
        extra_meta={"num_pairs": len(pair_items), "use_qm9": use_qm9},
    )


# ---------------------------------------------------------------------------
# Benchmark 8: spice2_conformers (Multi-Conformer Boltzmann Ensemble Builder)
# ---------------------------------------------------------------------------

_SPICE2_SEED_SMILES: Tuple[str, ...] = (
    "CCCC",
    "CCCCC",
    "CC(C)CC",
    "CCCO",
    "CCCCO",
    "CCOC(=O)C",
    "CC(O)CC(=O)O",
    "c1ccccc1CCC",
    "c1ccccc1CCO",
    "CC(=O)NCCc1ccccc1",
    "COc1ccccc1CC(=O)O",
    "CC(C)CC(N)C(=O)O",
    "O=C(O)CCC(=O)O",
    "CCOCCO",
    "CN(C)CCC(=O)O",
)


def build_spice2_conformers(
    out_dir: Path,
    cache_dir: Path,
    *,
    seed: int = 42,
    num_conformers: int = 8,
    min_delta_e: float = 0.20,
) -> Dict[str, Any]:
    """Build multi-conformer Boltzmann ensemble tasks storing `conformer_energies_kcal`
    on every molecule record (100% compatible with `conformer_delta_e` pair schema)."""
    Chem, AllChem, _, _ = _import_rdkit()

    frag_entries: List[Dict[str, Any]] = []
    for f_idx, smi in enumerate(_SPICE2_SEED_SMILES):
        mol_base = Chem.MolFromSmiles(smi)
        if mol_base is None:
            continue
        mol_h = Chem.AddHs(mol_base)
        params = AllChem.ETKDGv3()
        params.randomSeed = deterministic_int_seed(f"spice2:{f_idx}:{smi}", seed)
        params.numThreads = 1
        cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=max(num_conformers, 4), params=params))
        if len(cids) < 2:
            continue
        energies: List[Tuple[int, float]] = []
        for cid in cids:
            try:
                if AllChem.MMFFHasAllMoleculeParams(mol_h):
                    props = AllChem.MMFFGetMoleculeProperties(mol_h)
                    ff = AllChem.MMFFGetMoleculeForceField(mol_h, props, confId=cid)
                    ff.Minimize(maxIts=200)
                    e_kcal = float(ff.CalcEnergy())
                else:
                    ff = AllChem.UFFGetMoleculeForceField(mol_h, confId=cid)
                    ff.Minimize(maxIts=200)
                    e_kcal = float(ff.CalcEnergy())
                if math.isfinite(e_kcal):
                    energies.append((cid, e_kcal))
            except Exception:
                continue
        if len(energies) < 2:
            continue
        energies.sort(key=lambda x: x[1])
        e_list = [round(e, 5) for _, e in energies]
        frag_entries.append(
            {
                "frag_id": f"spice2_frag_{f_idx:03d}",
                "non_iso": canonical_non_isomeric_smiles(mol_h),
                "iso": canonical_isomeric_smiles(mol_h),
                "mol_h": mol_h,
                "confs": energies,
                "energies_kcal": e_list,
            }
        )

    split_map = deterministic_group_split([f["frag_id"] for f in frag_entries], seed=seed, ratios=(0.8, 0.1, 0.1))
    molecules: List[Dict[str, Any]] = []
    tasks_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}

    for fe in frag_entries:
        sp = split_map[fe["frag_id"]]
        mol_h = fe["mol_h"]
        conf_records: List[Tuple[str, float]] = []
        for rank_i, (cid, e_kcal) in enumerate(fe["confs"]):
            m_single = Chem.Mol(mol_h)
            conf_copy = Chem.Conformer(mol_h.GetConformer(cid))
            m_single.RemoveAllConformers()
            m_single.AddConformer(conf_copy, assignId=True)
            mid = f"spice2__{fe['frag_id']}__c{rank_i:02d}"
            rec = extract_mol_record(
                m_single,
                mol_id=mid,
                benchmark="conformer_delta_e",
                group_id=fe["frag_id"],
                split=sp,
                smiles=fe["non_iso"],
                canonical_smi=fe["non_iso"],
                isomeric_smi=fe["iso"],
                metadata={
                    "energy_kcal": round(e_kcal, 5),
                    "encoder_conformer_energies_kcal": fe["energies_kcal"],
                },
            )
            # Store frozen MMFF94/UFF energies under encoder_conformer_energies_kcal (zero DFT leakage!)
            rec["encoder_conformer_energies_kcal"] = fe["energies_kcal"]
            molecules.append(rec)
            conf_records.append((mid, e_kcal))

        # Construct balanced conformer ranking pairs
        p_cnt = 0
        for i in range(len(conf_records)):
            for j in range(i + 1, len(conf_records)):
                mid_i, e_i = conf_records[i]
                mid_j, e_j = conf_records[j]
                if abs(e_i - e_j) < min_delta_e:
                    continue
                swap = (p_cnt % 2) == 1
                a_id, a_e, b_id, b_e = (mid_j, e_j, mid_i, e_i) if swap else (mid_i, e_i, mid_j, e_j)
                y_cls = 0 if a_e < b_e else 1  # 0 => A lower energy, 1 => B lower energy
                delta_e = round(a_e - b_e, 5)
                ans = "Conformer A" if y_cls == 0 else "Conformer B"
                tasks_by_split[sp].append(
                    {
                        "task_id": f"task__spice2__{fe['frag_id']}__p{p_cnt:03d}",
                        "benchmark": "conformer_delta_e",
                        "split": sp,
                        "group_id": fe["frag_id"],
                        "task_type": "pair_cls",
                        "mol_ids": [a_id, b_id],
                        "prompt_with_smiles": (
                            f"Two 3D conformers (Conformer A and Conformer B) share identical SMILES "
                            f"{fe['non_iso']}. Which conformer has the lower energy? Answer Conformer A or Conformer B."
                        ),
                        "prompt_blind": (
                            "Compare the 3D molecular embeddings of Conformer A and Conformer B. "
                            "Which conformer has the lower energy? Answer Conformer A or Conformer B."
                        ),
                        "target_value": y_cls,
                        "target_text": ans,
                        "metadata": {
                            "smiles": fe["non_iso"],
                            "energy_a_kcal": round(a_e, 5),
                            "energy_b_kcal": round(b_e, 5),
                            "pair_delta_e_kcal": delta_e,
                            "encoder_conformer_energies_kcal": fe["energies_kcal"],
                        },
                    }
                )
                p_cnt += 1
                if p_cnt >= 6:
                    break
            if p_cnt >= 6:
                break

    return write_benchmark_bundle(
        out_dir,
        "spice2_conformers",
        molecules,
        tasks_by_split,
        extra_meta={"num_fragments": len(frag_entries), "num_conformers": num_conformers},
    )


# ---------------------------------------------------------------------------
# Benchmark 9: chem_instruct (Physics-Grounded CoT + Optional HF Mol-LLaMA/SMolInstruct)
# ---------------------------------------------------------------------------


def build_chem_instruct(
    out_dir: Path,
    cache_dir: Path,
    *,
    seed: int = 42,
    max_samples: int = 2000,
    try_hf_download: bool = True,
) -> Dict[str, Any]:
    """Build physics-grounded chain-of-thought instruction dataset (`chem_instruct`).

    Combines deterministic physics-grounded CoT templates (referencing conformer energies,
    chirality, dipole moment, and electrophilic aromatic substitution sites) with optional
    online subsets from HuggingFace `Mol-LLaMA-Instruct` / `SMolInstruct`.
    """
    Chem, _, _, _ = _import_rdkit()

    raw_items: List[Dict[str, Any]] = []

    # 1. Deterministic physics-grounded CoT seeds (always available offline!)
    cot_seeds = [
        (
            "C[C@H](O)F",
            "Analyze the 3D stereochemistry and dipole polarity of this molecule.",
            "<think>The tetrahedral carbon carries four distinct substituents (-F, -OH, -CH3, -H). "
            "Evaluating the 3D right-handed local frame triple product gives the (R) CIP priority ordering "
            "F > OH > CH3 > H, while the C-F and C-O polar bonds create a strong molecular dipole.</think>"
            "<answer>R</answer>",
        ),
        (
            "C[C@@H](O)F",
            "Analyze the 3D stereochemistry and dipole polarity of this molecule.",
            "<think>Under mirror inversion of the 3D coordinates, the parity-odd triple product flips sign "
            "while all interatomic bond lengths and dipole magnitude remain invariant, assigning the (S) configuration.</think>"
            "<answer>S</answer>",
        ),
        (
            "c1ccncc1",
            "Predict the preferred electrophilic aromatic substitution (EAS) position on this heteroaromatic ring.",
            "<think>Pyridine's ring nitrogen withdraws electron density inductively and by resonance, strongly "
            "deactivating the ortho (C2/C6) and para (C4) carbons; thus electrophilic attack favors the meta C3/C5 site.</think>"
            "<answer>meta (C3/C5)</answer>",
        ),
        (
            "c1ccoc1",
            "Predict the preferred electrophilic aromatic substitution (EAS) position on this heteroaromatic ring.",
            "<think>In furan, attack at the alpha (C2/C5) carbon generates a resonance-stabilized Wheland intermediate "
            "with three contributing structures versus two for beta (C3/C4) attack.</think>"
            "<answer>alpha (C2/C5)</answer>",
        ),
        (
            "CCCC",
            "Compare the antiperiplanar and gauche conformers of n-butane.",
            "<think>The anti conformer (dihedral 180 deg) minimizes steric repulsion between terminal methyl groups, "
            "lying roughly 0.8-0.9 kcal/mol lower in energy than the gauche (+/-60 deg) conformers.</think>"
            "<answer>anti conformer</answer>",
        ),
        (
            "O=C(O)[C@H](N)C",
            "Determine the 3D stereochemistry and functional polarity of alanine.",
            "<think>Priority at the alpha carbon is -NH2 > -COOH > -CH3 > -H. From the 3D spatial orientation "
            "the stereocenter has the (S) / L-alanine configuration with strong zwitterionic dipole character.</think>"
            "<answer>S</answer>",
        ),
    ]
    for idx, (smi, prompt, ans) in enumerate(cot_seeds):
        raw_items.append({"id": f"cot_phys_{idx:04d}", "smiles": smi, "prompt": prompt, "answer": ans, "source": "physics_cot"})

    # 2. Optional online HuggingFace Mol-LLaMA-Instruct / SMolInstruct augmentation
    if try_hf_download and len(raw_items) < max_samples:
        try:
            from datasets import load_dataset  # type: ignore

            for hf_repo in ("DongkiKim/Mol-LLaMA-Instruct", "osunlp/SMolInstruct"):
                try:
                    ds = load_dataset(hf_repo, split="train", streaming=True)
                    taken = 0
                    for row in ds:
                        smi = row.get("smiles") or row.get("SMILES") or row.get("input_smiles") or ""
                        q = row.get("instruction") or row.get("question") or row.get("input") or ""
                        a = row.get("output") or row.get("answer") or ""
                        if not (smi and q and a):
                            continue
                        raw_items.append(
                            {
                                "id": f"hf_{hf_repo.split('/')[-1]}_{taken:05d}",
                                "smiles": str(smi),
                                "prompt": str(q),
                                "answer": str(a),
                                "source": hf_repo,
                            }
                        )
                        taken += 1
                        if taken >= min(500, max_samples - len(raw_items)):
                            break
                except Exception:
                    continue
        except Exception:
            pass

    parsed: List[Dict[str, Any]] = []
    for item in raw_items[:max_samples]:
        m_base = Chem.MolFromSmiles(item["smiles"])
        if m_base is None:
            continue
        m_3d = embed_3d_deterministic(m_base, seed=deterministic_int_seed(f"chem_instruct:{item['id']}", seed))
        if m_3d is None:
            continue
        non_iso = _strip_all_stereo_smiles(m_3d)
        iso = canonical_isomeric_smiles(m_3d)
        scaf = murcko_scaffold_or_smiles(m_3d)
        parsed.append(
            {
                **item,
                "mol_3d": m_3d,
                "non_iso": non_iso,
                "iso": iso,
                "group_id": f"instruct::{scaf}",
            }
        )

    split_map = deterministic_group_split([p["group_id"] for p in parsed], seed=seed, ratios=(0.8, 0.1, 0.1))
    molecules: List[Dict[str, Any]] = []
    tasks_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}

    for p in parsed:
        sp = split_map[p["group_id"]]
        mid = f"chem_instruct__{p['id']}"
        molecules.append(
            extract_mol_record(
                p["mol_3d"],
                mol_id=mid,
                benchmark="chem_instruct",
                group_id=p["group_id"],
                split=sp,
                smiles=p["non_iso"],
                canonical_smi=p["non_iso"],
                isomeric_smi=p["iso"],
                metadata={"source": p["source"]},
            )
        )
        tasks_by_split[sp].append(
            {
                "task_id": f"task__{mid}",
                "benchmark": "chem_instruct",
                "split": sp,
                "group_id": p["group_id"],
                "task_type": "instruction_cot",
                "mol_ids": [mid],
                "prompt_with_smiles": f"Molecule (SMILES: {p['non_iso']}). {p['prompt']}",
                "prompt_blind": f"Using the 3D molecular embeddings: {p['prompt']}",
                "target_value": None,
                "target_text": p["answer"],
                "metadata": {"source": p["source"], "smiles": p["non_iso"]},
            }
        )

    return write_benchmark_bundle(
        out_dir,
        "chem_instruct",
        molecules,
        tasks_by_split,
        extra_meta={"num_samples": len(parsed)},
    )


# ---------------------------------------------------------------------------
# Unified Orchestrator & Loader Helpers
# ---------------------------------------------------------------------------


def resolve_benchmark_list(spec: Sequence[str]) -> List[str]:
    names: List[str] = []
    for item in spec:
        for tok in item.split(","):
            tok = tok.strip().lower()
            if not tok:
                continue
            if tok == "all":
                for b in ALL_BENCHMARKS:
                    if b not in names:
                        names.append(b)
            elif tok == "all_v2":
                for b in EXTENDED_BENCHMARKS:
                    if b not in names:
                        names.append(b)
            else:
                resolved = BENCHMARK_ALIASES.get(tok, tok)
                if resolved not in EXTENDED_BENCHMARKS:
                    raise ValueError(
                        f"Unknown benchmark '{tok}'. Choose 'all', 'all_v2', or from {EXTENDED_BENCHMARKS}"
                    )
                if resolved not in names:
                    names.append(resolved)
    return names


def build_benchmarks(
    out_dir: Path,
    benchmarks: Sequence[str],
    *,
    cache_dir: Optional[Path] = None,
    seed: int = 42,
    min_delta_e: float = 0.25,
    max_pairs_per_fragment: int = 12,
    max_chiral_pairs: int = 2000,
    max_biaryl_pairs: int = 250,
    max_qm9_mols: int = 6000,
    moleculeace_targets: Optional[Sequence[str]] = None,
    moleculeace_all_targets: bool = False,
    max_moleculeace_per_target: Optional[int] = None,
    include_chidek: bool = True,
) -> Dict[str, Any]:
    """Build requested benchmarks and emit unified manifest.json with SHA-256 checksums."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_cache = Path(cache_dir) if cache_dir is not None else (out_dir / "_raw_cache")
    raw_cache.mkdir(parents=True, exist_ok=True)

    resolved = resolve_benchmark_list(benchmarks)
    manifest_path = out_dir / "manifest.json"
    existing_manifest: Dict[str, Any] = {}
    if manifest_path.exists():
        try:
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            existing_manifest = {}

    bench_summaries: Dict[str, Any] = dict(existing_manifest.get("benchmarks", {}))

    for bench in resolved:
        t0 = time.time()
        if bench == "conformer_delta_e":
            summary = build_conformer_delta_e(
                out_dir,
                raw_cache,
                seed=seed,
                min_delta_e=min_delta_e,
                max_pairs_per_fragment=max_pairs_per_fragment,
            )
        elif bench == "chiral_mirror":
            summary = build_chiral_mirror(
                out_dir, raw_cache, seed=seed, max_chiral_pairs=max_chiral_pairs
            )
        elif bench == "chiral_axial":
            summary = build_chiral_axial(
                out_dir,
                raw_cache,
                seed=seed,
                max_biaryl_pairs=max_biaryl_pairs,
                include_chidek=include_chidek,
            )
        elif bench == "qm9_electronic":
            summary = build_qm9_electronic(
                out_dir, raw_cache, seed=seed, max_qm9_mols=max_qm9_mols
            )
        elif bench == "regiosqm":
            summary = build_regiosqm(out_dir, raw_cache, seed=seed)
        elif bench == "moleculeace":
            summary = build_moleculeace(
                out_dir,
                raw_cache,
                seed=seed,
                targets=moleculeace_targets,
                all_targets=moleculeace_all_targets,
                max_per_target=max_moleculeace_per_target,
            )
        elif bench == "seechem_3d":
            summary = build_seechem_3d(out_dir, raw_cache, seed=seed)
        elif bench == "spice2_conformers":
            summary = build_spice2_conformers(out_dir, raw_cache, seed=seed, min_delta_e=min_delta_e)
        elif bench == "chem_instruct":
            summary = build_chem_instruct(out_dir, raw_cache, seed=seed)
        else:
            raise ValueError(f"Unhandled benchmark: {bench}")

        summary["build_seconds"] = round(time.time() - t0, 2)
        bench_summaries[bench] = summary

    all_passed = all(
        b.get("overlap_checks", {}).get("passed", False) for b in bench_summaries.values()
    )
    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "zero_leakage_all_passed": all_passed,
        "benchmarks": bench_summaries,
        "totals": {
            "num_benchmarks": len(bench_summaries),
            "num_molecules": sum(b["num_molecules"] for b in bench_summaries.values()),
            "train_tasks": sum(b["task_counts"]["train"] for b in bench_summaries.values()),
            "val_tasks": sum(b["task_counts"]["val"] for b in bench_summaries.values()),
            "test_tasks": sum(b["task_counts"]["test"] for b in bench_summaries.values()),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Wrote unified manifest to %s", manifest_path)
    return manifest


def load_benchmark(
    data_dir: Path | str, benchmark: str
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    """Convenience loader for encoders.py / train.py / eval_suite.py.

    Returns (molecules_by_id, tasks_by_split).
    """
    bdir = Path(data_dir) / benchmark
    mols = {m["mol_id"]: m for m in read_jsonl(bdir / "molecules.jsonl")}
    tasks = {
        split: read_jsonl(bdir / f"tasks_{split}.jsonl")
        for split in ("train", "val", "test")
    }
    return mols, tasks


# ---------------------------------------------------------------------------
# Lightweight Pure-Python (+ Optional RDKit) Self-Test Mode
# ---------------------------------------------------------------------------


def run_self_test(seed: int = 42) -> Dict[str, Any]:
    """Run fast local verification with zero external downloads or heavy compute."""
    report: Dict[str, Any] = {"seed": seed, "checks": {}}

    # 1. Deterministic group splitting & zero-leakage checks
    groups = [f"group_{i:03d}" for i in range(100)]
    split_a = deterministic_group_split(groups, seed=seed)
    split_b = deterministic_group_split(groups, seed=seed)
    assert split_a == split_b, "Deterministic split not reproducible!"
    counts = {s: sum(1 for v in split_a.values() if v == s) for s in ("train", "val", "test")}
    assert counts == {"train": 80, "val": 10, "test": 10}, f"Unexpected split counts: {counts}"

    strat_map = stratified_train_val_split(
        {f"g{i}": (i % 2) for i in range(40)}, seed=seed, val_ratio=0.1
    )
    assert sum(1 for v in strat_map.values() if v == "val") == 4
    report["checks"]["deterministic_splits"] = "passed"

    # 2. Exact mirror reflection (z -> -z) O(3) isometry + dihedral parity flip check
    # Construct a twisted 4-atom chiral dihedral (+75 deg) and mirror it
    theta = math.radians(75.0)
    p0 = [1.0, 0.0, 0.0]
    p1 = [0.0, 0.0, 0.0]
    p2 = [0.0, 0.0, 1.5]
    p3 = [math.cos(theta), math.sin(theta), 1.5]
    coords_p = [p0, p1, p2, p3]
    coords_m = [[x, y, -z] for x, y, z in coords_p]

    dist_err = pairwise_distance_max_diff(coords_p, coords_m)
    phi_p = dihedral_deg_from_coords(*coords_p)
    phi_m = dihedral_deg_from_coords(*coords_m)
    assert dist_err < 1e-12, f"Mirror distance error too large: {dist_err}"
    assert abs(phi_p - 75.0) < 1e-6 and abs(phi_m + 75.0) < 1e-6, (
        f"Dihedral flip failed: phi_p={phi_p}, phi_m={phi_m}"
    )
    report["checks"]["mirror_isometry_and_dihedral_flip"] = {
        "passed": True,
        "dist_err": dist_err,
        "phi_p": round(phi_p, 6),
        "phi_m": round(phi_m, 6),
    }

    # 3. End-to-end JSONL bundle write, schema validation, overlap check, & reload
    with tempfile.TemporaryDirectory(prefix="quvis_selftest_") as tmp:
        out_dir = Path(tmp)
        mols: List[Dict[str, Any]] = []
        tasks: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
        sm = deterministic_group_split([f"mol_{i}" for i in range(10)], seed=seed)
        for i in range(10):
            gid = f"mol_{i}"
            sp = sm[gid]
            mid_r = f"chiral_mirror__{gid}__R"
            mid_s = f"chiral_mirror__{gid}__S"
            for mid, partner, cip, val, crds in (
                (mid_r, mid_s, "R", 0, coords_p),
                (mid_s, mid_r, "S", 1, coords_m),
            ):
                mols.append(
                    {
                        "mol_id": mid,
                        "benchmark": "chiral_mirror",
                        "group_id": gid,
                        "split": sp,
                        "smiles": "CC(O)F",
                        "canonical_smiles": "CC(O)F",
                        "isomeric_smiles": "C[C@H](O)F" if cip == "R" else "C[C@@H](O)F",
                        "atoms": ["C", "C", "O", "F"],
                        "atomic_numbers": [6, 6, 8, 9],
                        "coords": crds,
                        "formal_charge": 0,
                        "num_atoms": 4,
                        "num_heavy_atoms": 4,
                        "metadata": {"cip_label": cip, "mirror_partner_id": partner},
                    }
                )
                tasks[sp].append(
                    {
                        "task_id": f"task__{mid}",
                        "benchmark": "chiral_mirror",
                        "split": sp,
                        "group_id": gid,
                        "task_type": "binary_cls",
                        "mol_ids": [mid],
                        "prompt_with_smiles": "Determine R or S for non-isomeric SMILES CC(O)F.",
                        "prompt_blind": "Determine R or S from 3D embeddings.",
                        "target_value": val,
                        "target_text": cip,
                        "metadata": {"mirror_partner_id": partner},
                    }
                )
        summary = write_benchmark_bundle(
            out_dir, "chiral_mirror", mols, tasks, forbid_stereo_smiles=True
        )
        assert summary["overlap_checks"]["passed"] is True
        reloaded_mols, reloaded_tasks = load_benchmark(out_dir, "chiral_mirror")
        assert len(reloaded_mols) == 20
        assert sum(len(v) for v in reloaded_tasks.values()) == 20
        report["checks"]["jsonl_bundle_and_zero_leakage"] = "passed"

    # 4. Optional RDKit check (runs automatically if rdkit is installed, e.g. on Colab)
    try:
        Chem, _, _, _ = _import_rdkit()
        mol_r = embed_3d_deterministic(Chem.MolFromSmiles("F[C@H](Cl)Br"), seed=seed)
        assert mol_r is not None
        Chem.AssignStereochemistryFrom3D(mol_r, replaceExistingTags=True)
        c_r = Chem.FindMolChiralCenters(mol_r, includeUnassigned=False, useLegacyImplementation=False)
        mol_s = mirror_mol_z(mol_r)
        c_s = Chem.FindMolChiralCenters(mol_s, includeUnassigned=False, useLegacyImplementation=False)
        assert len(c_r) == 1 and len(c_s) == 1 and c_r[0][1] != c_s[0][1]

        bi_mols, bi_tasks, bi_stats = _build_biaryl_atropisomer_pairs(seed=seed, max_pairs=3)
        assert bi_stats["biaryl_pairs_built"] == 3 and len(bi_mols) == 6
        report["checks"]["rdkit_chiral_and_biaryl"] = {
            "passed": True,
            "chiral_flip": f"{c_r[0][1]}->{c_s[0][1]}",
            "biaryl_pairs_built": bi_stats["biaryl_pairs_built"],
        }
    except ImportError:
        report["checks"]["rdkit_chiral_and_biaryl"] = "skipped (rdkit not installed locally)"

    report["status"] = "ALL_PASSED"
    return report


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m quvis_mol.datasets",
        description="Build deterministic, zero-leakage molecular 3D benchmarks for QuVis-Mol.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/processed"),
        help="Output directory for molecules.jsonl, tasks_{train,val,test}.jsonl, and manifest.json.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Directory for caching raw downloaded archives/repos (default: <out-dir>/_raw_cache).",
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=["all"],
        help=(
            "Benchmarks to build: 'all' or any subset of "
            + ", ".join(ALL_BENCHMARKS)
            + " (comma- or space-separated)."
        ),
    )
    parser.add_argument("--seed", type=int, default=42, help="Global deterministic random seed.")
    parser.add_argument(
        "--min-delta-e",
        type=float,
        default=0.25,
        help="Minimum |Delta E| (kcal/mol) for TorsionNet500 conformer pairs (default: 0.25).",
    )
    parser.add_argument(
        "--max-pairs-per-fragment",
        type=int,
        default=12,
        help="Max conformer pairs sampled per TorsionNet500 fragment (default: 12).",
    )
    parser.add_argument(
        "--max-chiral-pairs",
        type=int,
        default=2000,
        help="Max unique single-stereocenter parent molecules for chiral_mirror (default: 2000 -> 4000 mols).",
    )
    parser.add_argument(
        "--max-biaryl-pairs",
        type=int,
        default=250,
        help="Max synthetic biaryl atropisomer mirror pairs for chiral_axial (default: 250 -> 500 mols).",
    )
    parser.add_argument(
        "--max-qm9-mols",
        type=int,
        default=6000,
        help="Deterministic subset size for qm9_electronic (default: 6000).",
    )
    parser.add_argument(
        "--moleculeace-targets",
        type=str,
        default=",".join(DEFAULT_MOLECULEACE_TARGETS),
        help=(
            "Comma-separated MoleculeACE target names (or 'auto' for top-6 highest-cliff targets). "
            f"Default: {','.join(DEFAULT_MOLECULEACE_TARGETS)}"
        ),
    )
    parser.add_argument(
        "--moleculeace-all-targets",
        action="store_true",
        help="Build all 30 official MoleculeACE ChEMBL targets (overrides --moleculeace-targets).",
    )
    parser.add_argument(
        "--max-moleculeace-per-target",
        type=int,
        default=None,
        help="Optional cap on molecules per MoleculeACE target (default: None = full target).",
    )
    parser.add_argument(
        "--skip-chidek",
        action="store_true",
        help="Skip ChiDeK download in chiral_axial (build only synthetic biaryl atropisomer pairs).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run lightweight local self-test (no downloads or heavy compute) and exit.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.self_test:
        report = run_self_test(seed=args.seed)
        print(json.dumps(report, indent=2))
        return 0

    ace_targets = [t.strip() for t in args.moleculeace_targets.split(",") if t.strip()]
    manifest = build_benchmarks(
        out_dir=args.out_dir,
        benchmarks=args.benchmarks,
        cache_dir=args.cache_dir,
        seed=args.seed,
        min_delta_e=args.min_delta_e,
        max_pairs_per_fragment=args.max_pairs_per_fragment,
        max_chiral_pairs=args.max_chiral_pairs,
        max_biaryl_pairs=args.max_biaryl_pairs,
        max_qm9_mols=args.max_qm9_mols,
        moleculeace_targets=ace_targets,
        moleculeace_all_targets=args.moleculeace_all_targets,
        max_moleculeace_per_target=args.max_moleculeace_per_target,
        include_chidek=not args.skip_chidek,
    )
    print(json.dumps(manifest["totals"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
