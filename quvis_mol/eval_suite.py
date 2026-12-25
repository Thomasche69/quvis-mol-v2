"""Comprehensive Evaluation Suite & Mandatory Anti-Illusion Controls for `QuVis-Mol`.

Evaluates any trained checkpoint (`fast_probe` or `llm_full`) across every
benchmark test split:
  - `conformer_delta_e` : Accuracy, AUROC, Delta-E MAE (kcal/mol), Spearman rho
  - `chiral_mirror`     : Accuracy, AUROC, Mirror Consistency Rate, Both-Correct Rate
  - `chiral_axial`      : Accuracy, AUROC, Mirror Consistency Rate, Both-Correct Rate
  - `qm9_electronic`    : MAE per property (mu, homo, lumo, gap, alpha) + Standardized Mean MAE
  - `regiosqm`          : Top-1 & Top-2 reactive-site accuracy
  - `moleculeace`       : Overall RMSE, RMSE_cliff (cliff_mol == 1), RMSE_noncliff,
                          and per-target breakdown

Automatically executes ALL Anti-Illusion Controls on the exact same test set:
  1. `clean`   (both `with_smiles` and `blind` prompts)
  2. `shuffle` (global within-benchmark derangement of molecular embeddings while keeping
               prompt text 100% identical -> computes `drop_shuffle`)
  3. `zero`    (molecular embeddings strictly zeroed -> computes `drop_zero`)
  4. Optional `random_gaussian` inference perturbation

Writes:
  - `$RUN_DIR/metrics.json`: factory-compliant flat dict of strictly finite floats
  - `$RUN_DIR/results/<run_tag>.json`: detailed summary + per-target + per-instance
    predictions ready for `tools/stats.py` bootstrap CIs & paired permutation/t-tests.

CLI:
  python -m quvis_mol.eval_suite \\
      --checkpoint runs/exp/state/best.pt \\
      --data-dir data/processed \\
      --cache-dir data/cache \\
      --out-dir runs/exp \\
      --run-tag llm_quantum_vision_deepstack_s42
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from quvis_mol.model import (
    QM9_PROPERTIES,
    FeatureDims,
    ModelConfig,
    QuantumVisionLLM,
    canonical_benchmark,
    make_derangement,
    resolve_device_and_dtype,
)
from quvis_mol.train import (
    ALL_BENCHMARKS,
    FeatureCacheStore,
    MoleculeACEStats,
    QM9Stats,
    QuantumBatchCollator,
    QuantumMolDataset,
    _canonical_target_answer,
    atomic_write_json,
    load_task_records,
    parse_benchmark_list,
    parse_generated_answer,
    safe_auroc,
    safe_spearman,
    seed_everything,
)

logger = logging.getLogger("quvis.eval")

GENERATION_EVAL_BENCHMARKS = frozenset(
    {"conformer_delta_e", "chiral_mirror", "chiral_axial", "seechem_3d"}
)

# Metrics where LOWER is better (so degradation under perturbation = perturbed - clean)
LOWER_IS_BETTER_KEYS = frozenset(
    {
        "delta_e_mae",
        "std_mean_mae",
        "raw_mean_mae",
        "mae_mu",
        "mae_homo",
        "mae_lumo",
        "mae_gap",
        "mae_alpha",
        "rmse_overall",
        "rmse_cliff",
        "rmse_noncliff",
        "mean_target_rmse_cliff",
        "lm_nll",
        "perplexity",
    }
)


def _finite_float(val: Any, fallback: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else float(fallback)
    except Exception:
        return float(fallback)


# ---------------------------------------------------------------------------
# Benchmark Metric Computation from Per-Instance Predictions
# ---------------------------------------------------------------------------

def _compute_chiral_pair_metrics(instances: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """Compute exact Mirror Consistency Rate across matched (R, S) / (M, P) enantiomer pairs.

    Mirror Consistency Rate = fraction of opposite-label enantiomer pairs where the model
    predicts strictly opposite binary classes (`pred_1 != pred_2`). For any strictly
    E(3)-invariant encoder under blind / non-isomeric SMILES, this is mathematically 0.0.
    """
    by_pair: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for inst in instances:
        pid = inst.get("pair_id")
        if pid:
            by_pair[str(pid)].append(inst)

    n_pairs = 0
    n_consistent = 0
    n_both_correct = 0
    prob_gaps: List[float] = []

    for group in by_pair.values():
        if len(group) != 2:
            continue
        a, b = group[0], group[1]
        if int(a["y_true"]) == int(b["y_true"]):
            continue
        n_pairs += 1
        pred_a = int(a["y_pred"])
        pred_b = int(b["y_pred"])
        if pred_a != pred_b:
            n_consistent += 1
        if bool(a["correct"]) and bool(b["correct"]):
            n_both_correct += 1
        prob_gaps.append(abs(float(a["prob"]) - float(b["prob"])))

    if n_pairs == 0:
        return {
            "mirror_consistency_rate": 0.0,
            "mirror_both_correct_rate": 0.0,
            "mirror_prob_gap": 0.0,
            "n_mirror_pairs": 0.0,
        }
    return {
        "mirror_consistency_rate": float(n_consistent) / float(n_pairs),
        "mirror_both_correct_rate": float(n_both_correct) / float(n_pairs),
        "mirror_prob_gap": float(np.mean(prob_gaps)),
        "n_mirror_pairs": float(n_pairs),
    }


def compute_benchmark_metrics(
    benchmark: str,
    instances: Sequence[Dict[str, Any]],
    qm9_stats: QM9Stats,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
    """Compute summary metrics and optional per-target breakdown from instance records."""
    bm = canonical_benchmark(benchmark)
    per_target: Dict[str, Dict[str, float]] = {}

    if not instances:
        return {}, per_target

    if bm == "conformer_delta_e":
        y_cls = [float(x["y_true"]) for x in instances if x.get("y_true") is not None]
        probs = [float(x["prob"]) for x in instances if x.get("y_true") is not None]
        preds_cls = [1.0 if p >= 0.5 else 0.0 for p in probs]
        acc = float(np.mean([p == y for p, y in zip(preds_cls, y_cls)])) if y_cls else 0.5
        auroc = safe_auroc(y_cls, probs)

        de_true = [float(x["delta_e_true"]) for x in instances if x.get("delta_e_true") is not None and math.isfinite(float(x["delta_e_true"]))]
        de_pred = [float(x["delta_e_pred"]) for x in instances if x.get("delta_e_true") is not None and math.isfinite(float(x["delta_e_true"]))]
        if de_true:
            de_mae = float(np.mean(np.abs(np.asarray(de_pred) - np.asarray(de_true))))
            rho = safe_spearman(de_true, de_pred)
        else:
            de_mae, rho = 0.0, 0.0

        return (
            {
                "acc": _finite_float(acc),
                "auroc": _finite_float(auroc),
                "delta_e_mae": _finite_float(de_mae),
                "spearman_rho": _finite_float(rho),
                "n": float(len(instances)),
            },
            per_target,
        )

    if bm in ("chiral_mirror", "chiral_axial", "seechem_3d"):
        y_cls = [float(x["y_true"]) for x in instances]
        probs = [float(x["prob"]) for x in instances]
        acc = float(np.mean([bool(x["correct"]) for x in instances]))
        auroc = safe_auroc(y_cls, probs)
        pair_m = _compute_chiral_pair_metrics(instances)
        metrics = {
            "acc": _finite_float(acc),
            "auroc": _finite_float(auroc),
            "mirror_consistency_rate": _finite_float(pair_m["mirror_consistency_rate"]),
            "mirror_both_correct_rate": _finite_float(pair_m["mirror_both_correct_rate"]),
            "mirror_prob_gap": _finite_float(pair_m["mirror_prob_gap"]),
            "n": float(len(instances)),
        }
        return metrics, per_target

    if bm == "chem_instruct":
        nlls = [float(x["lm_nll"]) for x in instances if x.get("lm_nll") is not None and math.isfinite(float(x["lm_nll"]))]
        mean_nll = float(np.mean(nlls)) if nlls else 0.0
        ppl = float(math.exp(min(mean_nll, 20.0)))
        return (
            {
                "lm_nll": _finite_float(mean_nll),
                "perplexity": _finite_float(ppl),
                "n": float(len(instances)),
            },
            per_target,
        )

    if bm == "qm9_electronic":
        metrics = {"n": float(len(instances))}
        raw_maes: List[float] = []
        std_maes: List[float] = []
        for prop in QM9_PROPERTIES:
            errs = [
                abs(float(x["y_pred"][prop]) - float(x["y_true"][prop]))
                for x in instances
                if prop in x.get("y_true", {}) and prop in x.get("y_pred", {})
            ]
            if errs:
                finite_errs = [e for e in errs if math.isfinite(e)]
                mae_p = float(np.mean(finite_errs)) if finite_errs else 999.0
                metrics[f"mae_{prop}"] = _finite_float(mae_p, fallback=999.0)
                raw_maes.append(mae_p)
                std_maes.append(mae_p / max(qm9_stats.stds.get(prop, 1.0), 1e-6))
        metrics["raw_mean_mae"] = _finite_float(np.mean(raw_maes) if raw_maes else 999.0, fallback=999.0)
        metrics["std_mean_mae"] = _finite_float(np.mean(std_maes) if std_maes else 999.0, fallback=999.0)
        return metrics, per_target

    if bm == "regiosqm":
        top1 = float(np.mean([1.0 if x["top1_correct"] else 0.0 for x in instances]))
        top2 = float(np.mean([1.0 if x["top2_correct"] else 0.0 for x in instances]))
        return (
            {
                "top1_acc": _finite_float(top1),
                "top2_acc": _finite_float(top2),
                "n": float(len(instances)),
            },
            per_target,
        )

    if bm == "moleculeace":
        yt = np.asarray([float(x["y_true"]) for x in instances], dtype=np.float64)
        yp = np.asarray([float(x["y_pred"]) for x in instances], dtype=np.float64)
        cliff = np.asarray([int(x.get("cliff_mol", 0)) for x in instances], dtype=np.int64)

        sq = (yp - yt) ** 2
        rmse_overall = float(np.sqrt(np.mean(sq))) if len(sq) else 0.0
        cm = cliff == 1
        ncm = cliff == 0
        rmse_cliff = float(np.sqrt(np.mean(sq[cm]))) if cm.any() else rmse_overall
        rmse_noncliff = float(np.sqrt(np.mean(sq[ncm]))) if ncm.any() else rmse_overall

        # Per-target breakdown across ChEMBL targets
        by_tgt: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for x in instances:
            by_tgt[str(x.get("target_name") or "unknown")].append(x)

        target_cliff_rmses: List[float] = []
        for tname in sorted(by_tgt.keys()):
            t_inst = by_tgt[tname]
            t_yt = np.asarray([float(x["y_true"]) for x in t_inst], dtype=np.float64)
            t_yp = np.asarray([float(x["y_pred"]) for x in t_inst], dtype=np.float64)
            t_cl = np.asarray([int(x.get("cliff_mol", 0)) for x in t_inst], dtype=np.int64)
            t_sq = (t_yp - t_yt) ** 2
            t_all = float(np.sqrt(np.mean(t_sq)))
            t_cm = t_cl == 1
            t_ncm = t_cl == 0
            t_cliff = float(np.sqrt(np.mean(t_sq[t_cm]))) if t_cm.any() else t_all
            t_noncliff = float(np.sqrt(np.mean(t_sq[t_ncm]))) if t_ncm.any() else t_all
            per_target[tname] = {
                "rmse_overall": _finite_float(t_all),
                "rmse_cliff": _finite_float(t_cliff),
                "rmse_noncliff": _finite_float(t_noncliff),
                "n": float(len(t_inst)),
                "n_cliff": float(int(t_cm.sum())),
            }
            if t_cm.any():
                target_cliff_rmses.append(t_cliff)

        mean_tgt_cliff = float(np.mean(target_cliff_rmses)) if target_cliff_rmses else rmse_cliff
        return (
            {
                "rmse_overall": _finite_float(rmse_overall),
                "rmse_cliff": _finite_float(rmse_cliff),
                "rmse_noncliff": _finite_float(rmse_noncliff),
                "mean_target_rmse_cliff": _finite_float(mean_tgt_cliff),
                "n": float(len(instances)),
                "n_cliff": float(int(cm.sum())),
            },
            per_target,
        )

    return {}, per_target


# ---------------------------------------------------------------------------
# Single-Condition Inference Runner
# ---------------------------------------------------------------------------

def _build_global_shuffle_mol_ids(
    records: Sequence[Dict[str, Any]],
    seed: int,
) -> List[List[str]]:
    """Create a deterministic global within-benchmark derangement of `mol_ids`.

    Guarantees `perm[i] != i` even at batch_size=1 and guarantees pair benchmarks
    receive genuine pair embeddings from a DIFFERENT fragment/sample.
    """
    n = len(records)
    orig_mols: List[List[str]] = [
        list(r.get("mol_ids") or ([str(r["mol_id"])] if "mol_id" in r else []))
        for r in records
    ]
    if n <= 1:
        return orig_mols

    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = make_derangement(n, generator=gen)
    # Extra guard: if permuted sample happens to share identical mol_ids[0], rotate forward
    out: List[List[str]] = []
    for i, j in enumerate(perm):
        cand = orig_mols[j]
        if cand == orig_mols[i] and n > 2:
            for offset in range(1, n):
                alt = orig_mols[(j + offset) % n]
                if alt != orig_mols[i]:
                    cand = alt
                    break
        out.append(cand)
    return out


@torch.no_grad()
def evaluate_benchmark_condition(
    model: QuantumVisionLLM,
    benchmark: str,
    records: Sequence[Dict[str, Any]],
    cache: FeatureCacheStore,
    qm9_stats: QM9Stats,
    target_vocab: Dict[str, int],
    prompt_mode: str,
    control: str,
    batch_size: int,
    max_seq_len: int,
    seed: int,
    dtype_amp: torch.dtype,
    use_amp: bool,
    moleculeace_stats: Optional[MoleculeACEStats] = None,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]], List[Dict[str, Any]]]:
    """Evaluate one `(benchmark, prompt_mode, control)` cell on the exact test records."""
    bm = canonical_benchmark(benchmark)
    device = next(model.heads.parameters()).device

    # For `shuffle`, apply global within-benchmark derangement of `mol_ids` (text prompt 100% unchanged!)
    mol_id_override: Optional[List[List[str]]] = None
    model_perturb = "none"
    if control == "shuffle":
        if len(records) >= 2:
            mol_id_override = _build_global_shuffle_mol_ids(records, seed=seed + 9137)
        else:
            model_perturb = "shuffle"
    elif control == "zero":
        model_perturb = "zero"
    elif control == "random_gaussian":
        model_perturb = "random_gaussian"
    elif control == "clean":
        model_perturb = "none"
    else:
        raise ValueError(f"Unknown control condition {control!r}")

    ds = QuantumMolDataset(
        records=records,
        cache=cache,
        prompt_mode=prompt_mode,
        qm9_stats=qm9_stats,
        target_vocab=target_vocab,
        mol_id_override=mol_id_override,
        seed=seed,
        moleculeace_stats=moleculeace_stats,
    )
    collator = QuantumBatchCollator(
        mode=model.mode,
        tokenizer=model.tokenizer,
        max_seq_len=max_seq_len,
        include_targets_in_lm=(bm == "chem_instruct"),
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collator,
        pin_memory=(device.type == "cuda"),
    )

    instances: List[Dict[str, Any]] = []
    perturb_gen = torch.Generator(device="cpu").manual_seed(seed + 4242)
    condition_name = f"{control}_{prompt_mode}"

    model.eval()
    amp_device = "cuda" if device.type == "cuda" else "cpu"
    try:
        for batch in loader:
            with torch.amp.autocast(device_type=amp_device, dtype=dtype_amp, enabled=use_amp):
                out = model(
                    batch,
                    perturb_mode=model_perturb,
                    generator=perturb_gen,
                )
            model.clear_bridge_context()

            bpred = out["preds_by_benchmark"].get(bm)
            if bpred is None:
                continue
            idxs = bpred["indices"]
            targets = batch["targets"]

            if bm == "conformer_delta_e":
                probs = torch.sigmoid(bpred["logits"]).cpu().numpy()
                de_preds = bpred["delta_e"].cpu().numpy()
                y_cls = targets["y_cls"][idxs].numpy()
                y_reg = targets["y_reg"][idxs].numpy()
                for loc, i in enumerate(idxs):
                    prob = float(probs[loc])
                    yt = int(round(float(y_cls[loc]))) if math.isfinite(float(y_cls[loc])) else None
                    yp = 1 if prob >= 0.5 else 0
                    de_t = float(y_reg[loc]) if math.isfinite(float(y_reg[loc])) else None
                    de_p = float(de_preds[loc])
                    instances.append(
                        {
                            "sample_id": batch["task_ids"][i],
                            "benchmark": bm,
                            "condition": condition_name,
                            "prompt_mode": prompt_mode,
                            "control": control,
                            "mol_ids": batch["mol_ids"][i],
                            "y_true": yt,
                            "y_pred": yp,
                            "prob": round(prob, 6),
                            "correct": bool(yt is not None and yp == yt),
                            "delta_e_true": round(de_t, 6) if de_t is not None else None,
                            "delta_e_pred": round(de_p, 6),
                            "delta_e_abs_err": round(abs(de_p - de_t), 6) if de_t is not None else None,
                        }
                    )

            elif bm in ("chiral_mirror", "chiral_axial", "seechem_3d"):
                probs = torch.sigmoid(bpred["logits"]).cpu().numpy()
                y_cls = targets["y_cls"][idxs].numpy()
                for loc, i in enumerate(idxs):
                    prob = float(probs[loc])
                    yt = int(round(float(y_cls[loc])))
                    yp = 1 if prob >= 0.5 else 0
                    instances.append(
                        {
                            "sample_id": batch["task_ids"][i],
                            "benchmark": bm,
                            "condition": condition_name,
                            "prompt_mode": prompt_mode,
                            "control": control,
                            "mol_ids": batch["mol_ids"][i],
                            "pair_id": batch["pair_ids"][i],
                            "subset": batch["subsets"][i],
                            "y_true": yt,
                            "y_pred": yp,
                            "prob": round(prob, 6),
                            "correct": bool(yp == yt),
                        }
                    )

            elif bm == "chem_instruct":
                lm_nll_vec = out.get("lm_loss_per_sample")
                for loc, i in enumerate(idxs):
                    nll_val = float(lm_nll_vec[i].detach().cpu().item()) if lm_nll_vec is not None else 0.0
                    instances.append(
                        {
                            "sample_id": batch["task_ids"][i],
                            "benchmark": bm,
                            "condition": condition_name,
                            "prompt_mode": prompt_mode,
                            "control": control,
                            "mol_ids": batch["mol_ids"][i],
                            "lm_nll": round(nll_val, 6),
                        }
                    )

            elif bm == "qm9_electronic":
                pred_raw = qm9_stats.denormalize_tensor(bpred["preds"]).cpu().numpy()
                true_raw = targets["y_qm9_raw"][idxs].numpy()
                mask = targets["y_qm9_mask"][idxs].numpy()
                for loc, i in enumerate(idxs):
                    yt_dict: Dict[str, float] = {}
                    yp_dict: Dict[str, float] = {}
                    err_dict: Dict[str, float] = {}
                    for p_idx, prop in enumerate(QM9_PROPERTIES):
                        if bool(mask[loc, p_idx]):
                            t_v = float(true_raw[loc, p_idx])
                            p_v = float(pred_raw[loc, p_idx])
                            yt_dict[prop] = round(t_v, 6)
                            yp_dict[prop] = round(p_v, 6)
                            err_dict[prop] = round(abs(p_v - t_v), 6)
                    instances.append(
                        {
                            "sample_id": batch["task_ids"][i],
                            "benchmark": bm,
                            "condition": condition_name,
                            "prompt_mode": prompt_mode,
                            "control": control,
                            "mol_ids": batch["mol_ids"][i],
                            "y_true": yt_dict,
                            "y_pred": yp_dict,
                            "abs_errors": err_dict,
                        }
                    )

            elif bm == "regiosqm":
                logits = bpred["atom_logits"].cpu()
                cand_m = targets["candidate_mask"][idxs]
                n_a = logits.shape[1]
                # Align candidate mask safely even if shuffled molecule has different atom count
                if cand_m.shape[1] > n_a:
                    cand_m = cand_m[:, :n_a]
                elif cand_m.shape[1] < n_a:
                    cand_m = torch.cat(
                        [cand_m, torch.zeros((cand_m.shape[0], n_a - cand_m.shape[1]), dtype=torch.bool)],
                        dim=1,
                    )
                for loc, i in enumerate(idxs):
                    sites = list(batch["reactive_sites"][i])
                    site_set = set(sites)
                    row_logits = logits[loc]
                    row_cand = cand_m[loc]
                    if row_cand.any():
                        row_logits = row_logits.masked_fill(~row_cand, -1e9)
                    k_top = min(2, row_logits.shape[0])
                    top_idx = torch.topk(row_logits, k=k_top).indices.tolist()
                    t1_ok = bool(top_idx and top_idx[0] in site_set)
                    t2_ok = bool(any(idx_a in site_set for idx_a in top_idx))
                    instances.append(
                        {
                            "sample_id": batch["task_ids"][i],
                            "benchmark": bm,
                            "condition": condition_name,
                            "prompt_mode": prompt_mode,
                            "control": control,
                            "mol_ids": batch["mol_ids"][i],
                            "reactive_sites": sites,
                            "top2_pred": top_idx,
                            "top1_correct": t1_ok,
                            "top2_correct": t2_ok,
                        }
                    )

            elif bm == "moleculeace":
                preds = bpred["pred"].cpu().numpy()
                y_raw_t = targets.get("y_reg_raw", targets["y_reg"])[idxs].numpy()
                mstats = moleculeace_stats or MoleculeACEStats.identity()
                for loc, i in enumerate(idxs):
                    t_name = batch["target_names"][i]
                    yt = float(y_raw_t[loc])
                    yp = mstats.denormalize(float(preds[loc]), t_name)
                    instances.append(
                        {
                            "sample_id": batch["task_ids"][i],
                            "benchmark": bm,
                            "condition": condition_name,
                            "prompt_mode": prompt_mode,
                            "control": control,
                            "mol_ids": batch["mol_ids"][i],
                            "target_name": t_name,
                            "cliff_mol": int(batch["cliff_mols"][i]),
                            "y_true": round(yt, 6),
                            "y_pred": round(yp, 6),
                            "sq_error": round((yp - yt) ** 2, 6),
                            "abs_error": round(abs(yp - yt), 6),
                        }
                    )
    finally:
        model.clear_bridge_context()

    summary_metrics, per_target = compute_benchmark_metrics(bm, instances, qm9_stats=qm9_stats)
    return summary_metrics, per_target, instances


@torch.no_grad()
def evaluate_generation(
    model: QuantumVisionLLM,
    benchmark: str,
    records: Sequence[Dict[str, Any]],
    cache: FeatureCacheStore,
    qm9_stats: QM9Stats,
    target_vocab: Dict[str, int],
    *,
    batch_size: int = 8,
    max_seq_len: int = 384,
    max_new_tokens: int = 32,
    max_samples: int = 64,
    seed: int = 42,
) -> Dict[str, float]:
    """Run blind autoregressive `model.generate_text` under `clean` vs `zero` controls.

    Reports `gen_exact_acc`, `gen_mcr` (Mirror Consistency Rate across opposite-label pairs),
    and `gen_drop_zero` (`gen_exact_acc_clean - gen_exact_acc_zero`).
    """
    bm = canonical_benchmark(benchmark)
    if model.mode != "llm_full" or model.llm is None or model.tokenizer is None or not records:
        return {"gen_exact_acc": 0.0, "gen_mcr": 0.0, "gen_drop_zero": 0.0, "gen_n": 0.0}

    sub_records = list(records[:max_samples]) if max_samples > 0 else list(records)
    ds = QuantumMolDataset(
        records=sub_records,
        cache=cache,
        prompt_mode="blind",
        qm9_stats=qm9_stats,
        target_vocab=target_vocab,
        seed=seed,
    )
    collator = QuantumBatchCollator(
        mode=model.mode,
        tokenizer=model.tokenizer,
        max_seq_len=max_seq_len,
        include_targets_in_lm=False,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collator)

    model.eval()
    clean_correct: List[float] = []
    zero_correct: List[float] = []
    by_pair: Dict[str, List[Tuple[str, Optional[str]]]] = defaultdict(list)

    for batch in loader:
        clean_texts = model.generate_text(batch, max_new_tokens=max_new_tokens, perturb_mode="none", do_sample=False)
        zero_texts = model.generate_text(batch, max_new_tokens=max_new_tokens, perturb_mode="zero", do_sample=False)
        y_cls_t = batch["targets"]["y_cls"]
        for i in range(len(batch["benchmarks"])):
            yc = float(y_cls_t[i].item()) if math.isfinite(float(y_cls_t[i].item())) else None
            gold = _canonical_target_answer(batch["target_texts"][i], bm, y_cls=yc)
            pred_c, _ = parse_generated_answer(str(clean_texts[i]), bm)
            pred_z, _ = parse_generated_answer(str(zero_texts[i]), bm)
            clean_correct.append(1.0 if (gold is not None and pred_c == gold) else 0.0)
            zero_correct.append(1.0 if (gold is not None and pred_z == gold) else 0.0)
            pid = batch["pair_ids"][i]
            if pid and gold is not None:
                by_pair[str(pid)].append((gold, pred_c))

    acc_clean = float(np.mean(clean_correct)) if clean_correct else 0.0
    acc_zero = float(np.mean(zero_correct)) if zero_correct else 0.0
    mcr = 0.0
    # Gate gen_mcr strictly to chiral/mirror benchmarks (not conformer_delta_e multi-pair groups!)
    if bm in ("chiral_mirror", "chiral_axial", "seechem_3d"):
        n_pairs, n_cons = 0, 0
        for grp in by_pair.values():
            if len(grp) == 2 and grp[0][0] != grp[1][0]:
                n_pairs += 1
                if grp[0][1] is not None and grp[1][1] is not None and grp[0][1] != grp[1][1]:
                    n_cons += 1
        mcr = float(n_cons) / float(n_pairs) if n_pairs > 0 else 0.0
    return {
        "gen_exact_acc": _finite_float(acc_clean),
        "gen_exact_acc_zero": _finite_float(acc_zero),
        "gen_mcr": _finite_float(mcr),
        "gen_drop_zero": _finite_float(acc_clean - acc_zero),
        "gen_n": float(len(clean_correct)),
    }


# ---------------------------------------------------------------------------
# Signed Drop Computation (Anti-Illusion Diagnostic)
# ---------------------------------------------------------------------------

def compute_control_drops(
    clean_metrics: Dict[str, float],
    perturbed_metrics: Dict[str, float],
) -> Dict[str, float]:
    """Compute signed causal-reliance drop (POSITIVE ALWAYS means performance degraded
    under perturbation, proving the model relied on the 3D quantum encoder!).
    """
    drops: Dict[str, float] = {}
    for key, clean_val in clean_metrics.items():
        if key in ("n", "n_cliff", "n_mirror_pairs"):
            continue
        if key not in perturbed_metrics:
            continue
        pert_val = perturbed_metrics[key]
        if key in LOWER_IS_BETTER_KEYS:
            # Lower is better -> degradation is (perturbed - clean) > 0
            drops[key] = _finite_float(pert_val - clean_val)
        else:
            # Higher is better -> degradation is (clean - perturbed) > 0
            drops[key] = _finite_float(clean_val - pert_val)
    return drops


# ---------------------------------------------------------------------------
# Full Evaluation Orchestrator
# ---------------------------------------------------------------------------

def load_model_from_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
    eff_dtype: Optional[str] = None,
    load_in_4bit: Optional[bool] = None,
    ckpt: Optional[Dict[str, Any]] = None,
) -> Tuple[QuantumVisionLLM, Dict[str, Any], QM9Stats, Dict[str, int]]:
    if ckpt is None:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_cfg = ModelConfig.from_dict(ckpt["model_config"])
    if eff_dtype is not None:
        model_cfg.dtype = eff_dtype
    else:
        _, resolved_dtype, _, _, _ = resolve_device_and_dtype(str(device), model_cfg.dtype)
        model_cfg.dtype = resolved_dtype
    if load_in_4bit is not None:
        model_cfg.load_in_4bit = bool(load_in_4bit)
    if device.type != "cuda":
        model_cfg.load_in_4bit = False
    qm9_stats = QM9Stats.from_dict(ckpt.get("qm9_stats", {})) if ckpt.get("qm9_stats") else QM9Stats.default()
    target_vocab = dict(ckpt.get("target_vocab", {"<unk>": 0}))

    model = QuantumVisionLLM(model_cfg)
    model.load_trainable_state_dict(ckpt["model_state"], strict=False)
    model.to(device)
    model.eval()
    return model, ckpt, qm9_stats, target_vocab


def run_evaluation(
    checkpoint_path: Path,
    data_dir: Path,
    cache_dir: Optional[Path],
    out_dir: Path,
    benchmarks: Optional[Sequence[str]] = None,
    run_tag: Optional[str] = None,
    batch_size: int = 16,
    max_seq_len: int = 384,
    prompt_modes: Sequence[str] = ("with_smiles", "blind"),
    controls: Sequence[str] = ("clean", "shuffle", "zero"),
    split: str = "test",
    seed: int = 42,
    metric_prefix: str = "",
    merge_metrics: bool = False,
    device_pref: str = "auto",
    load_in_4bit: Optional[bool] = None,
    eval_generation: bool = False,
    eval_gen_max_samples: int = 64,
    eval_gen_max_new_tokens: int = 32,
    existing_model: Optional[QuantumVisionLLM] = None,
    existing_cache: Optional[FeatureCacheStore] = None,
) -> Dict[str, Any]:
    """Run complete benchmark evaluation + all Anti-Illusion Controls and write outputs."""
    seed_everything(seed)
    ckpt_loaded = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    if existing_model is not None:
        device, eff_dtype, dtype_amp, use_amp, _ = resolve_device_and_dtype(
            device_pref, existing_model.cfg.dtype
        )
        existing_model.load_trainable_state_dict(ckpt_loaded["model_state"], strict=False)
        model = existing_model.to(device)
        model.eval()
        ckpt = ckpt_loaded
        qm9_stats = QM9Stats.from_dict(ckpt.get("qm9_stats", {})) if ckpt.get("qm9_stats") else QM9Stats.default()
        target_vocab = dict(ckpt.get("target_vocab", {"<unk>": 0}))
    else:
        saved_dtype = str(ckpt_loaded.get("model_config", {}).get("dtype", "bf16"))
        device, eff_dtype, dtype_amp, use_amp, _ = resolve_device_and_dtype(device_pref, saved_dtype)
        model, ckpt, qm9_stats, target_vocab = load_model_from_checkpoint(
            checkpoint_path, device, eff_dtype=eff_dtype, load_in_4bit=load_in_4bit, ckpt=ckpt_loaded
        )

    cfg = model.cfg
    moleculeace_stats = (
        MoleculeACEStats.from_dict(ckpt.get("moleculeace_stats"))
        if ckpt.get("moleculeace_stats")
        else MoleculeACEStats.identity()
    )
    active_bms = (
        parse_benchmark_list(benchmarks)
        if benchmarks
        else parse_benchmark_list(ckpt.get("benchmarks", ["all"]))
    )
    tag = run_tag or f"{cfg.mode}_{cfg.arm}_{cfg.bridge}_s{ckpt.get('seed', seed)}"

    if existing_cache is not None:
        cache = existing_cache
    else:
        cache = FeatureCacheStore()
        cache.load_molecules_jsonl(data_dir, active_bms)
        cache.load_cache_dir(cache_dir, active_bms, arm=cfg.arm)

    logger.info(
        "Evaluating %s | mode=%s arm=%s bridge=%s split=%s benchmarks=%s controls=%s prompts=%s",
        tag,
        cfg.mode,
        cfg.arm,
        cfg.bridge,
        split,
        active_bms,
        list(controls),
        list(prompt_modes),
    )

    nested_summary: Dict[str, Any] = {}
    per_target_all: Dict[str, Any] = {}
    all_instances: List[Dict[str, Any]] = []
    flat_metrics: Dict[str, float] = {}

    prefix = f"{metric_prefix.strip('_')}_" if metric_prefix.strip("_") else ""

    def _put_metric(name: str, val: Any) -> None:
        flat_metrics[f"{prefix}{name}"] = _finite_float(val)

    for bm in active_bms:
        records = load_task_records(data_dir, [bm], split=split)
        if not records:
            logger.warning("No %s records found for benchmark %s under %s; skipping.", split, bm, data_dir)
            continue

        nested_summary[bm] = {}
        per_target_all[bm] = {}

        for pm in prompt_modes:
            nested_summary[bm][pm] = {}
            per_target_all[bm][pm] = {}

            for ctrl in controls:
                t0 = time.time()
                m_dict, tgt_dict, inst_list = evaluate_benchmark_condition(
                    model=model,
                    benchmark=bm,
                    records=records,
                    cache=cache,
                    qm9_stats=qm9_stats,
                    target_vocab=target_vocab,
                    prompt_mode=pm,
                    control=ctrl,
                    batch_size=batch_size,
                    max_seq_len=max_seq_len,
                    seed=seed,
                    dtype_amp=dtype_amp,
                    use_amp=use_amp,
                    moleculeace_stats=moleculeace_stats,
                )
                nested_summary[bm][pm][ctrl] = m_dict
                if tgt_dict:
                    per_target_all[bm][pm][ctrl] = tgt_dict
                all_instances.extend(inst_list)

                for k, v in m_dict.items():
                    if k in ("n", "n_cliff", "n_mirror_pairs"):
                        continue
                    _put_metric(f"{bm}_{ctrl}_{pm}_{k}", v)

                logger.info(
                    "[%s | %s | %s] (%.1fs) %s",
                    bm,
                    pm,
                    ctrl,
                    time.time() - t0,
                    json.dumps({k: round(v, 4) for k, v in m_dict.items()}),
                )

            # Compute Anti-Illusion causal-reliance drops (`drop_shuffle`, `drop_zero`)
            clean_m = nested_summary[bm][pm].get("clean", {})
            for ctrl in ("shuffle", "zero", "random_gaussian"):
                if ctrl in nested_summary[bm][pm] and clean_m:
                    drops = compute_control_drops(clean_m, nested_summary[bm][pm][ctrl])
                    nested_summary[bm][pm][f"drop_{ctrl}"] = drops
                    for k, v in drops.items():
                        _put_metric(f"{bm}_drop_{ctrl}_{pm}_{k}", v)

        # Prompt-sensitivity gap: clean_with_smiles vs clean_blind
        if "with_smiles" in nested_summary[bm] and "blind" in nested_summary[bm]:
            c_ws = nested_summary[bm]["with_smiles"].get("clean", {})
            c_bl = nested_summary[bm]["blind"].get("clean", {})
            if c_ws and c_bl:
                prompt_gap = compute_control_drops(c_ws, c_bl)
                nested_summary[bm]["gap_smiles_minus_blind"] = prompt_gap
                for k, v in prompt_gap.items():
                    _put_metric(f"{bm}_gap_smiles_minus_blind_{k}", v)

        # Optional blind autoregressive generation evaluation (`clean` vs `zero`)
        if eval_generation and canonical_benchmark(bm) in GENERATION_EVAL_BENCHMARKS and model.mode == "llm_full":
            gen_m = evaluate_generation(
                model=model,
                benchmark=bm,
                records=records,
                cache=cache,
                qm9_stats=qm9_stats,
                target_vocab=target_vocab,
                batch_size=min(batch_size, 8),
                max_seq_len=max_seq_len,
                max_new_tokens=eval_gen_max_new_tokens,
                max_samples=eval_gen_max_samples,
                seed=seed,
            )
            nested_summary[bm]["generation"] = gen_m
            for gk in ("gen_exact_acc", "gen_mcr", "gen_drop_zero"):
                _put_metric(f"{bm}_{gk}", gen_m[gk])
            logger.info("[%s | generation_blind] %s", bm, json.dumps({k: round(v, 4) for k, v in gen_m.items()}))

    # Record DeepStack gate openings as diagnostic floats
    gate_stats = model.bridge.gate_stats() if model.bridge is not None else {}
    for gk, gv in gate_stats.items():
        _put_metric(gk, gv)

    # Verify every single flat metric is strictly finite float (factory contract!)
    sanitized_flat: Dict[str, float] = {}
    for k, v in flat_metrics.items():
        fv = _finite_float(v, fallback=0.0)
        assert math.isfinite(fv), f"Non-finite metric {k}: {v}"
        sanitized_flat[k] = fv

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"
    if merge_metrics and metrics_path.exists():
        try:
            existing_m = json.loads(metrics_path.read_text(encoding="utf-8"))
            if isinstance(existing_m, dict):
                merged = {k: _finite_float(v) for k, v in existing_m.items() if isinstance(v, (int, float))}
                merged.update(sanitized_flat)
                sanitized_flat = merged
        except Exception as exc:
            logger.warning("Could not merge existing metrics.json (%s); overwriting.", exc)
    atomic_write_json(metrics_path, sanitized_flat)

    # Write detailed per-instance JSON under `$RUN_DIR/results/<run_tag>.json`
    results_dir = out_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    result_payload: Dict[str, Any] = {
        "meta": {
            "run_tag": tag,
            "checkpoint": str(checkpoint_path),
            "mode": cfg.mode,
            "arm": cfg.arm,
            "bridge": cfg.bridge,
            "use_pareto_fusion": bool(cfg.use_pareto_fusion),
            "use_uncertainty_weighting": bool(cfg.use_uncertainty_weighting),
            "stage": int(ckpt.get("stage", 1 if cfg.mode == "fast_probe" else 2)),
            "seed": int(ckpt.get("seed", seed)),
            "eval_seed": int(seed),
            "split": split,
            "benchmarks": active_bms,
            "prompt_modes": list(prompt_modes),
            "controls": list(controls),
            "best_step": int(ckpt.get("best_step", 0)),
            "parameter_counts": model.parameter_counts(),
            "hooked_layers": list(model.hooked_layers),
            "gate_stats": gate_stats,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "summary": nested_summary,
        "per_target": per_target_all,
        "flat_metrics": sanitized_flat,
        "instances": all_instances,
    }
    results_path = results_dir / f"{tag}.json"
    atomic_write_json(results_path, result_payload)

    logger.info(
        "Wrote %d finite flat metrics -> %s and %d per-instance records -> %s",
        len(sanitized_flat),
        metrics_path,
        len(all_instances),
        results_path,
    )
    return result_payload


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Evaluate QuVis-Mol checkpoints across all benchmarks + Anti-Illusion Controls."
    )
    p.add_argument("--checkpoint", type=str, required=True, help="Path to trained checkpoint (best.pt or state/latest).")
    p.add_argument("--data-dir", type=str, required=True, help="Processed dataset directory from src/datasets.py.")
    p.add_argument("--cache-dir", type=str, default=None, help="Cached encoder .pt directory from src/encoders.py.")
    p.add_argument("--out-dir", type=str, default=None, help="Run output directory (defaults to $RUN_DIR or checkpoint parent).")
    p.add_argument("--benchmarks", nargs="+", default=None, help="Benchmarks to evaluate (default: those stored in checkpoint).")
    p.add_argument("--run-tag", type=str, default=None, help="Tag for results/<run_tag>.json.")
    p.add_argument("--split", choices=("train", "val", "test"), default="test")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-seq-len", type=int, default=384)
    p.add_argument(
        "--prompt-modes",
        type=str,
        default="with_smiles,blind",
        help="Comma-separated prompt modes to evaluate (default: with_smiles,blind).",
    )
    p.add_argument(
        "--controls",
        type=str,
        default="clean,shuffle,zero",
        help="Comma-separated anti-illusion controls (default: clean,shuffle,zero; optional random_gaussian).",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto", help="Execution device (auto, cuda, mps, cpu).")
    p.add_argument(
        "--load-in-4bit",
        action="store_true",
        default=None,
        help="Force 4-bit NF4 QLoRA loading for evaluation (default: inherit from checkpoint config).",
    )
    p.add_argument("--metric-prefix", type=str, default="", help="Optional prefix for flat metrics.json keys.")
    p.add_argument("--merge-metrics", action="store_true", help="Merge into existing out-dir/metrics.json.")
    p.add_argument(
        "--eval-generation",
        action="store_true",
        help="Run blind autoregressive generation eval (clean vs zero) on conformer_delta_e, chiral_mirror, chiral_axial, seechem_3d.",
    )
    p.add_argument("--eval-gen-max-samples", type=int, default=64)
    p.add_argument("--eval-gen-max-new-tokens", type=int, default=32)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    ckpt_path = Path(args.checkpoint)
    out_dir = Path(
        args.out_dir
        or os.environ.get("RUN_DIR")
        or (ckpt_path.parent.parent if ckpt_path.parent.name == "state" else ckpt_path.parent)
    )
    prompt_modes = [x.strip() for x in args.prompt_modes.split(",") if x.strip()]
    controls = [x.strip() for x in args.controls.split(",") if x.strip()]

    run_evaluation(
        checkpoint_path=ckpt_path,
        data_dir=Path(args.data_dir),
        cache_dir=Path(args.cache_dir) if args.cache_dir else None,
        out_dir=out_dir,
        benchmarks=args.benchmarks,
        run_tag=args.run_tag,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        prompt_modes=prompt_modes,
        controls=controls,
        split=args.split,
        seed=args.seed,
        metric_prefix=args.metric_prefix,
        merge_metrics=args.merge_metrics,
        device_pref=args.device,
        load_in_4bit=args.load_in_4bit,
        eval_generation=args.eval_generation,
        eval_gen_max_samples=args.eval_gen_max_samples,
        eval_gen_max_new_tokens=args.eval_gen_max_new_tokens,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
