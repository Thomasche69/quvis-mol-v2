#!/usr/bin/env python3
"""Self-contained multi-seed statistical aggregator for QuVis-Mol v2 results.

Reads per-run JSON payloads produced by `quvis_mol.eval_suite` (`results/*.json`),
aggregates across seeds per `(mode, arm, bridge)` configuration, computes 95%
bootstrap confidence intervals, runs Holm-Bonferroni adjusted paired tests
(`quantum_vision` vs every baseline arm across matched seeds) via `quvis_mol.stats`,
and writes `summary.json` + publication-ready Markdown tables (`summary.md`).

Usage:
  python scripts/analyze_results.py --results-dir runs/g4_exp --out-dir runs/g4_exp/analysis
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from quvis_mol.stats import bootstrap_ci, holm, mean_ci_t, t_test_less

PRIMARY_METRICS: Dict[str, Tuple[str, bool, str]] = {
    # benchmark -> (metric_key, higher_is_better, display_label)
    "conformer_delta_e": ("acc", True, "Conformer Acc ↑"),
    "chiral_mirror": ("acc", True, "Chiral Mirror Acc ↑"),
    "chiral_axial": ("acc", True, "Chiral Axial Acc ↑"),
    "seechem_3d": ("acc", True, "SeeChem-3D Acc ↑"),
    "qm9_electronic": ("std_mean_mae", False, "QM9 Std MAE ↓"),
    "regiosqm": ("top1_acc", True, "RegioSQM Top-1 ↑"),
    "moleculeace": ("rmse_cliff", False, "MolACE Cliff RMSE ↓"),
}

SECONDARY_METRICS: Dict[str, List[Tuple[str, str]]] = {
    "conformer_delta_e": [("delta_e_mae", "ΔE MAE ↓"), ("auroc", "AUROC ↑")],
    "chiral_mirror": [("mirror_consistency_rate", "MCR ↑"), ("auroc", "AUROC ↑")],
    "chiral_axial": [("mirror_consistency_rate", "MCR ↑"), ("auroc", "AUROC ↑")],
    "seechem_3d": [("mirror_consistency_rate", "MCR ↑"), ("auroc", "AUROC ↑")],
    "qm9_electronic": [("mae_mu", "μ MAE ↓"), ("mae_gap", "Gap MAE ↓")],
    "regiosqm": [("top2_acc", "Top-2 ↑")],
    "moleculeace": [("rmse_overall", "RMSE All ↓"), ("mean_target_rmse_cliff", "Mean Tgt Cliff ↓")],
}


def _load_result_files(results_dir: Path) -> List[Dict[str, Any]]:
    payloads: List[Dict[str, Any]] = []
    for p in sorted(results_dir.rglob("*.json")):
        if p.name in ("config.json", "metrics.json", "summary.json", "manifest.json", "meta.json"):
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and "meta" in data and "summary" in data:
            data["_source_path"] = str(p)
            payloads.append(data)
    return payloads


def _extract_metric(
    payload: Dict[str, Any],
    benchmark: str,
    prompt_mode: str,
    control: str,
    metric_key: str,
) -> Optional[float]:
    bm_dict = payload.get("summary", {}).get(benchmark, {})
    if control == "generation":
        val = bm_dict.get("generation", {}).get(metric_key)
    else:
        val = bm_dict.get(prompt_mode, {}).get(control, {}).get(metric_key)
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _summarize_values(xs: Sequence[float], seed: int = 2026) -> Dict[str, float]:
    vals = [float(x) for x in xs if math.isfinite(float(x))]
    n = len(vals)
    if n == 0:
        return {"n": 0.0, "mean": float("nan"), "std": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")}
    mean = sum(vals) / n
    std = math.sqrt(sum((x - mean) ** 2 for x in vals) / max(n - 1, 1)) if n >= 2 else 0.0
    if n >= 2:
        ci_lo, ci_hi = bootstrap_ci(vals, level=0.95, n=5000, seed=seed)
        t_lo, t_hi = mean_ci_t(vals, level=0.95)
    else:
        ci_lo = ci_hi = t_lo = t_hi = mean
    return {
        "n": float(n),
        "mean": mean,
        "std": std,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "t_ci_lo": t_lo,
        "t_ci_hi": t_hi,
    }


def aggregate_results(
    results_dir: Path,
    *,
    reference_arm: str = "quantum_vision",
    prompt_mode: str = "blind",
    seed: int = 2026,
) -> Dict[str, Any]:
    payloads = _load_result_files(results_dir)
    groups: Dict[Tuple[str, str, str, int, bool, bool], Dict[int, Dict[str, Any]]] = defaultdict(dict)
    for pl in payloads:
        meta = pl["meta"]
        use_pareto = bool(meta.get("use_pareto_fusion", True))
        use_uncert = bool(meta.get("use_uncertainty_weighting", True))
        stage_num = int(meta.get("stage", 1 if meta.get("mode") == "fast_probe" else 2))
        key = (
            str(meta.get("mode", "")),
            str(meta.get("arm", "")),
            str(meta.get("bridge", "")),
            stage_num,
            use_pareto,
            use_uncert,
        )
        run_seed = int(meta.get("seed", 0))
        groups[key][run_seed] = pl

    def _variant_tag(stage_num: int, use_pareto: bool, use_uncert: bool) -> str:
        tags: List[str] = [f"s{stage_num}"]
        if not use_pareto:
            tags.append("no_pareto")
        if not use_uncert:
            tags.append("no_uncertainty")
        return "__" + "_".join(tags)

    aggregated: Dict[str, Any] = {}
    for (mode, arm, bridge, stage_num, use_pareto, use_uncert), by_seed in sorted(groups.items()):
        cfg_label = f"{mode}__{arm}__{bridge}{_variant_tag(stage_num, use_pareto, use_uncert)}"
        cfg_summary: Dict[str, Any] = {
            "mode": mode,
            "arm": arm,
            "bridge": bridge,
            "stage": stage_num,
            "use_pareto_fusion": use_pareto,
            "use_uncertainty_weighting": use_uncert,
            "seeds": sorted(by_seed.keys()),
            "benchmarks": {},
        }
        for bm, (pkey, _hib, _disp) in PRIMARY_METRICS.items():
            clean_vals = [
                v for s in sorted(by_seed)
                if (v := _extract_metric(by_seed[s], bm, prompt_mode, "clean", pkey)) is not None
            ]
            if not clean_vals:
                continue
            drop_shuf = [
                v for s in sorted(by_seed)
                if (v := _extract_metric(by_seed[s], bm, prompt_mode, "drop_shuffle", pkey)) is not None
            ]
            drop_zero = [
                v for s in sorted(by_seed)
                if (v := _extract_metric(by_seed[s], bm, prompt_mode, "drop_zero", pkey)) is not None
            ]
            gen_acc = [
                v for s in sorted(by_seed)
                if (v := _extract_metric(by_seed[s], bm, prompt_mode, "generation", "gen_exact_acc")) is not None
            ]
            gen_drop = [
                v for s in sorted(by_seed)
                if (v := _extract_metric(by_seed[s], bm, prompt_mode, "generation", "gen_drop_zero")) is not None
            ]
            bm_entry: Dict[str, Any] = {
                "primary_metric": pkey,
                "clean": _summarize_values(clean_vals, seed=seed),
                "drop_shuffle": _summarize_values(drop_shuf, seed=seed) if drop_shuf else None,
                "drop_zero": _summarize_values(drop_zero, seed=seed) if drop_zero else None,
                "gen_exact_acc": _summarize_values(gen_acc, seed=seed) if gen_acc else None,
                "gen_drop_zero": _summarize_values(gen_drop, seed=seed) if gen_drop else None,
                "secondary": {},
            }
            for skey, _sdisp in SECONDARY_METRICS.get(bm, []):
                svals = [
                    v for s in sorted(by_seed)
                    if (v := _extract_metric(by_seed[s], bm, prompt_mode, "clean", skey)) is not None
                ]
                if svals:
                    bm_entry["secondary"][skey] = _summarize_values(svals, seed=seed)
            cfg_summary["benchmarks"][bm] = bm_entry
        aggregated[cfg_label] = cfg_summary

    # Holm-Bonferroni paired significance tests vs primary reference_arm (same stage, use_pareto=True, use_uncert=True)
    paired_tests: List[Dict[str, Any]] = []
    raw_ps: List[float] = []
    for (mode, arm, bridge, stage_num, use_pareto, use_uncert), base_by_seed in sorted(groups.items()):
        ref_key = (mode, reference_arm, bridge, stage_num, True, True)
        if (mode, arm, bridge, stage_num, use_pareto, use_uncert) == ref_key:
            continue
        ref_by_seed = groups.get(ref_key)
        if not ref_by_seed:
            continue
        shared_seeds = sorted(set(base_by_seed.keys()) & set(ref_by_seed.keys()))
        if len(shared_seeds) < 2:
            continue
        base_label = f"{arm}{_variant_tag(stage_num, use_pareto, use_uncert)}"
        for bm, (pkey, higher_is_better, _disp) in PRIMARY_METRICS.items():
            diffs: List[float] = []
            for s in shared_seeds:
                v_ref = _extract_metric(ref_by_seed[s], bm, prompt_mode, "clean", pkey)
                v_base = _extract_metric(base_by_seed[s], bm, prompt_mode, "clean", pkey)
                if v_ref is None or v_base is None:
                    continue
                # Define diff < 0 iff reference_arm beats baseline arm (matches t_test_less!)
                diff = (v_base - v_ref) if higher_is_better else (v_ref - v_base)
                diffs.append(diff)
            if len(diffs) < 2:
                continue
            p_one, p_two = t_test_less(diffs)
            mean_gain = -sum(diffs) / len(diffs)
            paired_tests.append(
                {
                    "mode": mode,
                    "bridge": bridge,
                    "reference_arm": reference_arm,
                    "baseline_arm": base_label,
                    "benchmark": bm,
                    "metric": pkey,
                    "n_seeds": len(diffs),
                    "mean_gain": mean_gain,
                    "p_one_sided": p_one,
                    "p_two_sided": p_two,
                }
            )
            raw_ps.append(p_one)

    if raw_ps:
        adj_ps = holm(raw_ps)
        for row, padj in zip(paired_tests, adj_ps):
            row["p_holm"] = padj
            row["significant_0_05"] = bool(padj < 0.05)

    return {
        "results_dir": str(results_dir),
        "prompt_mode": prompt_mode,
        "reference_arm": reference_arm,
        "num_result_files": len(payloads),
        "configurations": aggregated,
        "paired_tests": paired_tests,
    }


def render_markdown_report(report: Dict[str, Any]) -> str:
    lines: List[str] = [
        f"# QuVis-Mol v2 Multi-Seed Summary (`prompt_mode={report['prompt_mode']}`)",
        "",
        f"- Result files aggregated: **{report['num_result_files']}**",
        f"- Reference arm: `{report['reference_arm']}`",
        "",
        "## Primary Benchmark Metrics (Mean ± Std [95% Bootstrap CI])",
        "",
    ]
    bms = list(PRIMARY_METRICS.keys())
    header = "| Config (mode / arm / bridge) | Seeds | " + " | ".join(PRIMARY_METRICS[b][2] for b in bms) + " |"
    sep = "|---|---:|" + "|".join(["---:" for _ in bms]) + "|"
    lines.extend([header, sep])

    for cfg_name, cfg in sorted(report["configurations"].items()):
        cells: List[str] = []
        for b in bms:
            be = cfg["benchmarks"].get(b)
            if not be:
                cells.append("—")
            else:
                st = be["clean"]
                cells.append(f"{st['mean']:.4f} ± {st['std']:.4f}")
        lines.append(f"| `{cfg_name}` | {len(cfg['seeds'])} | " + " | ".join(cells) + " |")

    lines.extend(["", "## Anti-Illusion Causal Drops (`drop_shuffle` / `drop_zero`)", ""])
    header_d = "| Config | " + " | ".join(f"{b} Δ_shuf / Δ_zero" for b in bms) + " |"
    sep_d = "|---|" + "|".join(["---:" for _ in bms]) + "|"
    lines.extend([header_d, sep_d])
    for cfg_name, cfg in sorted(report["configurations"].items()):
        cells = []
        for b in bms:
            be = cfg["benchmarks"].get(b)
            if not be or (be.get("drop_shuffle") is None and be.get("drop_zero") is None):
                cells.append("—")
            else:
                ds = f"{be['drop_shuffle']['mean']:+.3f}" if be.get("drop_shuffle") else "—"
                dz = f"{be['drop_zero']['mean']:+.3f}" if be.get("drop_zero") else "—"
                cells.append(f"{ds} / {dz}")
        lines.append(f"| `{cfg_name}` | " + " | ".join(cells) + " |")

    if report["paired_tests"]:
        lines.extend(
            [
                "",
                "## Holm-Bonferroni Paired Significance Tests",
                "",
                "| Mode / Bridge | Ref vs Baseline | Benchmark | Metric | N | Mean Gain | p (one-sided) | p_Holm | Sig (<0.05) |",
                "|---|---|---|---|---:|---:|---:|---:|:---:|",
            ]
        )
        for pt in report["paired_tests"]:
            lines.append(
                f"| `{pt['mode']}/{pt['bridge']}` | `{pt['reference_arm']}` vs `{pt['baseline_arm']}` | "
                f"`{pt['benchmark']}` | `{pt['metric']}` | {pt['n_seeds']} | {pt['mean_gain']:+.4f} | "
                f"{pt['p_one_sided']:.4g} | {pt['p_holm']:.4g} | {'YES' if pt['significant_0_05'] else 'no'} |"
            )

    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Aggregate QuVis-Mol v2 multi-seed evaluation JSONs.")
    p.add_argument("--results-dir", type=Path, required=True, help="Directory containing results/*.json files.")
    p.add_argument("--out-dir", type=Path, default=None, help="Output directory for summary.json and summary.md.")
    p.add_argument("--prompt-mode", choices=("blind", "with_smiles"), default="blind")
    p.add_argument("--reference-arm", type=str, default="quantum_vision")
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args(argv)

    out_dir = args.out_dir or args.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    report = aggregate_results(
        args.results_dir,
        reference_arm=args.reference_arm,
        prompt_mode=args.prompt_mode,
        seed=args.seed,
    )
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = render_markdown_report(report)
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    print(f"Wrote {out_dir / 'summary.json'} and {out_dir / 'summary.md'} ({report['num_result_files']} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
