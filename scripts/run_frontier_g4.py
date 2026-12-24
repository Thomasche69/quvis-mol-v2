#!/usr/bin/env python3
"""End-to-End Frontier GPU Runner for QuVis-Mol v2 (Colab G4 96GB / H100 / A100).

Orchestrates the full 3-stage training + evaluation + ablation + statistics pipeline:
  Stage 1: `fast_probe` Zero-Gated Pareto Fusion + ChemFeaturePacker pre-alignment
  Stage 2: Frontier LLM (`Qwen4-35B-A3B` | `Qwen3.8-27B` | `Muse-Glimmer-1.5-30B` |
           `Qwen3.5-27B/9B/2B`) + Full-Attention-snapped `Chem-DeepStack` + `MolPO` +
           Kendall-Gal uncertainty weighting
  Stage 3: Physics-Verified GRPO / RLVR (accuracy + mirror-flip anti-symmetry + format)
  Eval   : Complete Anti-Illusion Controls (`clean`, `shuffle`, `zero`) + optional
           blind autoregressive generation (`--eval-generation`)
  Summary: Multi-seed Holm-Bonferroni tables via `scripts/analyze_results.py`

Usage:
  python scripts/run_frontier_g4.py \\
      --backbone qwen4 \\
      --quantization bf16 \\
      --stages 1,2,3 \\
      --benchmarks all \\
      --data-dir data/processed \\
      --cache-dir data/cache \\
      --out-dir runs/g4_qwen4 \\
      --eval-generation
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

BACKBONE_ALIASES: Dict[str, str] = {
    "qwen4": "Qwen/Qwen4-35B-A3B",
    "qwen4-35b": "Qwen/Qwen4-35B-A3B",
    "qwen3.8": "Qwen/Qwen3.8-27B",
    "qwen3.8-27b": "Qwen/Qwen3.8-27B",
    "muse-glimmer": "meta-models/Muse-Glimmer-1.5-30B",
    "muse-glimmer-30b": "meta-models/Muse-Glimmer-1.5-30B",
    "qwen3.5-27b": "Qwen/Qwen3.5-27B",
    "qwen3.5-9b": "Qwen/Qwen3.5-9B",
    "qwen3.5-2b": "Qwen/Qwen3.5-2B",
    "qwen3-4b": "Qwen/Qwen3-4B-Instruct-2507",
}


def resolve_backbone(name: str) -> str:
    return BACKBONE_ALIASES.get(name.strip().lower(), name.strip())


def _run_cmd(cmd: List[str], dry_run: bool = False) -> None:
    pretty = " ".join(shlex.quote(c) for c in cmd)
    print(f"[run_frontier_g4] $ {pretty}", flush=True)
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def run_pipeline(args: argparse.Namespace) -> None:
    py = sys.executable
    backbone_id = resolve_backbone(args.backbone)
    stages = [int(s.strip()) for s in args.stages.split(",") if s.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    benchmarks = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    use_4bit = args.quantization == "4bit"
    dtype = "bf16"

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if args.run_ablations:
        for extra_arm in ("smiles_only", "unimol2", "mace_l0", "mace_chiral", "electronic_only"):
            if extra_arm not in arms:
                arms.append(extra_arm)

    for seed in seeds:
        for arm in arms:
            arm_root = out_root / f"{arm}_s{seed}"
            stage1_ckpt: Optional[Path] = None
            stage2_ckpt: Optional[Path] = None
            final_ckpt: Optional[Path] = None

            s1_dir = arm_root / "stage1_probe"
            existing_s1 = s1_dir / "state" / "best.pt"
            if 1 in stages:
                if existing_s1.exists() and not args.dry_run:
                    print(f"[run_frontier_g4] Reusing existing Stage-1 checkpoint: {existing_s1}", flush=True)
                else:
                    cmd1 = [
                        py, "-m", "quvis_mol.train",
                        "--stage", "1",
                        "--arm", arm,
                        "--bridge", args.bridge,
                        "--benchmarks", *benchmarks,
                        "--data-dir", str(args.data_dir),
                        "--out-dir", str(s1_dir),
                        "--seed", str(seed),
                        "--max-steps", str(args.max_steps_stage1),
                        "--batch-size", str(args.batch_size_stage1),
                        "--grad-accum", "1",
                        "--dtype", dtype,
                    ]
                    if args.cache_dir:
                        cmd1.extend(["--cache-dir", str(args.cache_dir)])
                    _run_cmd(cmd1, dry_run=args.dry_run)
                stage1_ckpt = existing_s1
                final_ckpt = stage1_ckpt
            elif existing_s1.exists():
                stage1_ckpt = existing_s1
                print(f"[run_frontier_g4] Found existing Stage-1 checkpoint for Stage-2 init: {existing_s1}", flush=True)

            s2_dir = arm_root / "stage2_sft"
            existing_s2 = s2_dir / "state" / "best.pt"
            if 2 in stages:
                cmd2 = [
                    py, "-m", "quvis_mol.train",
                    "--stage", "2",
                    "--arm", arm,
                    "--bridge", args.bridge,
                    "--llm-name", backbone_id,
                    "--benchmarks", *benchmarks,
                    "--data-dir", str(args.data_dir),
                    "--out-dir", str(s2_dir),
                    "--seed", str(seed),
                    "--max-steps", str(args.max_steps_stage2),
                    "--batch-size", str(args.batch_size_stage2),
                    "--grad-accum", str(args.grad_accum),
                    "--counterfactual-weight", str(args.counterfactual_weight),
                    "--cf-every", str(args.cf_every),
                    "--dtype", dtype,
                ]
                if use_4bit:
                    cmd2.append("--load-in-4bit")
                if args.cache_dir:
                    cmd2.extend(["--cache-dir", str(args.cache_dir)])
                if stage1_ckpt is not None:
                    cmd2.extend(["--init-packer-from", str(stage1_ckpt)])
                if args.push_to_hub and 3 not in stages and arm == "quantum_vision":
                    cmd2.extend(["--push-to-hub", args.push_to_hub])
                _run_cmd(cmd2, dry_run=args.dry_run)
                stage2_ckpt = existing_s2
                final_ckpt = stage2_ckpt
            elif existing_s2.exists():
                stage2_ckpt = existing_s2

            if 3 in stages:
                s3_dir = arm_root / "stage3_grpo"
                cmd3 = [
                    py, "-m", "quvis_mol.train",
                    "--stage", "3",
                    "--arm", arm,
                    "--bridge", args.bridge,
                    "--llm-name", backbone_id,
                    "--benchmarks", *benchmarks,
                    "--data-dir", str(args.data_dir),
                    "--out-dir", str(s3_dir),
                    "--seed", str(seed),
                    "--max-steps", str(args.max_steps_stage3),
                    "--batch-size", str(max(1, args.batch_size_stage2 // 2)),
                    "--grpo-group-size", str(args.grpo_group_size),
                    "--grpo-sft-anchor-weight", str(args.grpo_sft_anchor_weight),
                    "--dtype", dtype,
                ]
                if use_4bit:
                    cmd3.append("--load-in-4bit")
                if args.cache_dir:
                    cmd3.extend(["--cache-dir", str(args.cache_dir)])
                if stage2_ckpt is not None:
                    cmd3.extend(["--resume", str(stage2_ckpt)])
                if args.push_to_hub and arm == "quantum_vision":
                    cmd3.extend(["--push-to-hub", args.push_to_hub])
                _run_cmd(cmd3, dry_run=args.dry_run)
                final_ckpt = s3_dir / "state" / "best.pt"

            # Evaluate Stage-2 checkpoint as well when Stage 3 also ran (direct Stage 2 vs Stage 3 delta!)
            if 2 in stages and 3 in stages and stage2_ckpt is not None:
                eval_s2_cmd = [
                    py, "-m", "quvis_mol.eval_suite",
                    "--checkpoint", str(stage2_ckpt),
                    "--data-dir", str(args.data_dir),
                    "--out-dir", str(arm_root / "stage2_eval"),
                    "--run-tag", f"{arm}_{args.bridge}_s{seed}_stage2",
                    "--benchmarks", *benchmarks,
                    "--seed", str(seed),
                ]
                if args.cache_dir:
                    eval_s2_cmd.extend(["--cache-dir", str(args.cache_dir)])
                if use_4bit:
                    eval_s2_cmd.append("--load-in-4bit")
                if args.eval_generation:
                    eval_s2_cmd.append("--eval-generation")
                _run_cmd(eval_s2_cmd, dry_run=args.dry_run)

            if final_ckpt is not None:
                eval_cmd = [
                    py, "-m", "quvis_mol.eval_suite",
                    "--checkpoint", str(final_ckpt),
                    "--data-dir", str(args.data_dir),
                    "--out-dir", str(arm_root),
                    "--run-tag", f"{arm}_{args.bridge}_s{seed}",
                    "--benchmarks", *benchmarks,
                    "--seed", str(seed),
                ]
                if args.cache_dir:
                    eval_cmd.extend(["--cache-dir", str(args.cache_dir)])
                if use_4bit:
                    eval_cmd.append("--load-in-4bit")
                if args.eval_generation and (2 in stages or 3 in stages):
                    eval_cmd.append("--eval-generation")
                _run_cmd(eval_cmd, dry_run=args.dry_run)

    # Optional architectural ablations on primary arm (no-Pareto, no-uncertainty, bridge variants)
    if args.run_ablations and 2 in stages:
        ablation_specs = [
            ("no_pareto", args.bridge, ["--no-pareto-fusion"]),
            ("no_uncertainty", args.bridge, ["--no-uncertainty-weighting"]),
            ("bridge_qformer", "qformer", []),
            ("bridge_layer0", "layer0_mlp", []),
        ]
        s0 = seeds[0]
        primary_s1_ckpt = out_root / f"quantum_vision_s{s0}" / "stage1_probe" / "state" / "best.pt"
        for abl_name, abl_bridge, extra_flags in ablation_specs:
            abl_dir = out_root / f"ablation_{abl_name}_s{s0}"
            cmd_a = [
                py, "-m", "quvis_mol.train",
                "--stage", "2",
                "--arm", "quantum_vision",
                "--bridge", abl_bridge,
                "--llm-name", backbone_id,
                "--benchmarks", *benchmarks,
                "--data-dir", str(args.data_dir),
                "--out-dir", str(abl_dir),
                "--seed", str(s0),
                "--max-steps", str(args.max_steps_stage2),
                "--batch-size", str(args.batch_size_stage2),
                "--grad-accum", str(args.grad_accum),
                "--counterfactual-weight", str(args.counterfactual_weight),
                "--dtype", dtype,
                *extra_flags,
            ]
            if 1 in stages and abl_name != "no_pareto":
                cmd_a.extend(["--init-packer-from", str(primary_s1_ckpt)])
            if use_4bit:
                cmd_a.append("--load-in-4bit")
            if args.cache_dir:
                cmd_a.extend(["--cache-dir", str(args.cache_dir)])
            _run_cmd(cmd_a, dry_run=args.dry_run)

            abl_eval_cmd = [
                py, "-m", "quvis_mol.eval_suite",
                "--checkpoint", str(abl_dir / "state" / "best.pt"),
                "--data-dir", str(args.data_dir),
                "--out-dir", str(abl_dir),
                "--run-tag", f"ablation_{abl_name}_s{s0}",
                "--benchmarks", *benchmarks,
                "--seed", str(s0),
            ]
            if args.cache_dir:
                abl_eval_cmd.extend(["--cache-dir", str(args.cache_dir)])
            if use_4bit:
                abl_eval_cmd.append("--load-in-4bit")
            if args.eval_generation:
                abl_eval_cmd.append("--eval-generation")
            _run_cmd(abl_eval_cmd, dry_run=args.dry_run)

    # Aggregate results with Holm-Bonferroni paired tests
    analyze_script = Path(__file__).resolve().parent / "analyze_results.py"
    if analyze_script.exists():
        _run_cmd(
            [py, str(analyze_script), "--results-dir", str(out_root), "--out-dir", str(out_root / "analysis")],
            dry_run=args.dry_run,
        )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="QuVis-Mol v2 End-to-End Colab G4 Frontier Runner.")
    p.add_argument(
        "--backbone",
        type=str,
        default="qwen4",
        help="Backbone alias (qwen4, qwen3.8, muse-glimmer, qwen3.5-27b, qwen3.5-9b, qwen3.5-2b) or HF repo ID.",
    )
    p.add_argument("--quantization", choices=("bf16", "4bit"), default="bf16")
    p.add_argument("--stages", type=str, default="1,2,3", help="Comma-separated stages to run (subset of 1,2,3).")
    p.add_argument("--benchmarks", type=str, default="all", help="Comma-separated benchmarks or 'all'.")
    p.add_argument("--arms", type=str, default="quantum_vision", help="Comma-separated encoder arms.")
    p.add_argument("--bridge", choices=("chem_deepstack", "qformer", "layer0_mlp"), default="chem_deepstack")
    p.add_argument("--seeds", type=str, default="42", help="Comma-separated random seeds (e.g. 42,100,2026).")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--max-steps-stage1", type=int, default=600)
    p.add_argument("--max-steps-stage2", type=int, default=800)
    p.add_argument("--max-steps-stage3", type=int, default=150)
    p.add_argument("--batch-size-stage1", type=int, default=32)
    p.add_argument("--batch-size-stage2", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--counterfactual-weight", type=float, default=0.5)
    p.add_argument("--cf-every", type=int, default=2)
    p.add_argument("--grpo-group-size", type=int, default=4)
    p.add_argument("--grpo-sft-anchor-weight", type=float, default=0.30)
    p.add_argument("--run-ablations", action="store_true")
    p.add_argument("--eval-generation", action="store_true")
    p.add_argument("--push-to-hub", type=str, default=None)
    p.add_argument("--dry-run", action="store_true", help="Print planned commands without executing.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_pipeline(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
