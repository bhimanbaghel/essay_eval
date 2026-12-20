#!/usr/bin/env python3
"""Phase 3 study report generator for ASAP APO experiments.

Scans completed evaluation & training directories under apo_asap/results/,
runs apo_paired_eval_asap.compare_cells (10,000-iteration set-stratified bootstrap),
runs apo_reasoning_audit_asap.audit_run_dir across all training runs,
and writes study_report.json + study_summary.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

APO_ASAP_ROOT = Path(__file__).resolve().parent
ESSAY_EVAL_ROOT = APO_ASAP_ROOT.parent
if str(ESSAY_EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(ESSAY_EVAL_ROOT))

from apo_asap.apo_paired_eval_asap import compare_cells  # noqa: E402
from apo_asap.apo_reasoning_audit_asap import audit_run_dir  # noqa: E402
from apo_asap.constants import PROMPTS_DIR, RESULTS_DIR  # noqa: E402


def discover_cell_specs(results_root: Path = RESULTS_DIR) -> List[Dict[str, Any]]:
    """Build ordered comparison manifest from completed fold directories."""
    specs: List[Dict[str, Any]] = []

    def _add_if_present(
        name: str,
        eval_rel: str,
        folds: List[int],
        *,
        train_rel: str = "",
        k_agg: str = "final_scored",
    ) -> None:
        eval_dirs = [results_root / eval_rel / f"fold{f}" for f in folds]
        if all((d / "predictions.jsonl").is_file() for d in eval_dirs):
            train_dirs = [results_root / "train" / train_rel / f"fold{f}" for f in folds] if train_rel else []
            specs.append(
                {
                    "name": name,
                    "eval_dirs": [str(d) for d in eval_dirs],
                    "train_dirs": [str(d) for d in train_dirs if d.is_dir()],
                    "k_agg": k_agg,
                }
            )

    f4 = [0, 1, 2, 3]
    f2 = [0, 1]

    # Exp 1: RB ladder + Exp 2B RB decompositions
    for rung in ("L0_naive", "L1_defs", "L2_nodiag", "L3_expert", "L3_no_ling", "L3_no_anchors"):
        _add_if_present(f"RB_{rung}", f"RB_{rung}", f4)

    # Exp 1: GEPA & ACE across L0..L3
    for method in ("GEPA", "ACE"):
        for rung in ("L0_naive", "L1_defs", "L2_nodiag", "L3_expert"):
            _add_if_present(f"{method}_{rung}", f"{method}_{rung}", f4, train_rel=f"{method}_{rung}")

    # Exp 1: TTC baselines
    _add_if_present("R2R_L3", "R2R_L3", f4, k_agg="final_scored")
    best_l3_train = ""
    selection_path = results_root / "KSample8_BestL3" / "selection.json"
    if selection_path.is_file():
        selected = str(json.loads(selection_path.read_text(encoding="utf-8")).get("best_cell", ""))
        if selected in ("ACE_L3_expert", "GEPA_L3_expert"):
            best_l3_train = selected

    for rung in ("L3_expert", "L1_defs", "BestL3"):
        for agg_key, tag in (("median", "Median8"), ("rounded_mean", "Mean8"), ("oracle", "Oracle8")):
            _add_if_present(
                f"KSample8_{tag}_{rung}",
                f"KSample8_{rung}",
                f4,
                k_agg=agg_key,
                train_rel=best_l3_train if rung == "BestL3" else "",
            )

    # Exp 2A: Feedback crossover (Folds 0 & 1, apples-to-apples N=128)
    for rung in ("L0_naive", "L1_defs", "L3_expert"):
        _add_if_present(f"exp2_f01_RB_{rung}", f"RB_{rung}", f2)
    for fb in ("binary_pass_fail", "verdicts_directional", "full_rationale"):
        for method in ("GEPA", "ACE"):
            for rung in ("L0_naive", "L1_defs", "L3_expert"):
                if fb == "verdicts_directional":
                    tag = f"exp2a_verdicts_directional_{method}_{rung}"
                    _add_if_present(tag, f"{method}_{rung}", f2, train_rel=f"{method}_{rung}")
                else:
                    tag = f"exp2a_{fb}_{method}_{rung}"
                    _add_if_present(tag, tag, f2, train_rel=tag)

    # Exp 2B: Self-reflection (Folds 0 & 1)
    for method in ("GEPA", "ACE"):
        for rung in ("L1_defs", "L3_expert"):
            tag = f"exp2b_selfrefl_{method}_{rung}"
            _add_if_present(tag, tag, f2, train_rel=tag)

    return specs


def expected_cell_names() -> List[str]:
    """Every comparison cell required by the study plan."""
    names: List[str] = []
    for rung in ("L0_naive", "L1_defs", "L2_nodiag", "L3_expert", "L3_no_ling", "L3_no_anchors"):
        names.append(f"RB_{rung}")
    for method in ("GEPA", "ACE"):
        for rung in ("L0_naive", "L1_defs", "L2_nodiag", "L3_expert"):
            names.append(f"{method}_{rung}")
    names.append("R2R_L3")
    for rung in ("L3_expert", "L1_defs", "BestL3"):
        for tag in ("Median8", "Mean8", "Oracle8"):
            names.append(f"KSample8_{tag}_{rung}")
    for rung in ("L0_naive", "L1_defs", "L3_expert"):
        names.append(f"exp2_f01_RB_{rung}")
    for fb in ("binary_pass_fail", "verdicts_directional", "full_rationale"):
        for method in ("GEPA", "ACE"):
            for rung in ("L0_naive", "L1_defs", "L3_expert"):
                names.append(f"exp2a_{fb}_{method}_{rung}")
    for method in ("GEPA", "ACE"):
        for rung in ("L1_defs", "L3_expert"):
            names.append(f"exp2b_selfrefl_{method}_{rung}")
    return names


def missing_requirements(results_root: Path, present: List[str]) -> List[str]:
    missing = [name for name in expected_cell_names() if name not in set(present)]
    gate2 = results_root / "gates" / "gate2_r2r_fold0_select" / "summary.json"
    if not gate2.is_file():
        missing.append("Gate 2 on fold 0 select")
    return missing


def discover_and_audit_train_runs(results_root: Path = RESULTS_DIR) -> List[Dict[str, Any]]:
    train_root = results_root / "train"
    if not train_root.is_dir():
        return []
    audits: List[Dict[str, Any]] = []
    for cell_dir in sorted(train_root.iterdir()):
        if not cell_dir.is_dir() or cell_dir.name.startswith((".", "smoke")):
            continue
        seed_guess = None
        for rung in ("L0_naive", "L1_defs", "L2_nodiag", "L3_expert"):
            if rung in cell_dir.name:
                seed_guess = PROMPTS_DIR / f"asap_{rung}.json"
                break
        for fold_dir in sorted(cell_dir.glob("fold*")):
            if not fold_dir.is_dir():
                continue
            if not (fold_dir / "train_summary.json").is_file():
                continue
            au = audit_run_dir(fold_dir, seed_prompt_path=seed_guess)
            au["cell"] = cell_dir.name
            au["fold"] = fold_dir.name
            audits.append(au)
    return audits


def format_markdown_report(comparison: Dict[str, Any], audits: List[Dict[str, Any]]) -> str:
    lines: List[str] = [
        "# ASAP Automated Essay Scoring APO Study Report",
        "",
        "## 1. Cross-Method Comparison (Pooled & Fold-Mean Macro-QWK, 95% Set-Stratified Bootstrap CI)",
        "",
        "| Cell | N | Macro-QWK (95% CI) | Fold Mean ± SD | Soft QWK | Within-Band | Exact | NormMAE | Invalid JSON | Total Tokens |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in comparison.get("cells", []):
        p = c["pooled"]
        ci = c["bootstrap"]["macro_qwk_ci95"]
        tk = c["tokens"]["total_tokens"]
        lines.append(
            f"| {c['name']} | {c['n_essays']} | {p['macro_set_qwk']:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] | "
            f"{c['fold_mean_macro_qwk']:.4f} ± {c['fold_sd_macro_qwk']:.4f} | "
            f"{p['mean_soft_qwk']:.4f} | {100.0 * p['within_band_pass_rate']:.1f}% | "
            f"{100.0 * p['exact_match_rate']:.1f}% | {p['mean_normalized_mae']:.4f} | "
            f"{100.0 * p['invalid_json_rate']:.1f}% | {tk:,} |"
        )

    lines.extend([
        "",
        "## 2. Per-Set QWK (Sets 1–8)",
        "",
        "| Cell | S1 (Pers) | S2 (Pers) | S3 (Src) | S4 (Src) | S5 (Src) | S6 (Src) | S7 (Narr) | S8 (Narr) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for c in comparison.get("cells", []):
        ps = c["pooled"].get("per_set", {})
        vals = " | ".join(
            f"{(ps.get(str(s)) or ps.get(s) or {}).get('qwk', 0.0):.3f}"
            for s in range(1, 9)
        )
        lines.append(f"| {c['name']} | {vals} |")

    if audits:
        lines.extend([
            "",
            "## 3. D16 Mechanism & `<think>` Reasoning Audit Summary",
            "",
            "| Cell | Fold | Kind | Calls | Non-Empty `<think>` | Truncated | Backtrack Rate | Mean Think Toks | Edit / Playbook Summary |",
            "|---|---|---|---:|---:|---:|---:|---:|---|",
        ])
        for a in audits:
            ra = a.get("reasoning_audit", {})
            detail = ""
            if "gepa_edit_audit" in a:
                ge = a["gepa_edit_audit"]
                detail = f"cos={ge['tfidf_cosine_to_seed']:.2f}, types={','.join(ge['edit_types'])}"
            elif "ace_playbook_audit" in a:
                pa = a["ace_playbook_audit"]
                detail = f"bullets={pa['num_bullets']}, words={pa['total_words']}, helpful={pa['total_helpful_tags']}"
                cf = a.get("ace_curator_failures") or {}
                if cf.get("total"):
                    detail += (
                        f", skipped curator updates={cf['total']}"
                        f" (empty={cf.get('empty_response', 0)}, json={cf.get('json_parse_error', 0)})"
                    )
            lines.append(
                f"| {a.get('cell', '')} | {a.get('fold', '')} | {a.get('kind', '')} | "
                f"{ra.get('num_calls', 0)} | {100.0 * ra.get('non_empty_reasoning_rate', 0.0):.1f}% | "
                f"{ra.get('truncated_count', 0)} | {100.0 * ra.get('backtrack_rate', 0.0):.1f}% | "
                f"{ra.get('mean_reasoning_tokens', 0.0):.1f} | {detail} |"
            )

    return "\n".join(lines) + "\n"


def build_report(
    *,
    results_root: Path = RESULTS_DIR,
    out_json: Path | None = None,
    out_md: Path | None = None,
    n_boot: int = 10000,
) -> Dict[str, Any]:
    specs = discover_cell_specs(results_root)
    comparison = compare_cells(specs, n_boot=n_boot) if specs else {"cells": []}
    audits = discover_and_audit_train_runs(results_root)
    present = [c["name"] for c in comparison.get("cells", [])]
    missing = missing_requirements(results_root, present)
    report = {
        "results_root": str(results_root),
        "n_cells": len(comparison.get("cells", [])),
        "n_train_audits": len(audits),
        "n_boot": n_boot,
        "complete": not missing,
        "missing_requirements": missing,
        "comparison": comparison,
        "audits": audits,
    }
    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if out_md:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(format_markdown_report(comparison, audits), encoding="utf-8")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Generate Phase 3 ASAP APO study report")
    p.add_argument("--results-root", default=str(RESULTS_DIR))
    p.add_argument("--out-json", default=str(RESULTS_DIR / "study_report.json"))
    p.add_argument("--out-md", default=str(RESULTS_DIR / "study_summary.md"))
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Write an interim report even if required study cells or Gate 2 are missing.",
    )
    args = p.parse_args()

    results_root = Path(args.results_root)
    present = [s["name"] for s in discover_cell_specs(results_root)]
    missing = missing_requirements(results_root, present)
    if missing and not args.allow_incomplete:
        print("Final report not written; these required results are missing:", file=sys.stderr)
        for name in missing:
            print(f"  - {name}", file=sys.stderr)
        sys.exit(2)

    rep = build_report(
        results_root=Path(args.results_root),
        out_json=Path(args.out_json),
        out_md=Path(args.out_md),
        n_boot=args.n_boot,
    )
    print(f"Generated report: {rep['n_cells']} cells, {rep['n_train_audits']} train audits -> {args.out_md}")


if __name__ == "__main__":
    main()
