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

from apo_asap.apo_paired_eval_asap import _macro_qwk_from_records, compare_cells, load_cell_records  # noqa: E402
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
    # The conservative R2R rerun moves the earlier R2R_L3 outputs into this archive
    # before writing new fold results. Without the archive, any R2R_L3 results still
    # come from the critic behavior used before that change.
    r2r_root = results_root / "R2R_L3"
    archive = results_root / "R2R_L3_pre_conservative"
    if r2r_root.is_dir() and not archive.is_dir() and any(r2r_root.glob("fold*/summary.json")):
        missing.append("R2R_L3 rerun with the conservative critic policy")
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


def _read_json(path: Path) -> Dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _template_text(value: Any) -> str:
    if isinstance(value, list):
        return "\n".join(str(item) for item in value)
    return str(value or "")


def collect_phase0_gates(results_root: Path) -> Dict[str, Any]:
    """Collect saved Phase-0 gate outcomes for the study report."""
    gates: Dict[str, Any] = {}

    ladder: Dict[str, float] = {}
    for rung in ("L0_naive", "L1_defs", "L2_nodiag", "L3_expert"):
        dirs = [results_root / f"RB_{rung}" / f"fold{f}" for f in range(4)]
        if all((d / "predictions.jsonl").is_file() for d in dirs):
            records, _ = load_cell_records(dirs)
            ladder[rung] = float(_macro_qwk_from_records(records)[0])
    progression = None
    if len(ladder) == 4:
        values = [ladder[r] for r in ("L0_naive", "L1_defs", "L2_nodiag", "L3_expert")]
        progression = all(a <= b for a, b in zip(values, values[1:]))

    gate1 = _read_json(results_root / "gates" / "gate1_rb_l3_vs_l0.json")
    if gate1 is not None:
        gates["gate1"] = {
            "available": True,
            "passed": bool(gate1.get("passed")),
            "macro_qwk_gain": gate1.get("macro_qwk_gain"),
            "soft_qwk_gain": gate1.get("soft_qwk_gain"),
            "ladder_pooled_macro_qwk": ladder,
            "ladder_monotonic": progression,
        }
    else:
        gates["gate1"] = {
            "available": False,
            "ladder_pooled_macro_qwk": ladder,
            "ladder_monotonic": progression,
        }

    gate2 = _read_json(results_root / "gates" / "gate2_r2r_fold0_select" / "summary.json")
    if gate2 is not None:
        gates["gate2"] = {
            "available": True,
            "passed": bool(gate2.get("gate2_pass")),
            "n": gate2.get("n"),
            "macro_qwk_delta_vs_draft": gate2.get("macro_qwk_delta_vs_draft"),
            "accurate_draft_fp_flip_rate": gate2.get("accurate_draft_fp_flip_rate"),
        }
    else:
        gates["gate2"] = {"available": False}

    smoke_root = results_root / "phase0_smoke_4962021"
    gate3 = _read_json(smoke_root / "gate3_smoke_audit.json")
    if gate3 is not None and isinstance(gate3.get("audits"), list):
        runs = []
        for audit in gate3["audits"]:
            reasoning = audit.get("reasoning_audit") or {}
            run_dir = Path(str(audit.get("run_dir", "")))
            # The recorded path is absolute; fall back to the local smoke directory.
            local_dir = smoke_root / run_dir.name
            if not local_dir.is_dir():
                local_dir = run_dir
            preserved = None
            cli = _read_json(local_dir / "cli_args.json") or {}
            seed = _read_json(Path(str(cli.get("seed_prompt", "")))) if cli.get("seed_prompt") else None
            best = _read_json(local_dir / "best_prompt.json")
            if seed is not None and best is not None:
                seed_lines = [
                    line for line in _template_text(seed.get("userTemplate")).splitlines() if line.strip()
                ]
                best_text = _template_text(best.get("userTemplate"))
                preserved = all(line in best_text for line in seed_lines)
            runs.append(
                {
                    "kind": audit.get("kind"),
                    "num_calls": reasoning.get("num_calls", 0),
                    "non_empty_reasoning_count": reasoning.get("non_empty_reasoning_count", 0),
                    "truncated_count": reasoning.get("truncated_count", 0),
                    "seed_user_template_lines_preserved": preserved,
                }
            )
        passed = bool(runs) and all(
            r["num_calls"] > 0
            and r["non_empty_reasoning_count"] == r["num_calls"]
            and r["truncated_count"] == 0
            and r["seed_user_template_lines_preserved"] is not False
            for r in runs
        )
        gates["gate3"] = {"available": True, "passed": passed, "runs": runs}
    else:
        gates["gate3"] = {"available": False}
    return gates


def format_markdown_report(
    comparison: Dict[str, Any],
    audits: List[Dict[str, Any]],
    gates: Dict[str, Any] | None = None,
    missing: List[str] | None = None,
) -> str:
    lines: List[str] = [
        "# ASAP Automated Essay Scoring APO Study Report",
        "",
    ]
    if missing:
        lines.extend([
            "**Interim report: required results are still missing.**",
            "",
        ])
        lines.extend(f"- {name}" for name in missing)
        lines.append("")
    lines.extend([
        "## 1. Cross-Method Comparison (Pooled & Fold-Mean Macro-QWK, 95% Set-Stratified Bootstrap CI)",
        "",
        "| Cell | N | Macro-QWK (95% CI) | Fold Mean ± SD | Soft QWK | Within-Band | Exact | NormMAE | Invalid JSON | Total Tokens |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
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

    paired_cells = [
        c for c in comparison.get("cells", []) if c.get("delta_vs_L0") or c.get("delta_vs_L3")
    ]
    if paired_cells:
        n_boot = next(
            (c.get("bootstrap", {}).get("n_boot") for c in comparison.get("cells", []) if c.get("bootstrap")),
            None,
        )
        boot_note = f", {n_boot:,} bootstrap resamples" if isinstance(n_boot, int) else ""

        def fmt_delta(delta: Dict[str, Any] | None) -> str:
            if not delta or delta.get("delta_macro_qwk") is None:
                return "—"
            ci = delta.get("ci95") or [None, None]
            p = delta.get("p_two_sided")
            p_s = f"{p:.4f}" if isinstance(p, (int, float)) else "—"
            return (
                f"{delta['delta_macro_qwk']:+.4f} [{ci[0]:.4f}, {ci[1]:.4f}], p={p_s}, "
                f"n={delta.get('n_paired')}"
            )

        lines.extend([
            "",
            f"## Paired Macro-QWK Differences (set-stratified bootstrap 95% CI{boot_note})",
            "",
            "Each difference is the cell's macro QWK minus the baseline's macro QWK on the essays shared by both.",
            "",
            "| Cell | Δ vs RB_L0_naive (95% CI) | Δ vs RB_L3_expert (95% CI) |",
            "|---|---|---|",
        ])
        for c in paired_cells:
            lines.append(
                f"| {c['name']} | {fmt_delta(c.get('delta_vs_L0'))} | {fmt_delta(c.get('delta_vs_L3'))} |"
            )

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

    if gates:
        lines.extend([
            "",
            "## 4. Phase-0 Validation Gates",
            "",
            "| Gate | Status | Details |",
            "|---|---|---|",
        ])

        def status(g: Dict[str, Any]) -> str:
            if not g.get("available"):
                return "Missing"
            return "Passed" if g.get("passed") else "Failed"

        g1 = gates.get("gate1", {})
        if g1.get("available"):
            d1 = f"macro QWK gain {g1.get('macro_qwk_gain')}; soft QWK gain {g1.get('soft_qwk_gain')}"
        else:
            d1 = "results/gates/gate1_rb_l3_vs_l0.json is absent"
        ladder = g1.get("ladder_pooled_macro_qwk") or {}
        if ladder:
            seq = " → ".join(f"{rung.split('_')[0]} {ladder[rung]:.4f}" for rung in ladder)
            mono = g1.get("ladder_monotonic")
            if mono is True:
                seq += "; monotonic"
            elif mono is False:
                seq += "; not monotonic"
            else:
                seq += "; ladder incomplete"
            d1 += f"; pooled macro QWK {seq}"
        lines.append(f"| Gate 1: RB ladder progression | {status(g1)} | {d1} |")

        g2 = gates.get("gate2", {})
        if g2.get("available"):
            delta = g2.get("macro_qwk_delta_vs_draft")
            fp = g2.get("accurate_draft_fp_flip_rate")
            delta_s = f"{delta:.4f}" if isinstance(delta, (int, float)) else str(delta)
            fp_s = f"{100.0 * fp:.1f}%" if isinstance(fp, (int, float)) else str(fp)
            d2 = (
                f"fold 0 select, N={g2.get('n')}; macro QWK change vs draft {delta_s}; "
                f"false-positive score-flip rate {fp_s}"
            )
        else:
            d2 = "results/gates/gate2_r2r_fold0_select/summary.json is absent"
        lines.append(f"| Gate 2: R2R(L3) critic on fold 0 select | {status(g2)} | {d2} |")

        g3 = gates.get("gate3", {})
        if g3.get("available"):
            parts = []
            for r in g3.get("runs", []):
                preserved = r.get("seed_user_template_lines_preserved")
                preserved_s = "seed template lines preserved" if preserved else (
                    "seed template lines changed" if preserved is False else "template preservation not checked"
                )
                parts.append(
                    f"{r.get('kind')}: {r.get('non_empty_reasoning_count')}/{r.get('num_calls')} calls "
                    f"with nonempty reasoning, {r.get('truncated_count')} truncated, {preserved_s}"
                )
            d3 = "; ".join(parts)
        else:
            d3 = "Phase-0 smoke audit is absent"
        lines.append(f"| Gate 3: GEPA and ACE smoke reasoning | {status(g3)} | {d3} |")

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
        "phase0_gates": collect_phase0_gates(results_root),
        "comparison": comparison,
        "audits": audits,
    }
    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if out_md:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(
            format_markdown_report(comparison, audits, report["phase0_gates"], missing),
            encoding="utf-8",
        )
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
