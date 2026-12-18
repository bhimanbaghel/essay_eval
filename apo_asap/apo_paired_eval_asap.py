#!/usr/bin/env python3
"""Paired evaluation, Gate 1 progression verification, and set-stratified bootstrap CI comparison
for ASAP Automated Essay Scoring (RB, GEPA, ACE, TTC).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

APO_ASAP_ROOT = Path(__file__).resolve().parent
ESSAY_EVAL_ROOT = APO_ASAP_ROOT.parent
if str(ESSAY_EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(ESSAY_EVAL_ROOT))

from apo_asap.constants import DATA_DIR, SET_METADATA  # noqa: E402
from apo_asap.llm_client import generate_vllm  # noqa: E402
from apo_asap.prepare_data import load_jsonl  # noqa: E402
from apo_asap.prompt_assets import format_asap_messages  # noqa: E402
from apo_asap.scorer import (  # noqa: E402
    cohen_quadratic_kappa,
    evaluate_predictions,
    score_prediction,
    set_midpoint,
)

GenerateFn = Callable[..., Tuple[str, float, Dict[str, Any]]]


def resolve_data_path(
    *,
    data: Optional[str] = None,
    fold: Optional[int] = None,
    split_name: str = "test",
) -> Path:
    if data:
        return Path(data)
    if fold is None:
        raise ValueError("Provide either --data or --fold")
    return DATA_DIR / "folds" / f"fold{int(fold)}_{split_name}.jsonl"


def _eval_one_greedy(
    item: Dict[str, Any],
    *,
    prompt_cfg: Dict[str, Any],
    gen_model: str,
    gen_port: int,
    gen_host: str,
    temperature: float,
    max_tokens: int,
    seed: Optional[int],
    generate_fn: GenerateFn,
) -> Dict[str, Any]:
    eid = int(item["essay_id"])
    eset = int(item["essay_set"])
    y_true = int(item["score"])
    sys_p, usr_p = format_asap_messages(prompt_cfg, item)
    raw, lat, meta = generate_fn(
        gen_model,
        usr_p,
        sys_p,
        port=gen_port,
        host=gen_host,
        max_tokens=max_tokens,
        temperature=temperature,
        seed=seed,
    )
    scored = score_prediction(raw, y_true, eset)
    scored["essay_id"] = eid
    scored["genre"] = item.get("genre", SET_METADATA[eset]["genre"])
    scored["prompt_tokens"] = int(meta.get("input_tokens") or meta.get("prompt_tokens") or 0)
    scored["completion_tokens"] = int(meta.get("output_tokens") or meta.get("completion_tokens") or 0)
    scored["latency_s"] = round(float(lat), 3)
    scored["raw_response"] = raw
    return scored


def rollout_dataset(
    items: List[Dict[str, Any]],
    *,
    prompt_path: Path,
    out_dir: Path,
    rung: str = "",
    method: str = "",
    fold: Optional[int] = None,
    gen_model: str = "Qwen3-30B-A3B-Instruct-2507",
    gen_port: int = 8000,
    gen_host: str = "localhost",
    temperature: float = 0.0,
    max_tokens: int = 2048,
    seed: Optional[int] = None,
    workers: int = 4,
    generate_fn: GenerateFn = generate_vllm,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_cfg = json.loads(prompt_path.read_text(encoding="utf-8"))
    rows_by_idx: Dict[int, Dict[str, Any]] = {}

    if workers <= 1:
        for i, item in enumerate(items):
            rows_by_idx[i] = _eval_one_greedy(
                item,
                prompt_cfg=prompt_cfg,
                gen_model=gen_model,
                gen_port=gen_port,
                gen_host=gen_host,
                temperature=temperature,
                max_tokens=max_tokens,
                seed=seed,
                generate_fn=generate_fn,
            )
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(
                    _eval_one_greedy,
                    item,
                    prompt_cfg=prompt_cfg,
                    gen_model=gen_model,
                    gen_port=gen_port,
                    gen_host=gen_host,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    seed=seed,
                    generate_fn=generate_fn,
                ): i
                for i, item in enumerate(items)
            }
            for fut in as_completed(futs):
                rows_by_idx[futs[fut]] = fut.result()

    ordered = [rows_by_idx[i] for i in range(len(items))]
    pred_path = out_dir / "predictions.jsonl"
    with pred_path.open("w", encoding="utf-8") as f:
        for r in ordered:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    agg = evaluate_predictions(ordered)
    tok_totals = {
        "gen_input_tokens": sum(int(r.get("prompt_tokens", 0)) for r in ordered),
        "gen_output_tokens": sum(int(r.get("completion_tokens", 0)) for r in ordered),
    }
    summary = {
        "rung": rung or str(prompt_cfg.get("version") or ""),
        "method": method,
        "fold": fold,
        "prompt_path": str(prompt_path),
        "gen_model": gen_model,
        "temperature": temperature,
        **agg,
        "token_totals": tok_totals,
    }
    (out_dir / "_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def load_cell_records(dirs: Sequence[Path], *, k_agg: str = "final_scored") -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load per-essay records and per-fold summaries from a list of fold directories."""
    all_records: List[Dict[str, Any]] = []
    fold_summaries: List[Dict[str, Any]] = []
    for d in dirs:
        pred_file = d / "predictions.jsonl"
        if not pred_file.is_file():
            raise FileNotFoundError(f"Missing predictions.jsonl in {d}")
        fold_recs: List[Dict[str, Any]] = []
        with pred_file.open("r", encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                obj = json.loads(ln)
                if k_agg in obj and isinstance(obj[k_agg], dict):
                    rec = dict(obj[k_agg])
                    rec.setdefault("essay_id", obj.get("essay_id"))
                elif "score_pred" in obj and "essay_set" in obj:
                    rec = obj
                else:
                    raise ValueError(f"Unrecognized prediction row structure in {pred_file}")
                fold_recs.append(rec)
                all_records.append(rec)

        sum_file = d / "_summary.json"
        if sum_file.is_file():
            fold_summaries.append(json.loads(sum_file.read_text(encoding="utf-8")))
        else:
            fold_summaries.append(evaluate_predictions(fold_recs))
    return all_records, fold_summaries


def _macro_qwk_from_records(records: Sequence[Dict[str, Any]]) -> Tuple[float, Dict[int, float]]:
    by_set: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_set[int(r["essay_set"])].append(r)
    per_set: Dict[int, float] = {}
    for eset in sorted(by_set):
        recs = by_set[eset]
        meta = SET_METADATA[eset]
        mid = set_midpoint(eset)
        y_t = [int(r["score_true"]) for r in recs]
        y_p = [int(r["score_pred"]) if (r.get("valid_json") and type(r.get("score_pred")) is int) else mid for r in recs]
        per_set[eset] = cohen_quadratic_kappa(y_t, y_p, meta["r_min"], meta["r_max"])
    macro = sum(per_set.values()) / len(per_set) if per_set else 0.0
    return macro, per_set


def stratified_bootstrap_ci(
    records: Sequence[Dict[str, Any]],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Set-stratified bootstrap 95% CI for pooled Macro-QWK and mean soft_qwk."""
    rng = random.Random(seed)
    by_set: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_set[int(r["essay_set"])].append(r)
    sets = sorted(by_set.keys())

    macro_samples: List[float] = []
    soft_samples: List[float] = []
    for _ in range(n_boot):
        boot_qwks: List[float] = []
        boot_soft_sum = 0.0
        boot_n = 0
        for eset in sets:
            bucket = by_set[eset]
            m = len(bucket)
            drawn = [bucket[rng.randrange(m)] for _ in range(m)]
            meta = SET_METADATA[eset]
            mid = set_midpoint(eset)
            y_t = [int(x["score_true"]) for x in drawn]
            y_p = [int(x["score_pred"]) if (x.get("valid_json") and type(x.get("score_pred")) is int) else mid for x in drawn]
            boot_qwks.append(cohen_quadratic_kappa(y_t, y_p, meta["r_min"], meta["r_max"]))
            boot_soft_sum += sum(float(x["soft_qwk"]) for x in drawn)
            boot_n += m
        macro_samples.append(sum(boot_qwks) / len(boot_qwks))
        soft_samples.append(boot_soft_sum / max(1, boot_n))

    macro_samples.sort()
    soft_samples.sort()
    lo_idx = max(0, int(0.025 * n_boot))
    hi_idx = min(n_boot - 1, int(0.975 * n_boot))
    return {
        "n_boot": n_boot,
        "macro_qwk_ci95": [round(macro_samples[lo_idx], 4), round(macro_samples[hi_idx], 4)],
        "soft_qwk_ci95": [round(soft_samples[lo_idx], 4), round(soft_samples[hi_idx], 4)],
    }


def paired_stratified_bootstrap_delta(
    records_a: Sequence[Dict[str, Any]],
    records_b: Sequence[Dict[str, Any]],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired set-stratified bootstrap CI for Macro-QWK(A) - Macro-QWK(B) matched by essay_id."""
    map_b = {int(r["essay_id"]): r for r in records_b if r.get("essay_id") is not None}
    paired_by_set: Dict[int, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = defaultdict(list)
    for ra in records_a:
        eid = ra.get("essay_id")
        if eid is None or int(eid) not in map_b:
            continue
        rb = map_b[int(eid)]
        paired_by_set[int(ra["essay_set"])].append((ra, rb))

    sets = sorted(paired_by_set.keys())
    if not sets:
        return {"n_paired": 0, "delta_macro_qwk": None, "ci95": None, "p_two_sided": None}

    obs_a, _ = _macro_qwk_from_records([p[0] for s in sets for p in paired_by_set[s]])
    obs_b, _ = _macro_qwk_from_records([p[1] for s in sets for p in paired_by_set[s]])
    obs_delta = obs_a - obs_b

    rng = random.Random(seed)
    deltas: List[float] = []
    for _ in range(n_boot):
        qa_list: List[float] = []
        qb_list: List[float] = []
        for eset in sets:
            bucket = paired_by_set[eset]
            m = len(bucket)
            drawn = [bucket[rng.randrange(m)] for _ in range(m)]
            meta = SET_METADATA[eset]
            mid = set_midpoint(eset)
            y_t = [int(a["score_true"]) for a, _ in drawn]
            ya_p = [int(a["score_pred"]) if (a.get("valid_json") and type(a.get("score_pred")) is int) else mid for a, _ in drawn]
            yb_p = [int(b["score_pred"]) if (b.get("valid_json") and type(b.get("score_pred")) is int) else mid for _, b in drawn]
            qa_list.append(cohen_quadratic_kappa(y_t, ya_p, meta["r_min"], meta["r_max"]))
            qb_list.append(cohen_quadratic_kappa(y_t, yb_p, meta["r_min"], meta["r_max"]))
        deltas.append((sum(qa_list) / len(qa_list)) - (sum(qb_list) / len(qb_list)))

    deltas.sort()
    lo_idx = max(0, int(0.025 * n_boot))
    hi_idx = min(n_boot - 1, int(0.975 * n_boot))
    le_zero = sum(1 for d in deltas if d <= 0.0) / n_boot
    ge_zero = sum(1 for d in deltas if d >= 0.0) / n_boot
    p_two = min(1.0, 2.0 * min(le_zero, ge_zero))
    return {
        "n_paired": sum(len(paired_by_set[s]) for s in sets),
        "delta_macro_qwk": round(obs_delta, 4),
        "ci95": [round(deltas[lo_idx], 4), round(deltas[hi_idx], 4)],
        "p_two_sided": round(p_two, 4),
    }


def check_gate1(
    l0_dirs: Sequence[Path],
    l3_dirs: Sequence[Path],
    *,
    min_macro_qwk_gain: float = 0.08,
    min_soft_qwk_gain: float = 0.03,
    min_valid_json_rate: float = 0.98,
    n_boot: int = 10000,
) -> Dict[str, Any]:
    l0_recs, l0_folds = load_cell_records(l0_dirs)
    l3_recs, l3_folds = load_cell_records(l3_dirs)

    l0_agg = evaluate_predictions(l0_recs)
    l3_agg = evaluate_predictions(l3_recs)
    macro_gain = float(l3_agg["macro_set_qwk"]) - float(l0_agg["macro_set_qwk"])
    soft_gain = float(l3_agg["mean_soft_qwk"]) - float(l0_agg["mean_soft_qwk"])

    l0_fold_macro = sum(float(f["macro_set_qwk"]) for f in l0_folds) / max(1, len(l0_folds))
    l3_fold_macro = sum(float(f["macro_set_qwk"]) for f in l3_folds) / max(1, len(l3_folds))

    paired = paired_stratified_bootstrap_delta(l3_recs, l0_recs, n_boot=n_boot)

    passed = (
        round(macro_gain, 4) >= min_macro_qwk_gain
        and round(soft_gain, 4) >= min_soft_qwk_gain
        and float(l0_agg["valid_json_rate"]) >= min_valid_json_rate
        and float(l3_agg["valid_json_rate"]) >= min_valid_json_rate
    )
    return {
        "gate": "Gate 1 (ASAP Ladder Progression Check)",
        "passed": passed,
        "thresholds": {
            "min_macro_qwk_gain": min_macro_qwk_gain,
            "min_soft_qwk_gain": min_soft_qwk_gain,
            "min_valid_json_rate": min_valid_json_rate,
        },
        "macro_qwk_gain": round(macro_gain, 4),
        "soft_qwk_gain": round(soft_gain, 4),
        "fold_mean_macro_qwk_l0": round(l0_fold_macro, 4),
        "fold_mean_macro_qwk_l3": round(l3_fold_macro, 4),
        "paired_bootstrap_l3_minus_l0": paired,
        "l0_pooled": l0_agg,
        "l3_pooled": l3_agg,
    }


def _collect_cell_tokens(eval_dirs: Sequence[Path], train_dirs: Sequence[Path]) -> Dict[str, int]:
    totals = {
        "eval_gen_input_tokens": 0,
        "eval_gen_output_tokens": 0,
        "train_gen_input_tokens": 0,
        "train_gen_output_tokens": 0,
        "opt_input_tokens": 0,
        "opt_output_tokens": 0,
        "opt_reasoning_tokens": 0,
        "total_tokens": 0,
    }
    for d in eval_dirs:
        for fn in ("_summary.json", "summary.json"):
            p = d / fn
            if p.is_file():
                obj = json.loads(p.read_text(encoding="utf-8"))
                tk = obj.get("token_totals") or {}
                totals["eval_gen_input_tokens"] += int(tk.get("gen_input_tokens", 0) or 0)
                totals["eval_gen_output_tokens"] += int(tk.get("gen_output_tokens", 0) or 0)
                totals["opt_input_tokens"] += int(tk.get("critic_input_tokens", 0) or 0)
                totals["opt_output_tokens"] += int(tk.get("critic_output_tokens", 0) or 0)
                totals["opt_reasoning_tokens"] += int(tk.get("critic_reasoning_tokens", 0) or 0)
                break
    for d in train_dirs:
        p = d / "train_summary.json"
        if not p.is_file():
            # check nested model folder (ACE) or run/ (GEPA)
            cands = list(d.glob("*/train_summary.json")) + list(d.glob("train_summary.json"))
            p = cands[0] if cands else p
        if p.is_file():
            obj = json.loads(p.read_text(encoding="utf-8"))
            if "token_totals" in obj:
                tk = obj["token_totals"]
                totals["train_gen_input_tokens"] += int(tk.get("gen_input_tokens", 0) or 0)
                totals["train_gen_output_tokens"] += int(tk.get("gen_output_tokens", 0) or 0)
                totals["opt_input_tokens"] += int(tk.get("rc_input_tokens", 0) or 0)
                totals["opt_output_tokens"] += int(tk.get("rc_output_tokens", 0) or 0)
                totals["opt_reasoning_tokens"] += int(tk.get("rc_reasoning_tokens", 0) or 0)
            else:
                totals["train_gen_input_tokens"] += int(obj.get("gen_input_tokens", 0) or 0)
                totals["train_gen_output_tokens"] += int(obj.get("gen_output_tokens", 0) or 0)
                totals["opt_input_tokens"] += int(obj.get("reflection_input_tokens", 0) or 0)
                totals["opt_output_tokens"] += int(obj.get("reflection_output_tokens", 0) or 0)
                totals["opt_reasoning_tokens"] += int(obj.get("reflection_reasoning_tokens", 0) or 0)

    totals["total_tokens"] = (
        totals["eval_gen_input_tokens"]
        + totals["eval_gen_output_tokens"]
        + totals["train_gen_input_tokens"]
        + totals["train_gen_output_tokens"]
        + totals["opt_input_tokens"]
        + totals["opt_output_tokens"]
    )
    return totals


def compare_cells(
    cell_specs: Sequence[Dict[str, Any]],
    *,
    baseline_name: str = "RB_L0_naive",
    expert_name: str = "RB_L3_expert",
    n_boot: int = 10000,
) -> Dict[str, Any]:
    """Compare named experimental cells with pooled metrics, fold means, bootstrap CIs, and tokens."""
    loaded: Dict[str, Dict[str, Any]] = {}
    for spec in cell_specs:
        name = spec["name"]
        eval_dirs = [Path(p) for p in spec["eval_dirs"]]
        train_dirs = [Path(p) for p in spec.get("train_dirs", [])]
        k_agg = spec.get("k_agg", "final_scored")
        recs, fold_sums = load_cell_records(eval_dirs, k_agg=k_agg)
        pooled = evaluate_predictions(recs)
        fold_macros = [float(f["macro_set_qwk"]) for f in fold_sums]
        mean_f = sum(fold_macros) / len(fold_macros) if fold_macros else 0.0
        sd_f = (
            math.sqrt(sum((x - mean_f) ** 2 for x in fold_macros) / len(fold_macros))
            if len(fold_macros) > 1
            else 0.0
        )
        boot = stratified_bootstrap_ci(recs, n_boot=n_boot)
        tokens = _collect_cell_tokens(eval_dirs, train_dirs)
        loaded[name] = {
            "name": name,
            "n_essays": len(recs),
            "n_folds": len(eval_dirs),
            "pooled": pooled,
            "fold_mean_macro_qwk": round(mean_f, 4),
            "fold_sd_macro_qwk": round(sd_f, 4),
            "bootstrap": boot,
            "tokens": tokens,
            "_records": recs,
        }

    base_recs = loaded.get(baseline_name, {}).get("_records")
    exp_recs = loaded.get(expert_name, {}).get("_records")
    out_cells: List[Dict[str, Any]] = []
    for name, info in loaded.items():
        recs = info.pop("_records")
        if base_recs is not None and name != baseline_name:
            info["delta_vs_L0"] = paired_stratified_bootstrap_delta(recs, base_recs, n_boot=n_boot)
        if exp_recs is not None and name != expert_name:
            info["delta_vs_L3"] = paired_stratified_bootstrap_delta(recs, exp_recs, n_boot=n_boot)
        out_cells.append(info)

    return {"cells": out_cells}


def main() -> None:
    p = argparse.ArgumentParser(description="ASAP paired evaluation, Gate 1 check, and bootstrap comparison")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_ro = sub.add_parser("rollout", help="Evaluate a prompt JSON on a split")
    p_ro.add_argument("--prompt", required=True)
    p_ro.add_argument("--out-dir", required=True)
    p_ro.add_argument("--data", default=None)
    p_ro.add_argument("--fold", type=int, default=None)
    p_ro.add_argument("--split-name", default="test", choices=["train", "select", "test"])
    p_ro.add_argument("--rung", default="")
    p_ro.add_argument("--method", default="")
    p_ro.add_argument("--gen-model", default="Qwen3-30B-A3B-Instruct-2507")
    p_ro.add_argument("--gen-port", type=int, default=8000)
    p_ro.add_argument("--gen-host", default="localhost")
    p_ro.add_argument("--temperature", type=float, default=0.0)
    p_ro.add_argument("--max-tokens", type=int, default=2048)
    p_ro.add_argument("--seed", type=int, default=None)
    p_ro.add_argument("--workers", type=int, default=4)

    p_g1 = sub.add_parser("check-gate1", help="Check Gate 1: RB(L3_expert) > RB(L0_naive)")
    p_g1.add_argument("--l0-dirs", nargs="+", required=True)
    p_g1.add_argument("--l3-dirs", nargs="+", required=True)
    p_g1.add_argument("--out-json", required=True)
    p_g1.add_argument("--n-boot", type=int, default=10000)
    p_g1.add_argument("--no-enforce", action="store_true")

    p_cmp = sub.add_parser("compare", help="Compare evaluated cells with set-stratified bootstrap CIs")
    p_cmp.add_argument("--manifest-json", required=True, help="JSON list of {name, eval_dirs, train_dirs?, k_agg?}")
    p_cmp.add_argument("--out-json", required=True)
    p_cmp.add_argument("--baseline-name", default="RB_L0_naive")
    p_cmp.add_argument("--expert-name", default="RB_L3_expert")
    p_cmp.add_argument("--n-boot", type=int, default=10000)

    args = p.parse_args()
    if args.cmd == "rollout":
        data_path = resolve_data_path(data=args.data, fold=args.fold, split_name=args.split_name)
        items = load_jsonl(data_path)
        summary = rollout_dataset(
            items,
            prompt_path=Path(args.prompt),
            out_dir=Path(args.out_dir),
            rung=args.rung,
            method=args.method,
            fold=args.fold,
            gen_model=args.gen_model,
            gen_port=args.gen_port,
            gen_host=args.gen_host,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            seed=args.seed,
            workers=args.workers,
        )
        print(json.dumps({
            "rung": summary["rung"],
            "method": summary["method"],
            "fold": summary["fold"],
            "macro_set_qwk": summary["macro_set_qwk"],
            "mean_soft_qwk": summary["mean_soft_qwk"],
            "valid_json_rate": summary["valid_json_rate"],
            "select_score": summary["select_score"],
        }, indent=2))
    elif args.cmd == "check-gate1":
        res = check_gate1(
            [Path(d) for d in args.l0_dirs],
            [Path(d) for d in args.l3_dirs],
            n_boot=args.n_boot,
        )
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({
            "passed": res["passed"],
            "macro_qwk_gain": res["macro_qwk_gain"],
            "soft_qwk_gain": res["soft_qwk_gain"],
            "l0_valid_json": res["l0_pooled"]["valid_json_rate"],
            "l3_valid_json": res["l3_pooled"]["valid_json_rate"],
        }, indent=2))
        if not res["passed"] and not args.no_enforce:
            sys.exit(2)
    else:
        specs = json.loads(Path(args.manifest_json).read_text(encoding="utf-8"))
        res = compare_cells(
            specs,
            baseline_name=args.baseline_name,
            expert_name=args.expert_name,
            n_boot=args.n_boot,
        )
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote comparison summary ({len(res['cells'])} cells) -> {out_p}")


if __name__ == "__main__":
    main()
