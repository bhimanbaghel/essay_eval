#!/usr/bin/env python3
"""Offline GEPA prompt optimization for ASAP Automated Essay Scoring.

Optimizes ONLY the unified cross-set 'system' prompt (userTemplate locked) across Sets 1-8
using programmatic QWK-aligned soft_qwk and select_score = 0.5*macro_QWK + 0.5*mean_soft_qwk.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

APO_ASAP_ROOT = Path(__file__).resolve().parent.parent
ESSAY_EVAL_ROOT = APO_ASAP_ROOT.parent
if str(ESSAY_EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(ESSAY_EVAL_ROOT))

from apo_asap.constants import DATA_DIR, FEEDBACK_MODES  # noqa: E402
from apo_asap.gepa_asap.adapter import AsapGEPAAdapter  # noqa: E402
from apo_asap.gepa_asap.prompt_io import (  # noqa: E402
    COMPONENT_SYSTEM,
    load_seed_candidate,
    load_seed_prompt_cfg,
    sanitize_candidate,
    save_prompt_cfg,
)
from apo_asap.gepa_asap.reflection_lm import LoggingReflectionLM  # noqa: E402
from apo_asap.prepare_data import load_jsonl  # noqa: E402
from apo_asap.scorer import evaluate_predictions  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GEPA prompt optimization for ASAP essay scoring")
    p.add_argument("--train-data", required=True)
    p.add_argument("--val-data", required=True)
    p.add_argument("--seed-prompt", required=True)
    p.add_argument("--calib-path", default=str(DATA_DIR / "split4_calibration.json"))

    p.add_argument("--gen-model", default="Qwen3-30B-A3B-Instruct-2507")
    p.add_argument("--gen-port", type=int, default=8000)
    p.add_argument("--gen-host", default="localhost")
    p.add_argument("--gen-temperature", type=float, default=0.0)
    p.add_argument("--gen-max-tokens", type=int, default=2048)

    p.add_argument("--reflection-model", default="Qwen3.8-27B")
    p.add_argument("--reflection-port", type=int, default=8001)
    p.add_argument("--reflection-host", default="localhost")
    p.add_argument("--reflection-reasoning", default="high", choices=["low", "medium", "high", "xhigh", ""])
    p.add_argument("--reflection-temperature", type=float, default=0.6)
    p.add_argument("--reflection-max-tokens", type=int, default=8192)

    p.add_argument("--feedback-mode", default="verdicts_directional", choices=list(FEEDBACK_MODES))
    p.add_argument("--max-metric-calls", type=int, default=250)
    p.add_argument("--reflection-minibatch-size", type=int, default=4)
    p.add_argument("--eval-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--display-progress-bar", action="store_true")

    p.add_argument("--save-path", default=str(APO_ASAP_ROOT / "results" / "gepa"))
    p.add_argument("--run-dir", default=None)
    return p.parse_args()


def _abspath(p: str) -> str:
    path = Path(p)
    if path.is_absolute():
        return str(path)
    if (APO_ASAP_ROOT / path).exists():
        return str(APO_ASAP_ROOT / path)
    return str(ESSAY_EVAL_ROOT / path)


def main() -> None:
    args = parse_args()
    os.environ["OPENAI_API_KEY"] = os.environ.get("OPENAI_API_KEY", "dummy")
    os.environ.setdefault("VLLM_COMPAT", "1")

    import gepa

    train_path = Path(_abspath(args.train_data))
    val_path = Path(_abspath(args.val_data))
    seed_prompt_path = Path(_abspath(args.seed_prompt))

    trainset = load_jsonl(train_path)
    valset = load_jsonl(val_path)
    seed_cfg = load_seed_prompt_cfg(seed_prompt_path)
    seed_candidate = load_seed_candidate(seed_prompt_path)

    gen_tag = args.gen_model.replace("/", "_")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stable_dir = Path(_abspath(args.save_path)) / gen_tag
    stable_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(_abspath(args.run_dir)) if args.run_dir else (stable_dir / f"train_{timestamp}")
    run_dir.mkdir(parents=True, exist_ok=True)
    work_dir = run_dir / "prompt_cache"
    work_dir.mkdir(parents=True, exist_ok=True)
    reflection_log_dir = run_dir / "reflection_llm_logs"
    reflection_log_dir.mkdir(parents=True, exist_ok=True)
    reflection_jsonl = run_dir / "reflection_calls.jsonl"

    (run_dir / "cli_args.json").write_text(json.dumps(vars(args), indent=2) + "\n", encoding="utf-8")

    adapter = AsapGEPAAdapter(
        seed_cfg=seed_cfg,
        gen_model=args.gen_model,
        gen_port=args.gen_port,
        gen_host=args.gen_host,
        gen_temperature=args.gen_temperature,
        gen_max_tokens=args.gen_max_tokens,
        feedback_mode=args.feedback_mode,
        calib_path=_abspath(args.calib_path),
        work_dir=str(work_dir),
        sanitization_log_path=str(run_dir / "sanitization_events.jsonl"),
        eval_workers=args.eval_workers,
    )

    reflection_lm = LoggingReflectionLM(
        args.reflection_model,
        port=args.reflection_port,
        host=args.reflection_host,
        max_tokens=args.reflection_max_tokens,
        temperature=args.reflection_temperature,
        reasoning_effort=args.reflection_reasoning,
        think_budget=1 if args.reflection_reasoning else 0,
        log_dir=str(reflection_log_dir),
        jsonl_path=str(reflection_jsonl),
    )

    system_reflection_template = (
        "[component: system]\n"
        "I provided an automated essay-scoring assistant with the following SYSTEM instruction "
        "used across all 8 ASAP writing prompts (persuasive Sets 1-2, source-dependent Sets 3-6, narrative Sets 7-8):\n"
        "```\n"
        "<curr_param>\n"
        "```\n\n"
        "Below are examples of student essays evaluated under this instruction, the model's outputs, "
        "and programmatic scoring feedback:\n"
        "```\n"
        "<side_info>\n"
        "```\n\n"
        "Your task is to write an improved SYSTEM instruction for the assistant.\n\n"
        "HARD CONSTRAINTS:\n"
        "1. Keep the SYSTEM instruction general across ALL 8 ASAP essay sets; do NOT hardcode prompt-specific stories or rubric tables.\n"
        "2. Do NOT insert template placeholders such as {essay}, {essay_prompt}, {tier_assets}, {r_min}, or {r_max}.\n"
        "3. Preserve strict JSON output discipline: return ONLY {\"reasoning\": \"<concise justification>\", \"score\": <integer in [R_min, R_max]>}.\n\n"
        "Provide ONLY the new SYSTEM instruction inside ``` blocks."
    )

    print("=" * 70)
    print("ASAP + GEPA prompt optimization (system-only, programmatic QWK)")
    print(f"  Generator:  {args.gen_model} @ {args.gen_host}:{args.gen_port} (T={args.gen_temperature})")
    print(f"  Reflection: {args.reflection_model} @ {args.reflection_host}:{args.reflection_port} "
          f"(reasoning={args.reflection_reasoning}, max_tokens={args.reflection_max_tokens})")
    print(f"  Seed:       {seed_prompt_path} | Feedback={args.feedback_mode}")
    print(f"  Train={len(trainset)} Select={len(valset)} | max_metric_calls={args.max_metric_calls}")
    print(f"  Run dir:    {run_dir}")
    print("=" * 70)

    result = gepa.optimize(
        seed_candidate=seed_candidate,
        trainset=trainset,
        valset=valset,
        adapter=adapter,
        reflection_lm=reflection_lm,
        candidate_selection_strategy="pareto",
        max_metric_calls=args.max_metric_calls,
        reflection_minibatch_size=args.reflection_minibatch_size,
        run_dir=str(run_dir),
        display_progress_bar=args.display_progress_bar,
        seed=args.seed,
        perfect_score=1.0,
        skip_perfect_score=True,
        reflection_prompt_template={
            COMPONENT_SYSTEM: system_reflection_template,
        },
    )

    # Evaluate select_score = 0.5*macro_set_qwk + 0.5*mean_soft_qwk across evaluated candidates
    eval_curve: List[Dict[str, Any]] = []
    best_select_idx = result.best_idx if result.best_idx is not None else 0
    best_select_score = float("-inf")
    best_select_cand = result.best_candidate

    if result.candidates:
        for idx, cand in enumerate(result.candidates):
            san = sanitize_candidate(cand, seed_candidate=seed_candidate)
            ch = adapter.candidate_hash(san)
            val_records = []
            for item in valset:
                entry = adapter._cache.get(f"{ch}::{int(item['essay_id'])}")
                if entry is not None:
                    val_records.append(entry["scored"])

            if len(val_records) == len(valset):
                agg = evaluate_predictions(val_records)
                select_sc = float(agg["select_score"])
                if select_sc > best_select_score:
                    best_select_score = select_sc
                    best_select_idx = idx
                    best_select_cand = san
                eval_curve.append(
                    {
                        "candidate_idx": idx,
                        "candidate_hash": ch,
                        "select_score": select_sc,
                        "macro_set_qwk": agg["macro_set_qwk"],
                        "mean_soft_qwk": agg["mean_soft_qwk"],
                        "within_band_pass_rate": agg["within_band_pass_rate"],
                        "valid_json_rate": agg["valid_json_rate"],
                        "gepa_val_aggregate": float(result.val_aggregate_scores[idx])
                        if result.val_aggregate_scores and idx < len(result.val_aggregate_scores)
                        else None,
                    }
                )
            else:
                eval_curve.append(
                    {
                        "candidate_idx": idx,
                        "candidate_hash": ch,
                        "select_score": None,
                        "gepa_val_aggregate": float(result.val_aggregate_scores[idx])
                        if result.val_aggregate_scores and idx < len(result.val_aggregate_scores)
                        else None,
                    }
                )

    (run_dir / "eval_curve.json").write_text(json.dumps(eval_curve, indent=2) + "\n", encoding="utf-8")

    best_clean = sanitize_candidate(best_select_cand, seed_candidate=seed_candidate)
    meta = {
        "gen_model": args.gen_model,
        "reflection_model": args.reflection_model,
        "reflection_reasoning": args.reflection_reasoning,
        "reflection_max_tokens": args.reflection_max_tokens,
        "feedback_mode": args.feedback_mode,
        "seed_prompt": str(seed_prompt_path),
        "gepa_best_idx": result.best_idx,
        "select_best_idx": best_select_idx,
        "best_select_score": best_select_score if best_select_score > float("-inf") else None,
        "total_metric_calls": result.total_metric_calls,
        "max_metric_calls": args.max_metric_calls,
        "gen_calls": adapter.total_gen_calls,
        "gen_input_tokens": adapter.total_gen_input_tokens,
        "gen_output_tokens": adapter.total_gen_output_tokens,
        "reflection_calls": len(reflection_lm.history),
        "reflection_input_tokens": reflection_lm.total_tokens_in,
        "reflection_output_tokens": reflection_lm.total_tokens_out,
        "reflection_reasoning_tokens": reflection_lm.total_reasoning_tokens,
        "reflection_jsonl": str(reflection_jsonl),
        "timestamp": datetime.now().isoformat(),
    }

    best_in_run = save_prompt_cfg(best_clean, seed_cfg, run_dir / "best_prompt.json", meta=meta)
    stable_prompt = save_prompt_cfg(best_clean, seed_cfg, stable_dir / "best_prompt.json", meta=meta)
    (run_dir / "best_candidate.json").write_text(
        json.dumps(best_clean, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (run_dir / "train_summary.json").write_text(
        json.dumps(
            {
                **meta,
                "best_prompt_path": best_in_run,
                "stable_prompt_path": stable_prompt,
                "run_dir": str(run_dir),
                "num_candidates": len(result.candidates) if result.candidates else 0,
            },
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved best prompt -> {best_in_run} (select_score={best_select_score:.4f}, idx={best_select_idx})")


if __name__ == "__main__":
    main()
