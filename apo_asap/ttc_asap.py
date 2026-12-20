#!/usr/bin/env python3
"""Test-Time Compute (TTC) baselines for ASAP Automated Essay Scoring:

1. R2R(L3): Label-free critic (Qwen3.8-27B) + refiner (Qwen3-30B-A3B), max 3 iterations,
   early stop on PASS, tracking score flips and false-positive flips on accurate drafts.
2. k=8 Best-of-k / Median@8 / RoundedMean@8 / Oracle@8 sampling at T=0.7 (seeds 0..7).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

APO_ASAP_ROOT = Path(__file__).resolve().parent
ESSAY_EVAL_ROOT = APO_ASAP_ROOT.parent
if str(ESSAY_EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(ESSAY_EVAL_ROOT))

from apo_asap.constants import PROMPTS_DIR, SET_METADATA  # noqa: E402
from apo_asap.llm_client import generate_vllm  # noqa: E402
from apo_asap.prepare_data import load_jsonl  # noqa: E402
from apo_asap.prompt_assets import (  # noqa: E402
    format_asap_messages,
    get_essay_prompt_text,
    render_tier_assets,
)
from apo_asap.scorer import (  # noqa: E402
    evaluate_predictions,
    extract_json,
    parse_score_response,
    score_prediction,
    set_midpoint,
)

GenerateFn = Callable[..., Tuple[str, float, Dict[str, Any]]]


def _render_r2r_critic_messages(
    critic_cfg: Dict[str, Any],
    item: Dict[str, Any],
    *,
    draft_score: str,
    draft_reasoning: str,
) -> Tuple[str, str]:
    essay_set = int(item["essay_set"])
    meta = SET_METADATA[essay_set]
    r_min, r_max = int(item.get("r_min", meta["r_min"])), int(item.get("r_max", meta["r_max"]))
    tier_assets = render_tier_assets("L3_expert", item)
    sys_prompt = "\n".join(critic_cfg.get("system", []))
    tmpl = "\n".join(critic_cfg.get("userTemplate", []))
    user_prompt = (
        tmpl.replace("{essay_set}", str(essay_set))
        .replace("{genre}", str(meta["genre"]))
        .replace("{r_min}", str(r_min))
        .replace("{r_max}", str(r_max))
        .replace("{essay_prompt}", get_essay_prompt_text(essay_set))
        .replace("{tier_assets}", tier_assets)
        .replace("{essay}", str(item["essay"]))
        .replace("{draft_score}", str(draft_score))
        .replace("{draft_reasoning}", str(draft_reasoning))
    )
    return sys_prompt, user_prompt.strip()


def _render_r2r_refiner_messages(
    refiner_cfg: Dict[str, Any],
    item: Dict[str, Any],
    *,
    draft_score: str,
    draft_reasoning: str,
    critic_feedback: str,
) -> Tuple[str, str]:
    essay_set = int(item["essay_set"])
    meta = SET_METADATA[essay_set]
    r_min, r_max = int(item.get("r_min", meta["r_min"])), int(item.get("r_max", meta["r_max"]))
    tier_assets = render_tier_assets("L3_expert", item)
    sys_prompt = "\n".join(refiner_cfg.get("system", []))
    tmpl = "\n".join(refiner_cfg.get("userTemplate", []))
    user_prompt = (
        tmpl.replace("{essay_set}", str(essay_set))
        .replace("{genre}", str(meta["genre"]))
        .replace("{r_min}", str(r_min))
        .replace("{r_max}", str(r_max))
        .replace("{essay_prompt}", get_essay_prompt_text(essay_set))
        .replace("{tier_assets}", tier_assets)
        .replace("{essay}", str(item["essay"]))
        .replace("{draft_score}", str(draft_score))
        .replace("{draft_reasoning}", str(draft_reasoning))
        .replace("{critic_feedback}", str(critic_feedback))
    )
    return sys_prompt, user_prompt.strip()


def _parse_draft_fields(raw_text: str, essay_set: int) -> Tuple[str, str, Optional[int]]:
    parsed_res = parse_score_response(raw_text, essay_set)
    try:
        obj = extract_json(raw_text)
        reasoning = str(obj.get("reasoning") or "").strip()
    except Exception:
        reasoning = ""
    if not reasoning:
        reasoning = (raw_text or "").strip()[:500]
    score_val = parsed_res["score_pred"] if parsed_res["valid"] else None
    score_str = str(score_val) if score_val is not None else f"INVALID ({parsed_res.get('error')})"
    return score_str, reasoning, score_val


def _parse_critic_response(raw_text: str) -> Dict[str, Any]:
    try:
        obj = extract_json(raw_text)
        verdict = str(obj.get("verdict") or "REVISE").strip().upper()
        if verdict not in ("PASS", "REVISE"):
            verdict = "REVISE"
        issues = obj.get("issues") or []
        if not isinstance(issues, list):
            issues = [str(issues)]
        adj = str(obj.get("suggested_adjustment") or "NONE").strip().upper()
        critique = str(obj.get("critique") or "").strip()
        return {
            "verdict": verdict,
            "issues": [str(x) for x in issues],
            "suggested_adjustment": adj,
            "critique": critique or "; ".join(str(x) for x in issues) or raw_text.strip()[:400],
            "valid_critic_json": True,
        }
    except Exception:
        return {
            "verdict": "PASS",
            "issues": ["Critic output could not be parsed cleanly as JSON"],
            "suggested_adjustment": "NONE",
            "critique": (raw_text or "").strip()[:400],
            "valid_critic_json": False,
        }


def _should_revise_draft(
    critic_parsed: Dict[str, Any],
    draft_score_int: Optional[int],
) -> bool:
    """Revise only on invalid drafts or a directional critic request."""
    if draft_score_int is None:
        return True
    if critic_parsed.get("verdict") != "REVISE":
        return False
    return str(critic_parsed.get("suggested_adjustment") or "NONE").upper() in {"HIGHER", "LOWER"}


def run_r2r_one(
    item: Dict[str, Any],
    *,
    draft_cfg: Dict[str, Any],
    critic_cfg: Dict[str, Any],
    refiner_cfg: Dict[str, Any],
    gen_model: str,
    gen_port: int,
    gen_host: str,
    critic_model: str,
    critic_port: int,
    critic_host: str,
    critic_reasoning: str = "medium",
    max_iterations: int = 3,
    stop_on_pass: bool = True,
    gen_max_tokens: int = 2048,
    critic_max_tokens: int = 4096,
    generate_fn: GenerateFn = generate_vllm,
) -> Dict[str, Any]:
    eid = int(item["essay_id"])
    eset = int(item["essay_set"])
    y_true = int(item["score"])

    gen_in_tok = gen_out_tok = 0
    crit_in_tok = crit_out_tok = crit_r_tok = 0

    d_sys, d_usr = format_asap_messages(draft_cfg, item)
    curr_raw, _, d_meta = generate_fn(
        gen_model,
        d_usr,
        d_sys,
        port=gen_port,
        host=gen_host,
        max_tokens=gen_max_tokens,
        temperature=0.0,
    )
    gen_in_tok += int(d_meta.get("input_tokens") or d_meta.get("prompt_tokens") or 0)
    gen_out_tok += int(d_meta.get("output_tokens") or d_meta.get("completion_tokens") or 0)

    draft_scored = score_prediction(curr_raw, y_true, eset)
    draft_score_str, draft_reasoning, draft_score_int = _parse_draft_fields(curr_raw, eset)

    curr_raw_best = curr_raw
    curr_score_str = draft_score_str
    curr_reasoning = draft_reasoning
    curr_score_int = draft_score_int

    trace: List[Dict[str, Any]] = []
    iters_used = 0
    for it in range(1, int(max_iterations) + 1):
        c_sys, c_usr = _render_r2r_critic_messages(
            critic_cfg,
            item,
            draft_score=curr_score_str,
            draft_reasoning=curr_reasoning,
        )
        c_raw, _, c_meta = generate_fn(
            critic_model,
            c_usr,
            c_sys,
            port=critic_port,
            host=critic_host,
            max_tokens=critic_max_tokens,
            temperature=0.0,
            reasoning_effort=critic_reasoning,
            think_budget=1 if critic_reasoning else 0,
        )
        crit_in_tok += int(c_meta.get("input_tokens") or c_meta.get("prompt_tokens") or 0)
        crit_out_tok += int(c_meta.get("output_tokens") or c_meta.get("completion_tokens") or 0)
        crit_r_tok += int(c_meta.get("reasoning_tokens") or 0)

        critic_parsed = _parse_critic_response(c_raw)
        iters_used = it
        step_rec: Dict[str, Any] = {
            "iteration": it,
            "score_before": curr_score_int,
            "critic": critic_parsed,
        }
        if stop_on_pass and not _should_revise_draft(critic_parsed, curr_score_int):
            step_rec["action"] = "STOP_PASS" if critic_parsed["verdict"] == "PASS" else "STOP_KEEP_DRAFT"
            trace.append(step_rec)
            break

        fb_str = (
            f"Verdict: {critic_parsed['verdict']} | "
            f"Suggested Adjustment: {critic_parsed['suggested_adjustment']}\n"
            f"Issues: {'; '.join(critic_parsed['issues'])}\n"
            f"Critique: {critic_parsed['critique']}"
        )
        r_sys, r_usr = _render_r2r_refiner_messages(
            refiner_cfg,
            item,
            draft_score=curr_score_str,
            draft_reasoning=curr_reasoning,
            critic_feedback=fb_str,
        )
        r_raw, _, r_meta = generate_fn(
            gen_model,
            r_usr,
            r_sys,
            port=gen_port,
            host=gen_host,
            max_tokens=gen_max_tokens,
            temperature=0.0,
        )
        gen_in_tok += int(r_meta.get("input_tokens") or r_meta.get("prompt_tokens") or 0)
        gen_out_tok += int(r_meta.get("output_tokens") or r_meta.get("completion_tokens") or 0)

        new_score_str, new_reasoning, new_score_int = _parse_draft_fields(r_raw, eset)
        step_rec["action"] = "REVISED"
        step_rec["score_after"] = new_score_int
        trace.append(step_rec)

        curr_raw_best = r_raw
        curr_score_str = new_score_str
        curr_reasoning = new_reasoning
        curr_score_int = new_score_int

    final_scored = score_prediction(curr_raw_best, y_true, eset)
    final_scored["essay_id"] = eid
    draft_scored["essay_id"] = eid

    draft_accurate = bool(draft_scored["within_band_pass"])
    score_flipped = draft_scored["score_pred"] != final_scored["score_pred"]
    accurate_flipped = draft_accurate and score_flipped

    return {
        "essay_id": eid,
        "essay_set": eset,
        "score_true": y_true,
        "draft_raw": curr_raw,
        "final_raw": curr_raw_best,
        "draft_scored": draft_scored,
        "final_scored": final_scored,
        "iterations_used": iters_used,
        "score_flipped": score_flipped,
        "accurate_draft": draft_accurate,
        "accurate_draft_flipped": accurate_flipped,
        "trace": trace,
        "tokens": {
            "gen_input_tokens": gen_in_tok,
            "gen_output_tokens": gen_out_tok,
            "critic_input_tokens": crit_in_tok,
            "critic_output_tokens": crit_out_tok,
            "critic_reasoning_tokens": crit_r_tok,
        },
    }


def _aggregate_k_samples(
    samples: List[Dict[str, Any]],
    *,
    essay_set: int,
    score_true: int,
    essay_id: int,
) -> Dict[str, Any]:
    meta = SET_METADATA[essay_set]
    r_min, r_max = int(meta["r_min"]), int(meta["r_max"])
    valid_preds = [s["score_pred"] for s in samples if s["valid_json"] and type(s["score_pred"]) is int]

    if valid_preds:
        med_val = int(round(statistics.median(valid_preds)))
        med_val = max(r_min, min(r_max, med_val))
        mean_val = int(round(sum(valid_preds) / len(valid_preds)))
        mean_val = max(r_min, min(r_max, mean_val))
        med_raw = json.dumps({"reasoning": "Median@k aggregate", "score": med_val})
        mean_raw = json.dumps({"reasoning": "RoundedMean@k aggregate", "score": mean_val})
    else:
        med_raw = "INVALID_ALL_K"
        mean_raw = "INVALID_ALL_K"

    best_sample = max(
        samples,
        key=lambda s: (
            float(s["soft_qwk"]),
            1 if s["valid_json"] else 0,
            -abs((s["score_pred"] if type(s["score_pred"]) is int else set_midpoint(essay_set)) - score_true),
        ),
    )

    med_scored = score_prediction(med_raw, score_true, essay_set)
    mean_scored = score_prediction(mean_raw, score_true, essay_set)
    oracle_scored = dict(best_sample)
    first_scored = dict(samples[0])
    for rec in (med_scored, mean_scored, oracle_scored, first_scored):
        rec["essay_id"] = essay_id

    return {
        "median": med_scored,
        "rounded_mean": mean_scored,
        "oracle": oracle_scored,
        "first": first_scored,
    }


def run_k_sample_one(
    item: Dict[str, Any],
    *,
    prompt_cfg: Dict[str, Any],
    gen_model: str,
    gen_port: int,
    gen_host: str,
    k: int = 8,
    temperature: float = 0.7,
    seeds: Optional[List[int]] = None,
    gen_max_tokens: int = 2048,
    generate_fn: GenerateFn = generate_vllm,
) -> Dict[str, Any]:
    eid = int(item["essay_id"])
    eset = int(item["essay_set"])
    y_true = int(item["score"])
    use_seeds = seeds if seeds is not None else list(range(k))
    sys_prompt, usr_prompt = format_asap_messages(prompt_cfg, item)

    samples: List[Dict[str, Any]] = []
    in_tok = out_tok = 0
    for s in use_seeds[:k]:
        raw, _, meta = generate_fn(
            gen_model,
            usr_prompt,
            sys_prompt,
            port=gen_port,
            host=gen_host,
            max_tokens=gen_max_tokens,
            temperature=temperature,
            seed=int(s),
        )
        in_tok += int(meta.get("input_tokens") or meta.get("prompt_tokens") or 0)
        out_tok += int(meta.get("output_tokens") or meta.get("completion_tokens") or 0)
        sc = score_prediction(raw, y_true, eset)
        sc["essay_id"] = eid
        sc["seed"] = int(s)
        sc["raw_response"] = raw
        samples.append(sc)

    aggs = _aggregate_k_samples(samples, essay_set=eset, score_true=y_true, essay_id=eid)
    return {
        "essay_id": eid,
        "essay_set": eset,
        "score_true": y_true,
        "k": len(samples),
        "samples": samples,
        **aggs,
        "tokens": {
            "gen_input_tokens": in_tok,
            "gen_output_tokens": out_tok,
        },
    }


def run_r2r_dataset(
    items: List[Dict[str, Any]],
    *,
    draft_prompt_path: Path,
    critic_prompt_path: Path,
    refiner_prompt_path: Path,
    out_dir: Path,
    gen_model: str = "Qwen3-30B-A3B-Instruct-2507",
    gen_port: int = 8000,
    gen_host: str = "localhost",
    critic_model: str = "Qwen3.8-27B",
    critic_port: int = 8001,
    critic_host: str = "localhost",
    critic_reasoning: str = "medium",
    max_iterations: int = 3,
    stop_on_pass: bool = True,
    workers: int = 4,
    generate_fn: GenerateFn = generate_vllm,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    draft_cfg = json.loads(draft_prompt_path.read_text(encoding="utf-8"))
    critic_cfg = json.loads(critic_prompt_path.read_text(encoding="utf-8"))
    refiner_cfg = json.loads(refiner_prompt_path.read_text(encoding="utf-8"))

    rows_by_idx: Dict[int, Dict[str, Any]] = {}
    if workers <= 1:
        for i, item in enumerate(items):
            rows_by_idx[i] = run_r2r_one(
                item,
                draft_cfg=draft_cfg,
                critic_cfg=critic_cfg,
                refiner_cfg=refiner_cfg,
                gen_model=gen_model,
                gen_port=gen_port,
                gen_host=gen_host,
                critic_model=critic_model,
                critic_port=critic_port,
                critic_host=critic_host,
                critic_reasoning=critic_reasoning,
                max_iterations=max_iterations,
                stop_on_pass=stop_on_pass,
                generate_fn=generate_fn,
            )
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(
                    run_r2r_one,
                    item,
                    draft_cfg=draft_cfg,
                    critic_cfg=critic_cfg,
                    refiner_cfg=refiner_cfg,
                    gen_model=gen_model,
                    gen_port=gen_port,
                    gen_host=gen_host,
                    critic_model=critic_model,
                    critic_port=critic_port,
                    critic_host=critic_host,
                    critic_reasoning=critic_reasoning,
                    max_iterations=max_iterations,
                    stop_on_pass=stop_on_pass,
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

    draft_eval = evaluate_predictions([r["draft_scored"] for r in ordered])
    final_eval = evaluate_predictions([r["final_scored"] for r in ordered])
    n_total = len(ordered)
    n_flipped = sum(1 for r in ordered if r["score_flipped"])
    n_acc = sum(1 for r in ordered if r["accurate_draft"])
    n_acc_flipped = sum(1 for r in ordered if r["accurate_draft_flipped"])
    fp_flip_rate = (n_acc_flipped / n_acc) if n_acc else 0.0
    macro_delta = float(final_eval["macro_set_qwk"]) - float(draft_eval["macro_set_qwk"])
    gate2_pass = (fp_flip_rate < 0.35) and (macro_delta >= 0.0)

    tok_sum = {
        k: sum(int(r["tokens"][k]) for r in ordered)
        for k in (
            "gen_input_tokens",
            "gen_output_tokens",
            "critic_input_tokens",
            "critic_output_tokens",
            "critic_reasoning_tokens",
        )
    }

    summary = {
        "mode": "r2r",
        "n": n_total,
        "draft_prompt": str(draft_prompt_path),
        "gen_model": gen_model,
        "critic_model": critic_model,
        "critic_reasoning": critic_reasoning,
        "max_iterations": max_iterations,
        "stop_on_pass": stop_on_pass,
        "mean_iterations": sum(r["iterations_used"] for r in ordered) / max(1, n_total),
        "score_flip_count": n_flipped,
        "score_flip_rate": n_flipped / max(1, n_total),
        "accurate_draft_count": n_acc,
        "accurate_draft_flipped_count": n_acc_flipped,
        "accurate_draft_fp_flip_rate": fp_flip_rate,
        "macro_qwk_delta_vs_draft": macro_delta,
        "gate2_pass": gate2_pass,
        "draft_metrics": draft_eval,
        "final_metrics": final_eval,
        "token_totals": tok_sum,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_k_sample_dataset(
    items: List[Dict[str, Any]],
    *,
    prompt_path: Path,
    out_dir: Path,
    gen_model: str = "Qwen3-30B-A3B-Instruct-2507",
    gen_port: int = 8000,
    gen_host: str = "localhost",
    k: int = 8,
    temperature: float = 0.7,
    workers: int = 4,
    generate_fn: GenerateFn = generate_vllm,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_cfg = json.loads(prompt_path.read_text(encoding="utf-8"))
    rows_by_idx: Dict[int, Dict[str, Any]] = {}

    if workers <= 1:
        for i, item in enumerate(items):
            rows_by_idx[i] = run_k_sample_one(
                item,
                prompt_cfg=prompt_cfg,
                gen_model=gen_model,
                gen_port=gen_port,
                gen_host=gen_host,
                k=k,
                temperature=temperature,
                generate_fn=generate_fn,
            )
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(
                    run_k_sample_one,
                    item,
                    prompt_cfg=prompt_cfg,
                    gen_model=gen_model,
                    gen_port=gen_port,
                    gen_host=gen_host,
                    k=k,
                    temperature=temperature,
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

    tok_sum = {
        "gen_input_tokens": sum(int(r["tokens"]["gen_input_tokens"]) for r in ordered),
        "gen_output_tokens": sum(int(r["tokens"]["gen_output_tokens"]) for r in ordered),
    }
    summary = {
        "mode": "k_sample",
        "n": len(ordered),
        "k": k,
        "temperature": temperature,
        "prompt_path": str(prompt_path),
        "gen_model": gen_model,
        "first_sample_metrics": evaluate_predictions([r["first"] for r in ordered]),
        "median_metrics": evaluate_predictions([r["median"] for r in ordered]),
        "rounded_mean_metrics": evaluate_predictions([r["rounded_mean"] for r in ordered]),
        "oracle_metrics": evaluate_predictions([r["oracle"] for r in ordered]),
        "token_totals": tok_sum,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="ASAP Test-Time Compute (R2R & k=8 sampling)")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_r2r = sub.add_parser("r2r", help="Run label-free R2R(L3) critic-refiner loop")
    p_r2r.add_argument("--data", required=True)
    p_r2r.add_argument("--out-dir", required=True)
    p_r2r.add_argument("--draft-prompt", default=str(PROMPTS_DIR / "asap_L3_expert.json"))
    p_r2r.add_argument("--critic-prompt", default=str(PROMPTS_DIR / "asap_r2r_critic.json"))
    p_r2r.add_argument("--refiner-prompt", default=str(PROMPTS_DIR / "asap_r2r_refiner.json"))
    p_r2r.add_argument("--gen-model", default="Qwen3-30B-A3B-Instruct-2507")
    p_r2r.add_argument("--gen-port", type=int, default=8000)
    p_r2r.add_argument("--gen-host", default="localhost")
    p_r2r.add_argument("--critic-model", default="Qwen3.8-27B")
    p_r2r.add_argument("--critic-port", type=int, default=8001)
    p_r2r.add_argument("--critic-host", default="localhost")
    p_r2r.add_argument("--critic-reasoning", default="medium", choices=["low", "medium", "high", "xhigh", ""])
    p_r2r.add_argument("--max-iterations", type=int, default=3)
    p_r2r.add_argument("--no-stop-on-pass", action="store_true")
    p_r2r.add_argument("--workers", type=int, default=4)
    p_r2r.add_argument("--enforce-gate2", action="store_true")

    p_k = sub.add_parser("k_sample", help="Run k-sample (Median@k / RoundedMean@k / Oracle@k) at T=0.7")
    p_k.add_argument("--data", required=True)
    p_k.add_argument("--out-dir", required=True)
    p_k.add_argument("--prompt", required=True)
    p_k.add_argument("--gen-model", default="Qwen3-30B-A3B-Instruct-2507")
    p_k.add_argument("--gen-port", type=int, default=8000)
    p_k.add_argument("--gen-host", default="localhost")
    p_k.add_argument("--k", type=int, default=8)
    p_k.add_argument("--temperature", type=float, default=0.7)
    p_k.add_argument("--workers", type=int, default=4)

    args = p.parse_args()
    items = load_jsonl(args.data)

    if args.cmd == "r2r":
        summary = run_r2r_dataset(
            items,
            draft_prompt_path=Path(args.draft_prompt),
            critic_prompt_path=Path(args.critic_prompt),
            refiner_prompt_path=Path(args.refiner_prompt),
            out_dir=Path(args.out_dir),
            gen_model=args.gen_model,
            gen_port=args.gen_port,
            gen_host=args.gen_host,
            critic_model=args.critic_model,
            critic_port=args.critic_port,
            critic_host=args.critic_host,
            critic_reasoning=args.critic_reasoning,
            max_iterations=args.max_iterations,
            stop_on_pass=not args.no_stop_on_pass,
            workers=args.workers,
        )
        print(json.dumps({
            "draft_macro_qwk": summary["draft_metrics"]["macro_set_qwk"],
            "final_macro_qwk": summary["final_metrics"]["macro_set_qwk"],
            "accurate_draft_fp_flip_rate": summary["accurate_draft_fp_flip_rate"],
            "gate2_pass": summary["gate2_pass"],
        }, indent=2))
        if args.enforce_gate2 and not summary["gate2_pass"]:
            sys.exit(2)
    else:
        summary = run_k_sample_dataset(
            items,
            prompt_path=Path(args.prompt),
            out_dir=Path(args.out_dir),
            gen_model=args.gen_model,
            gen_port=args.gen_port,
            gen_host=args.gen_host,
            k=args.k,
            temperature=args.temperature,
            workers=args.workers,
        )
        print(json.dumps({
            "first_macro_qwk": summary["first_sample_metrics"]["macro_set_qwk"],
            "median_macro_qwk": summary["median_metrics"]["macro_set_qwk"],
            "rounded_mean_macro_qwk": summary["rounded_mean_metrics"]["macro_set_qwk"],
            "oracle_macro_qwk": summary["oracle_metrics"]["macro_set_qwk"],
        }, indent=2))


if __name__ == "__main__":
    main()
