#!/usr/bin/env python3
"""Offline ACE playbook evolution for ASAP Automated Essay Scoring.

Uses:
  - Generator: Qwen3-30B-A3B-Instruct-2507 (vLLM GEN port)
  - Reflector + Curator: Qwen3.8-27B (or Qwen3-30B-A3B for Exp 2B self-reflection)
  - Programmatic QWK-aligned feedback (zero judge LLM, zero ground-truth leakage)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

APO_ASAP_ROOT = Path(__file__).resolve().parent.parent
ESSAY_EVAL_ROOT = APO_ASAP_ROOT.parent
_DEFAULT_ACE_FRAMEWORK = (
    "/vast/xli/bkb45/ace-framework"
    if os.path.isdir("/vast/xli/bkb45/ace-framework")
    else "/ix1/xli/bkb45/GEAR/ace-framework"
)
ACE_FRAMEWORK = os.environ.get("ACE_FRAMEWORK", _DEFAULT_ACE_FRAMEWORK)

# ace-framework uses top-level `import utils` (utils.py)
if str(ESSAY_EVAL_ROOT) in sys.path:
    sys.path.remove(str(ESSAY_EVAL_ROOT))
if ACE_FRAMEWORK in sys.path:
    sys.path.remove(ACE_FRAMEWORK)
sys.path.insert(0, ACE_FRAMEWORK)
sys.path.insert(1, str(ESSAY_EVAL_ROOT))

from apo_asap.constants import DATA_DIR, FEEDBACK_MODES  # noqa: E402
from apo_asap.llm_client import (  # noqa: E402
    extract_reasoning_and_content,
    normalize_reasoning_effort_for_model,
)
from apo_asap.prepare_data import load_jsonl  # noqa: E402


def _install_offline_tiktoken_fallback() -> None:
    """Fall back to local Qwen tokenizer or regex estimator if tiktoken BPE fetch fails."""
    import tiktoken

    if getattr(tiktoken.get_encoding, "_asap_offline_wrapped", False) is True:
        return

    orig_get_encoding = tiktoken.get_encoding

    class _OfflineFallbackEncoding:
        def __init__(self, name: str, hf_tok: Any = None) -> None:
            self.name = name
            self._hf_tok = hf_tok

        def encode(self, text: str, *args: Any, **kwargs: Any) -> list[int]:
            if self._hf_tok is not None:
                return list(self._hf_tok.encode(text, add_special_tokens=False))
            return [i for i, _ in enumerate(re.findall(r"\S+", text or ""))]

        def decode(self, tokens: list[int], *args: Any, **kwargs: Any) -> str:
            if self._hf_tok is not None:
                return str(self._hf_tok.decode(tokens))
            return " ".join(str(t) for t in tokens)

    def _safe_get_encoding(encoding_name: str):
        try:
            return orig_get_encoding(encoding_name)
        except Exception as exc:
            model_root = os.environ.get("MODEL_DIR", "/vast/xli/bkb45/models")
            hf_tok = None
            for sub in ("Qwen3-30B-A3B-Instruct-2507", "Qwen3.8-27B"):
                cand = os.path.join(model_root, sub)
                if os.path.isfile(os.path.join(cand, "tokenizer.json")):
                    try:
                        from transformers import AutoTokenizer

                        hf_tok = AutoTokenizer.from_pretrained(cand, local_files_only=True)
                        break
                    except Exception:
                        pass
            print(
                f"[ACE] tiktoken.get_encoding({encoding_name!r}) offline fallback "
                f"({'HF local tokenizer' if hf_tok is not None else 'regex'}): {exc}"
            )
            return _OfflineFallbackEncoding(encoding_name, hf_tok=hf_tok)

    _safe_get_encoding._asap_offline_wrapped = True  # type: ignore[attr-defined]
    tiktoken.get_encoding = _safe_get_encoding


def _patch_ace_prompts() -> None:
    """Replace GEAR ReAct prompts with ASAP templates in ace-framework modules."""
    if ACE_FRAMEWORK in sys.path:
        sys.path.remove(ACE_FRAMEWORK)
    sys.path.insert(0, ACE_FRAMEWORK)
    _install_offline_tiktoken_fallback()
    from apo_asap.ace_asap.prompts import (
        ASAP_SECTION_SLUGS,
        CURATOR_PROMPT,
        CURATOR_PROMPT_NO_GT,
        GENERATOR_PROMPT,
        REFLECTOR_PROMPT,
        REFLECTOR_PROMPT_NO_GT,
    )

    import ace.prompts.generator as gen_p
    import ace.prompts.reflector as ref_p
    import ace.prompts.curator as cur_p
    import ace.core.generator as gen_core
    import ace.core.reflector as ref_core
    import ace.core.curator as cur_core
    import utils as ace_utils

    gen_p.GENERATOR_PROMPT = GENERATOR_PROMPT
    gen_core.GENERATOR_PROMPT = GENERATOR_PROMPT

    ref_p.REFLECTOR_PROMPT = REFLECTOR_PROMPT
    ref_p.REFLECTOR_PROMPT_NO_GT = REFLECTOR_PROMPT_NO_GT
    ref_core.REFLECTOR_PROMPT = REFLECTOR_PROMPT
    ref_core.REFLECTOR_PROMPT_NO_GT = REFLECTOR_PROMPT_NO_GT

    cur_p.CURATOR_PROMPT = CURATOR_PROMPT
    cur_p.CURATOR_PROMPT_NO_GT = CURATOR_PROMPT_NO_GT
    cur_core.CURATOR_PROMPT = CURATOR_PROMPT
    cur_core.CURATOR_PROMPT_NO_GT = CURATOR_PROMPT_NO_GT

    orig_slug = ace_utils.get_section_slug

    def asap_slug(section_name: str) -> str:
        clean = section_name.lower().strip().replace(" ", "_").replace("&", "and").replace("-", "_")
        if clean in ASAP_SECTION_SLUGS:
            return ASAP_SECTION_SLUGS[clean]
        return orig_slug(section_name)

    ace_utils.get_section_slug = asap_slug


def patch_ace_timed_llm_call(
    *,
    rc_reasoning: str = "high",
    rc_temperature: float = 0.6,
    gen_temperature: float = 0.0,
    calls_jsonl_path: Optional[str] = None,
):
    """Monkey-patch ace-framework's llm.timed_llm_call for vLLM + verbatim <think> capture."""
    import llm as ace_llm
    from logger import log_llm_call

    jsonl_lock = threading.Lock()
    token_totals = {
        "gen_calls": 0,
        "gen_input_tokens": 0,
        "gen_output_tokens": 0,
        "rc_calls": 0,
        "rc_input_tokens": 0,
        "rc_output_tokens": 0,
        "rc_reasoning_tokens": 0,
    }

    def asap_timed_llm_call(
        client,
        api_provider,
        model,
        prompt,
        role,
        call_id,
        max_tokens=4096,
        log_dir=None,
        sleep_seconds=15,
        retries_on_timeout=1000,
        attempt=1,
        use_json_mode=False,
    ):
        start_time = time.time()
        prompt_time = time.time()
        is_rc = role in ("reflector", "curator")
        max_retries = min(max(int(retries_on_timeout), 1), 4)
        req_max_tokens = int(max_tokens or 4096)
        if not is_rc:
            req_max_tokens = min(req_max_tokens, 2048)
        ctx_shrinks = 0
        retry_idx = 0
        rc_thinking_override: Optional[bool] = None
        rc_reasoning_override: Optional[str] = None

        while retry_idx < max_retries + ctx_shrinks:
            try:
                if os.environ.get("VLLM_COMPAT", "1") == "1":
                    max_tokens_key = "max_tokens"
                elif api_provider == "openai":
                    max_tokens_key = "max_completion_tokens"
                else:
                    max_tokens_key = "max_tokens"

                temp = rc_temperature if is_rc else gen_temperature
                api_params: Dict[str, Any] = {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temp,
                    max_tokens_key: req_max_tokens,
                }
                if use_json_mode:
                    api_params["response_format"] = {"type": "json_object"}

                eff_reasoning = ""
                if is_rc and rc_reasoning:
                    use_thinking = True if rc_thinking_override is None else rc_thinking_override
                    target_effort = rc_reasoning if rc_reasoning_override is None else rc_reasoning_override
                    eff_reasoning = normalize_reasoning_effort_for_model(model, target_effort) if use_thinking else ""
                    api_params["extra_body"] = {
                        "chat_template_kwargs": {"enable_thinking": use_thinking}
                    }
                    if use_thinking and eff_reasoning and eff_reasoning != "xhigh":
                        api_params["reasoning_effort"] = eff_reasoning

                call_start = time.time()
                response = client.chat.completions.create(**api_params)
                call_end = time.time()

                if not response or not response.choices:
                    raise RuntimeError("Empty response from API")

                choice = response.choices[0]
                message = choice.message
                raw_content = getattr(message, "content", None)
                if raw_content is None:
                    fin_reason = getattr(choice, "finish_reason", None)
                    if is_rc and fin_reason == "length":
                        if ctx_shrinks == 0 and req_max_tokens < 12288:
                            req_max_tokens = 12288
                        elif rc_reasoning_override is None and rc_thinking_override is None:
                            rc_reasoning_override = "low"
                        else:
                            rc_thinking_override = False
                    raise RuntimeError(f"API returned None content (finish_reason={fin_reason})")

                usage = getattr(response, "usage", None)
                reasoning_text, reasoning_tokens, clean_content = extract_reasoning_and_content(
                    message, usage, raw_content
                )
                response_time = time.time()
                total_time = response_time - start_time
                finish_reason = getattr(choice, "finish_reason", None)
                in_tok = int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
                out_tok = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0

                call_info = {
                    "role": role,
                    "call_id": call_id,
                    "model": model,
                    "prompt": prompt,
                    "response": clean_content,
                    "reasoning_text": reasoning_text,
                    "reasoning_tokens": reasoning_tokens,
                    "reasoning_effort": rc_reasoning if is_rc else "",
                    "effective_reasoning_effort": eff_reasoning if is_rc else "",
                    "finish_reason": finish_reason,
                    "prompt_time": prompt_time - start_time,
                    "response_time": response_time - prompt_time,
                    "total_time": total_time,
                    "call_time": call_end - call_start,
                    "prompt_length": len(prompt),
                    "response_length": len(clean_content),
                    "prompt_num_tokens": in_tok,
                    "response_num_tokens": out_tok,
                }

                with jsonl_lock:
                    if is_rc:
                        token_totals["rc_calls"] += 1
                        token_totals["rc_input_tokens"] += in_tok
                        token_totals["rc_output_tokens"] += out_tok
                        token_totals["rc_reasoning_tokens"] += reasoning_tokens
                    else:
                        token_totals["gen_calls"] += 1
                        token_totals["gen_input_tokens"] += in_tok
                        token_totals["gen_output_tokens"] += out_tok

                    if calls_jsonl_path:
                        with open(calls_jsonl_path, "a", encoding="utf-8") as jf:
                            jf.write(
                                json.dumps(
                                    {
                                        "role": role,
                                        "call_id": call_id,
                                        "model": model,
                                        "reasoning_effort": rc_reasoning if is_rc else "",
                                        "effective_reasoning_effort": eff_reasoning if is_rc else "",
                                        "finish_reason": finish_reason,
                                        "prompt_tokens": in_tok,
                                        "completion_tokens": out_tok,
                                        "reasoning_tokens": reasoning_tokens,
                                        "reasoning_text": reasoning_text if is_rc else "",
                                        "response_preview": clean_content[:500] if is_rc else clean_content[:200],
                                        "call_time": round(call_end - call_start, 3),
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )

                if log_dir:
                    log_llm_call(log_dir, call_info)
                return clean_content, call_info
            except Exception as exc:
                err_str = str(exc)
                m_ctx = re.search(r"maximum context length is (\d+) tokens", err_str)
                m_inp = re.search(
                    r"(?:(\d+) in the messages|has (\d+) input tokens|contains at least (\d+) input tokens)",
                    err_str,
                )
                min_floor = 256 if not is_rc else 1024
                if m_ctx and m_inp and ctx_shrinks < 12 and req_max_tokens > min_floor:
                    ctx_limit = int(m_ctx.group(1))
                    inp_tokens = int(next(g for g in m_inp.groups() if g is not None))
                    # vLLM can report "at least" input tokens, and the reported count
                    # has grown by about 65 tokens between curator retries. Keep a
                    # wider margin so a retry does not remain one token over the limit.
                    fit_budget = max(min_floor, ctx_limit - inp_tokens - 512)
                    shrunk = fit_budget if fit_budget < req_max_tokens else max(min_floor, req_max_tokens // 2)
                    if shrunk < req_max_tokens:
                        print(
                            f"[{role.upper()}] Shrinking max_tokens {req_max_tokens} -> {shrunk} "
                            f"(ctx_limit={ctx_limit}, input_tokens={inp_tokens})"
                        )
                        req_max_tokens = shrunk
                        ctx_shrinks += 1
                        retry_idx += 1
                        continue

                if retry_idx + 1 >= max_retries + ctx_shrinks:
                    if str(call_id).startswith(("train_", "test_")) or role in ("reflector", "curator", "generator"):
                        fallback = "INCORRECT_DUE_TO_EMPTY_RESPONSE"
                        call_info = {
                            "role": role,
                            "call_id": call_id,
                            "model": model,
                            "prompt": prompt,
                            "response": fallback,
                            "reasoning_text": "",
                            "reasoning_tokens": 0,
                            "reasoning_effort": rc_reasoning if is_rc else "",
                            "error": err_str,
                        }
                        if log_dir:
                            log_llm_call(log_dir, call_info)
                        return fallback, call_info
                    raise
                delay = min(float(sleep_seconds), 2.0 * (retry_idx + 1))
                print(f"[{role.upper()}] Retry {retry_idx + 1}/{max_retries + ctx_shrinks} after error: {exc}")
                retry_idx += 1
                time.sleep(delay)

    ace_llm.timed_llm_call = asap_timed_llm_call
    for mod_name in ("ace.core.generator", "ace.core.reflector", "ace.core.curator"):
        mod = sys.modules.get(mod_name)
        if mod is not None:
            setattr(mod, "timed_llm_call", asap_timed_llm_call)
    return token_totals


def _patch_reflector_feedback(ace_obj, processor) -> None:
    """Inject programmatic ASAP feedback into Reflector.reflect calls."""
    orig = ace_obj.reflector.reflect

    def reflect_with_feedback(*args, **kwargs):
        fb = getattr(processor, "last_env_feedback", "") or ""
        if fb:
            kwargs["environment_feedback"] = fb
        return orig(*args, **kwargs)

    ace_obj.reflector.reflect = reflect_with_feedback


def _patch_val_checkpoint_logger(processor, val_checkpoints: List[Dict[str, Any]]) -> None:
    """Capture select-set validation checkpoints cleanly from ace.ace.evaluate_test_set."""
    import ace.ace as ace_mod

    orig_eval = ace_mod.evaluate_test_set

    def wrapped_eval(data_processor, generator, playbook, test_samples, *args, **kwargs):
        res, err = orig_eval(data_processor, generator, playbook, test_samples, *args, **kwargs)
        with processor._lock:
            latest = dict(processor.eval_history[-1]) if processor.eval_history else {}
        if latest:
            latest["checkpoint_idx"] = len(val_checkpoints) + 1
            latest["playbook_words"] = len((playbook or "").split())
            latest["playbook_chars"] = len(playbook or "")
            latest["playbook"] = playbook
            val_checkpoints.append(latest)
            processor.val_eval_history.append(
                {k: v for k, v in latest.items() if k != "playbook"}
            )
        return res, err

    ace_mod.evaluate_test_set = wrapped_eval


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ACE offline playbook evolution for ASAP essay scoring")
    p.add_argument("--train-data", required=True)
    p.add_argument("--val-data", required=True)
    p.add_argument("--seed-prompt", required=True)
    p.add_argument("--calib-path", default=str(DATA_DIR / "split4_calibration.json"))

    p.add_argument("--gen-model", default="Qwen3-30B-A3B-Instruct-2507")
    p.add_argument("--gen-port", type=int, default=8000)
    p.add_argument("--gen-host", default="localhost")
    p.add_argument("--gen-temperature", type=float, default=0.0)

    p.add_argument("--rc-model", default="Qwen3.8-27B")
    p.add_argument("--rc-port", type=int, default=8001)
    p.add_argument("--rc-host", default="localhost")
    p.add_argument("--rc-reasoning", default="high", choices=["low", "medium", "high", "xhigh", ""])
    p.add_argument("--rc-temperature", type=float, default=0.6)

    p.add_argument("--feedback-mode", default="verdicts_directional", choices=list(FEEDBACK_MODES))
    p.add_argument("--num-epochs", type=int, default=5)
    p.add_argument("--curator-freq", type=int, default=3)
    p.add_argument("--max-num-rounds", type=int, default=3)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--playbook-token-budget", type=int, default=80000)
    p.add_argument("--eval-steps", type=int, default=24)
    p.add_argument("--save-steps", type=int, default=24)
    p.add_argument("--test-workers", type=int, default=1)

    p.add_argument("--save-path", default=str(APO_ASAP_ROOT / "results" / "ace"))
    p.add_argument("--run-dir", default=None)
    p.add_argument("--task-name", default="asap_ace")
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
    os.environ["VLLM_GEN_PORT"] = str(args.gen_port)
    os.environ["VLLM_RC_PORT"] = str(args.rc_port)
    os.environ["OPENAI_BASE_URL_GEN"] = f"http://{args.gen_host}:{args.gen_port}/v1"
    os.environ["OPENAI_BASE_URL_RC"] = f"http://{args.rc_host}:{args.rc_port}/v1"
    os.environ["OPENAI_API_KEY"] = os.environ.get("OPENAI_API_KEY", "dummy")
    os.environ.setdefault("VLLM_COMPAT", "1")

    _patch_ace_prompts()

    from ace import ACE
    from apo_asap.ace_asap.data_processor import AsapDataProcessor
    from apo_asap.ace_asap.playbook_inject import materialize_ace_prompt
    from apo_asap.ace_asap.prompts import ASAP_EMPTY_PLAYBOOK

    train_path = Path(_abspath(args.train_data))
    val_path = Path(_abspath(args.val_data))
    seed_prompt_path = Path(_abspath(args.seed_prompt))
    calib_path = _abspath(args.calib_path)

    seed_cfg = json.loads(seed_prompt_path.read_text(encoding="utf-8"))
    train_raw = load_jsonl(train_path)
    val_raw = load_jsonl(val_path)

    gen_tag = args.gen_model.replace("/", "_")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stable_dir = Path(_abspath(args.save_path)) / gen_tag
    stable_dir.mkdir(parents=True, exist_ok=True)
    save_dir = Path(_abspath(args.run_dir)) if args.run_dir else (stable_dir / f"train_{timestamp}")
    save_dir.mkdir(parents=True, exist_ok=True)

    calls_jsonl = str(save_dir / "ace_llm_calls.jsonl")
    token_totals = patch_ace_timed_llm_call(
        rc_reasoning=args.rc_reasoning,
        rc_temperature=args.rc_temperature,
        gen_temperature=args.gen_temperature,
        calls_jsonl_path=calls_jsonl,
    )

    processor = AsapDataProcessor(
        seed_cfg=seed_cfg,
        feedback_mode=args.feedback_mode,
        calib_path=calib_path,
        task_name=args.task_name,
    )
    val_checkpoints: List[Dict[str, Any]] = []
    _patch_val_checkpoint_logger(processor, val_checkpoints)

    train_samples = processor.process_task_data(train_raw)
    val_samples = processor.process_task_data(val_raw)

    (save_dir / "cli_args.json").write_text(json.dumps(vars(args), indent=2) + "\n", encoding="utf-8")

    print("=" * 70)
    print("ASAP + ACE offline playbook evolution (zero judge LLM, programmatic QWK)")
    print(f"  Generator:         {args.gen_model} @ {args.gen_host}:{args.gen_port} (T={args.gen_temperature})")
    print(f"  Reflector/Curator: {args.rc_model} @ {args.rc_host}:{args.rc_port} (reasoning={args.rc_reasoning!r})")
    print(f"  Seed prompt:       {seed_prompt_path} | Feedback={args.feedback_mode}")
    print(f"  Train={len(train_samples)} Select={len(val_samples)} | Epochs={args.num_epochs} | eval_steps={args.eval_steps}")
    print(f"  Output:            {save_dir}")
    print("=" * 70)

    ace = ACE(
        api_provider="openai",
        generator_model=args.gen_model,
        reflector_model=args.rc_model,
        curator_model=args.rc_model,
        max_tokens=args.max_tokens,
        initial_playbook=ASAP_EMPTY_PLAYBOOK,
        use_bulletpoint_analyzer=False,
    )
    ace.playbook = ASAP_EMPTY_PLAYBOOK
    ace.best_playbook = ASAP_EMPTY_PLAYBOOK
    rc_max = min(max(int(args.max_tokens), 12288), 16384)
    ace.reflector.max_tokens = rc_max
    ace.curator.max_tokens = rc_max
    _patch_reflector_feedback(ace, processor)

    config: Dict[str, Any] = {
        "num_epochs": args.num_epochs,
        "max_num_rounds": args.max_num_rounds,
        "curator_frequency": args.curator_freq,
        "eval_steps": args.eval_steps,
        "save_steps": args.save_steps,
        "playbook_token_budget": args.playbook_token_budget,
        "task_name": args.task_name,
        "json_mode": False,
        "no_ground_truth": True,
        "save_dir": str(save_dir),
        "test_workers": args.test_workers,
    }

    results = ace.run(
        mode="offline",
        train_samples=train_samples,
        val_samples=val_samples,
        test_samples=None,
        data_processor=processor,
        config=config,
    )

    def _playbook_has_bullets(text: str) -> bool:
        return bool(re.search(r"\[\w+-\d+", text or ""))

    best_pb = ""
    best_ckpt_score = float("-inf")
    for ck in val_checkpoints:
        if _playbook_has_bullets(ck.get("playbook", "")) and float(ck.get("select_score", -1e9)) > best_ckpt_score:
            best_ckpt_score = float(ck["select_score"])
            best_pb = str(ck["playbook"])

    if not best_pb:
        best_pb = ace.best_playbook or ""
    if not _playbook_has_bullets(best_pb):
        fallback = ace.playbook or ""
        best_pb = fallback if _playbook_has_bullets(fallback) else ASAP_EMPTY_PLAYBOOK

    best_pb_path = save_dir / "best_playbook.txt"
    best_pb_path.write_text(best_pb, encoding="utf-8")
    stable_pb_path = stable_dir / "best_playbook.txt"
    stable_pb_path.write_text(best_pb, encoding="utf-8")

    best_prompt_path = materialize_ace_prompt(seed_prompt_path, best_pb, save_dir / "best_prompt.json")
    stable_prompt_path = materialize_ace_prompt(seed_prompt_path, best_pb, stable_dir / "best_prompt.json")

    curve_path = save_dir / "eval_curve.json"
    curve_path.write_text(json.dumps(processor.val_eval_history, indent=2) + "\n", encoding="utf-8")

    summary = {
        "gen_model": args.gen_model,
        "rc_model": args.rc_model,
        "rc_reasoning": args.rc_reasoning,
        "feedback_mode": args.feedback_mode,
        "seed_prompt": str(seed_prompt_path),
        "best_playbook_path": str(best_pb_path),
        "stable_playbook_path": str(stable_pb_path),
        "best_prompt_path": best_prompt_path,
        "stable_prompt_path": stable_prompt_path,
        "eval_curve_path": str(curve_path),
        "best_select_score": best_ckpt_score if best_ckpt_score > float("-inf") else None,
        "num_val_checkpoints": len(val_checkpoints),
        "calls_jsonl": calls_jsonl,
        "token_totals": token_totals,
        "results_keys": list(results.keys()) if isinstance(results, dict) else str(type(results)),
        "timestamp": datetime.now().isoformat(),
    }
    (save_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(f"\nSaved best playbook -> {best_pb_path}")
    print(f"Saved best prompt   -> {best_prompt_path}")


if __name__ == "__main__":
    main()
