"""Standalone local vLLM OpenAI-compatible client for ASAP APO study.

Aligned with Events/inference/providers.py:
  - normalize_reasoning_effort_for_model (high -> medium for Qwen3.8/3.5)
  - Verbatim <think> / reasoning_content capture & reasoning_tokens accounting
  - Dynamic max_tokens shrink on vLLM HTTP 400 context-overflow errors
  - Retry with exponential backoff
"""

from __future__ import annotations

import logging
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class LLMCallError(RuntimeError):
    pass


def normalize_reasoning_effort_for_model(model_name: str, reasoning_effort: Optional[str]) -> str:
    effort = str(reasoning_effort or "").strip()
    if not effort:
        return ""
    low_name = str(model_name or "").lower()
    if effort == "high" and ("qwen3.8" in low_name or "qwen3_5" in low_name or "qwen3.5" in low_name):
        return "medium"
    return effort


def extract_reasoning_and_content(message: Any, usage: Any, raw_content: Optional[str]) -> Tuple[str, int, str]:
    """Extract verbatim reasoning_text, reasoning_tokens, and clean response content."""
    content = str(raw_content or "")
    reasoning = getattr(message, "reasoning_content", None)
    if not reasoning:
        extra = getattr(message, "model_extra", None) or {}
        if isinstance(extra, dict):
            reasoning = extra.get("reasoning_content") or extra.get("reasoning")

    details = getattr(usage, "completion_tokens_details", None) if usage else None
    api_r_toks = getattr(details, "reasoning_tokens", None) if details is not None else None
    if api_r_toks is None and isinstance(details, dict):
        api_r_toks = details.get("reasoning_tokens")

    if not reasoning and "</think>" in content:
        parts = content.split("</think>", 1)
        reasoning = parts[0]
        content = parts[1].strip() if len(parts) > 1 else ""

    reasoning_str = str(reasoning or "")
    if reasoning_str:
        r_tokens = int(api_r_toks) if api_r_toks else len(reasoning_str.split())
    elif api_r_toks:
        r_tokens = int(api_r_toks)
    else:
        r_tokens = 0
    return reasoning_str, r_tokens, content.strip()


def generate_vllm(
    model_name: str,
    prompt: str,
    system_prompt: str = "",
    *,
    port: int = 8000,
    host: Optional[str] = None,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    think_budget: int = 0,
    reasoning_effort: Optional[str] = None,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
    seed: Optional[int] = None,
    max_retries: int = 3,
    base_delay: float = 2.0,
    max_delay: float = 30.0,
    timeout: float = 3600.0,
) -> Tuple[str, float, Dict[str, Any]]:
    """Call local vLLM OpenAI-compatible server with retry + dynamic max_tokens shrink."""
    from openai import OpenAI

    resolved_host = host or os.environ.get("VLLM_HOST", "localhost")
    client = OpenAI(base_url=f"http://{resolved_host}:{port}/v1", api_key="dummy", timeout=timeout)

    messages: List[Dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    req_max_tokens = int(max_tokens)
    ctx_shrinks = 0
    last_exc: Optional[Exception] = None
    attempt = 0

    while attempt <= max_retries + ctx_shrinks:
        try:
            t0 = time.perf_counter()
            params: Dict[str, Any] = {
                "model": model_name,
                "messages": messages,
                "max_tokens": req_max_tokens,
                "temperature": float(temperature),
            }
            if top_p is not None:
                params["top_p"] = float(top_p)
            if top_k is not None:
                params.setdefault("extra_body", {})["top_k"] = int(top_k)
            if seed is not None:
                params["seed"] = int(seed)

            eff_reasoning = ""
            if think_budget > 0 or reasoning_effort:
                if "glm" not in model_name.lower() and "thinking" not in model_name.lower():
                    params.setdefault("extra_body", {})["chat_template_kwargs"] = {
                        "enable_thinking": True,
                    }
                eff_reasoning = normalize_reasoning_effort_for_model(model_name, reasoning_effort)
                if eff_reasoning == "xhigh":
                    pass
                elif eff_reasoning:
                    params["reasoning_effort"] = eff_reasoning
                if params["temperature"] == 0.0:
                    params["temperature"] = 0.6

            resp = client.chat.completions.create(**params)
            elapsed = time.perf_counter() - t0
            if not resp or not resp.choices:
                raise LLMCallError("Empty choices returned by vLLM")

            choice = resp.choices[0]
            message = choice.message
            usage = resp.usage
            reasoning_text, reasoning_tokens, content = extract_reasoning_and_content(
                message, usage, getattr(message, "content", None)
            )
            if not content and not reasoning_text:
                raise LLMCallError("Empty response from vLLM")

            token_info: Dict[str, Any] = {
                "input_tokens": int(usage.prompt_tokens) if usage else 0,
                "output_tokens": int(usage.completion_tokens) if usage else 0,
                "reasoning_tokens": reasoning_tokens,
                "reasoning_text": reasoning_text,
                "reasoning_effort": str(reasoning_effort or ""),
                "effective_reasoning_effort": eff_reasoning,
                "finish_reason": getattr(choice, "finish_reason", None),
                "req_max_tokens": req_max_tokens,
            }
            return content, elapsed, token_info

        except Exception as exc:
            last_exc = exc
            err_str = str(exc)
            m_ctx = re.search(r"maximum context length is (\d+) tokens", err_str)
            m_inp = re.search(
                r"(?:(\d+) in the messages|has (\d+) input tokens|contains at least (\d+) input tokens)",
                err_str,
            )
            if m_ctx and m_inp and ctx_shrinks < 6 and req_max_tokens > 512:
                ctx_limit = int(m_ctx.group(1))
                inp_tokens = int(next(g for g in m_inp.groups() if g is not None))
                step_target = max(512, req_max_tokens // 2) if req_max_tokens > 1024 else req_max_tokens - 512
                shrunk = max(512, min(step_target, ctx_limit - inp_tokens - 256))
                if shrunk < req_max_tokens:
                    logger.warning(
                        "Shrinking max_tokens %d -> %d (ctx_limit=%d, input_tokens=%d)",
                        req_max_tokens,
                        shrunk,
                        ctx_limit,
                        inp_tokens,
                    )
                    req_max_tokens = shrunk
                    ctx_shrinks += 1
                    attempt += 1
                    continue

            if attempt >= max_retries + ctx_shrinks:
                break
            delay = min(base_delay * (2 ** attempt), max_delay)
            logger.warning("vLLM error, retrying in %.1fs (%d/%d): %s", delay, attempt + 1, max_retries + ctx_shrinks, exc)
            time.sleep(delay)
            attempt += 1

    raise LLMCallError(f"vLLM call failed after retries: {last_exc}") from last_exc
