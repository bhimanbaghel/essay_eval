"""LoggingReflectionLM for ASAP GEPA capturing verbatim <think> traces."""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from apo_asap.llm_client import generate_vllm

logger = logging.getLogger(__name__)


def _normalize_prompt(prompt: Union[str, List[Dict[str, Any]]]) -> Tuple[str, str, str]:
    if isinstance(prompt, str):
        return "", prompt, prompt

    system_parts: List[str] = []
    user_parts: List[str] = []
    full_parts: List[str] = []
    for msg in prompt:
        role = str(msg.get("role") or "user")
        content = str(msg.get("content") or "")
        full_parts.append(f"[{role}]\n{content}")
        if role == "system":
            system_parts.append(content)
        else:
            user_parts.append(content)
    return "\n\n".join(system_parts), "\n\n".join(user_parts), "\n\n".join(full_parts)


class LoggingReflectionLM:
    """GEPA LanguageModel wrapping generate_vllm and persisting verbatim <think> traces."""

    def __init__(
        self,
        model_name: str,
        *,
        port: int = 8004,
        host: str = "localhost",
        max_tokens: int = 8192,
        temperature: float = 1.0,
        reasoning_effort: str = "high",
        think_budget: int = 1,
        top_p: float = 0.95,
        top_k: int = 20,
        log_dir: Optional[str] = None,
        jsonl_path: Optional[str] = None,
        generate_fn: Optional[Callable[..., Tuple[str, float, Dict[str, Any]]]] = None,
    ):
        self.model_name = model_name
        self.port = port
        self.host = host
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort
        self.think_budget = think_budget
        self.top_p = top_p
        self.top_k = top_k
        self.log_dir = log_dir
        self.jsonl_path = jsonl_path or (
            os.path.join(os.path.dirname(log_dir), "reflection_calls.jsonl") if log_dir else None
        )
        self._generate_fn = generate_fn or generate_vllm

        self._lock = threading.Lock()
        self._call_idx = 0
        self._total_cost = 0.0
        self._total_tokens_in = 0
        self._total_tokens_out = 0
        self._total_reasoning_tokens = 0
        self.history: List[Dict[str, Any]] = []

        if self.log_dir:
            os.makedirs(self.log_dir, exist_ok=True)
        if self.jsonl_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.jsonl_path)), exist_ok=True)

    @property
    def total_cost(self) -> float:
        return self._total_cost

    @property
    def total_tokens_in(self) -> int:
        return self._total_tokens_in

    @property
    def total_tokens_out(self) -> int:
        return self._total_tokens_out

    @property
    def total_reasoning_tokens(self) -> int:
        return self._total_reasoning_tokens

    def __call__(self, prompt: Union[str, List[Dict[str, Any]]]) -> str:
        system_prompt, user_prompt, full_prompt = _normalize_prompt(prompt)

        extra_kwargs: Dict[str, Any] = {
            "host": self.host,
            "top_p": self.top_p,
            "top_k": self.top_k,
        }
        if self.reasoning_effort:
            extra_kwargs["reasoning_effort"] = self.reasoning_effort

        content, elapsed, token_info = self._generate_fn(
            model_name=self.model_name,
            prompt=user_prompt,
            system_prompt=system_prompt,
            port=self.port,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            think_budget=self.think_budget if self.reasoning_effort else 0,
            **extra_kwargs,
        )

        token_info = token_info or {}
        input_tokens = int(token_info.get("input_tokens") or 0)
        output_tokens = int(token_info.get("output_tokens") or 0)
        reasoning_text = str(token_info.get("reasoning_text") or "")
        reasoning_tokens = int(token_info.get("reasoning_tokens") or 0)
        finish_reason = token_info.get("finish_reason")
        truncated = finish_reason == "length"

        if truncated:
            logger.warning(
                "GEPA reflection LM response truncated (finish_reason='length', max_tokens=%d)",
                self.max_tokens,
            )

        with self._lock:
            self._call_idx += 1
            call_idx = self._call_idx
            self._total_tokens_in += input_tokens
            self._total_tokens_out += output_tokens
            self._total_reasoning_tokens += reasoning_tokens

            record = {
                "call_idx": call_idx,
                "timestamp": datetime.now().isoformat(),
                "model": self.model_name,
                "component": "system",
                "reasoning_effort": self.reasoning_effort,
                "effective_reasoning_effort": token_info.get("effective_reasoning_effort", ""),
                "max_tokens": self.max_tokens,
                "elapsed_s": round(float(elapsed), 4),
                "prompt": full_prompt,
                "response": content,
                "reasoning_text": reasoning_text,
                "reasoning_tokens": reasoning_tokens,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "finish_reason": finish_reason,
                "truncated": truncated,
            }
            self.history.append(record)

            if self.log_dir:
                out_path = os.path.join(self.log_dir, f"call_{call_idx:04d}.json")
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(record, f, indent=2, ensure_ascii=False)
                    f.write("\n")

            if self.jsonl_path:
                with open(self.jsonl_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")

        return content
