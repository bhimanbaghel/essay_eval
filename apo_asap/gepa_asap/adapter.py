"""GEPA Adapter for ASAP Automated Essay Scoring (system-only evolution, zero judge circularity)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from gepa.core.adapter import EvaluationBatch, GEPAAdapter

from apo_asap.constants import SET_METADATA
from apo_asap.feedback import format_asap_feedback
from apo_asap.gepa_asap.prompt_io import (
    COMPONENT_SYSTEM,
    candidate_to_prompt_cfg,
    sanitize_system_with_diagnostics,
)
from apo_asap.llm_client import generate_vllm
from apo_asap.prompt_assets import format_asap_messages
from apo_asap.scorer import score_prediction

logger = logging.getLogger(__name__)


@dataclass
class AsapTrace:
    essay_id: int
    essay_set: int
    genre: str
    r_min: int
    r_max: int
    essay_excerpt: str
    raw_response: str
    scored: Dict[str, Any]
    feedback: str
    soft_qwk: float
    within_band_pass: bool


@dataclass
class AsapOutput:
    essay_id: int
    essay_set: int
    score_pred: Optional[int]
    score_true: int
    valid_json: bool
    soft_qwk: float
    within_band_pass: bool


class AsapGEPAAdapter(GEPAAdapter[dict, AsapTrace, AsapOutput]):
    """Evaluate a GEPA 'system' candidate on ASAP essays using programmatic QWK scoring."""

    def __init__(
        self,
        *,
        seed_cfg: Dict[str, Any],
        gen_model: str,
        gen_port: int = 8000,
        gen_host: str = "localhost",
        gen_temperature: float = 0.0,
        gen_max_tokens: int = 2048,
        feedback_mode: str = "verdicts_directional",
        calib_path: str = "",
        work_dir: Optional[str] = None,
        sanitization_log_path: Optional[str] = None,
        eval_workers: int = 4,
    ):
        self.seed_cfg = seed_cfg
        self.seed_candidate = {COMPONENT_SYSTEM: "\n".join(seed_cfg.get("system", []))}
        self.gen_model = gen_model
        self.gen_port = gen_port
        self.gen_host = gen_host
        self.gen_temperature = gen_temperature
        self.gen_max_tokens = gen_max_tokens
        self.feedback_mode = feedback_mode
        self.calib_path = calib_path

        self.work_dir = work_dir or os.path.join(tempfile.gettempdir(), "gepa_asap_work")
        os.makedirs(self.work_dir, exist_ok=True)
        self.sanitization_log_path = sanitization_log_path or os.path.join(
            self.work_dir, "sanitization_events.jsonl"
        )
        self.eval_workers = max(1, int(eval_workers or 1))
        self._lock = threading.Lock()
        self._logged_sanitizations: set[str] = set()
        self._cache: Dict[str, Dict[str, Any]] = {}
        self.total_gen_input_tokens = 0
        self.total_gen_output_tokens = 0
        self.total_gen_calls = 0

    @staticmethod
    def candidate_hash(candidate: Dict[str, str]) -> str:
        blob = json.dumps(candidate, sort_keys=True, ensure_ascii=False)
        return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]

    def _sanitize(self, candidate: Dict[str, str]) -> Dict[str, str]:
        raw_hash = self.candidate_hash(candidate)
        cleaned, diag = sanitize_system_with_diagnostics(candidate, seed_candidate=self.seed_candidate)
        with self._lock:
            if (diag["stripped_placeholders"] or diag["restored_seed"]) and raw_hash not in self._logged_sanitizations:
                self._logged_sanitizations.add(raw_hash)
                with open(self.sanitization_log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"raw_candidate_hash": raw_hash, **diag}) + "\n")
        return cleaned

    def _run_one(
        self,
        item: Dict[str, Any],
        candidate: Dict[str, str],
        *,
        capture_traces: bool,
    ) -> tuple[AsapOutput, Optional[AsapTrace]]:
        essay_id = int(item["essay_id"])
        essay_set = int(item["essay_set"])
        y_true = int(item["score"])
        meta = SET_METADATA[essay_set]

        clean_cand = self._sanitize(candidate)
        ch = self.candidate_hash(clean_cand)
        cache_key = f"{ch}::{essay_id}"

        with self._lock:
            cached = self._cache.get(cache_key)

        if cached is not None:
            scored = cached["scored"]
            raw = cached["raw_response"]
            fb = cached["feedback"]
        else:
            prompt_cfg = candidate_to_prompt_cfg(clean_cand, self.seed_cfg)
            sys_p, usr_p = format_asap_messages(prompt_cfg, item)
            try:
                raw, _elapsed, tok_info = generate_vllm(
                    model_name=self.gen_model,
                    prompt=usr_p,
                    system_prompt=sys_p,
                    port=self.gen_port,
                    host=self.gen_host,
                    max_tokens=self.gen_max_tokens,
                    temperature=self.gen_temperature,
                    think_budget=0,
                )
                with self._lock:
                    self.total_gen_calls += 1
                    self.total_gen_input_tokens += int(tok_info.get("input_tokens") or 0)
                    self.total_gen_output_tokens += int(tok_info.get("output_tokens") or 0)
            except Exception as exc:
                logger.exception("Generation failed for essay_id=%d: %s", essay_id, exc)
                raw = f"GENERATION_ERROR: {exc}"

            scored = score_prediction(raw, y_true, essay_set)
            fb = format_asap_feedback(
                scored,
                essay_item=item,
                feedback_mode=self.feedback_mode,
                calib_path=self.calib_path,
            )
            with self._lock:
                self._cache[cache_key] = {
                    "scored": scored,
                    "raw_response": raw,
                    "feedback": fb,
                }

        out = AsapOutput(
            essay_id=essay_id,
            essay_set=essay_set,
            score_pred=scored["score_pred"],
            score_true=y_true,
            valid_json=bool(scored["valid_json"]),
            soft_qwk=float(scored["soft_qwk"]),
            within_band_pass=bool(scored["within_band_pass"]),
        )
        trace = None
        if capture_traces:
            excerpt = " ".join(str(item.get("essay") or "").split())[:500]
            trace = AsapTrace(
                essay_id=essay_id,
                essay_set=essay_set,
                genre=meta["genre"],
                r_min=meta["r_min"],
                r_max=meta["r_max"],
                essay_excerpt=excerpt,
                raw_response=raw,
                scored=scored,
                feedback=fb,
                soft_qwk=out.soft_qwk,
                within_band_pass=out.within_band_pass,
            )
        return out, trace

    def evaluate(
        self,
        batch: List[dict],
        candidate: Dict[str, str],
        capture_traces: bool = False,
    ) -> EvaluationBatch[AsapTrace, AsapOutput]:
        clean_cand = self._sanitize(candidate)

        def _eval_item(item: dict) -> tuple[AsapOutput, Optional[AsapTrace]]:
            return self._run_one(item, clean_cand, capture_traces=capture_traces)

        if self.eval_workers > 1 and len(batch) > 1:
            n_workers = min(self.eval_workers, len(batch))
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                results = list(pool.map(_eval_item, batch))
        else:
            results = [_eval_item(item) for item in batch]

        outputs = [out for out, _ in results]
        scores = [out.soft_qwk for out in outputs]
        trajectories = [tr for _, tr in results if tr is not None] if capture_traces else None

        return EvaluationBatch(
            outputs=outputs,
            scores=scores,
            trajectories=trajectories,
            num_metric_calls=len(batch),
        )

    def make_reflective_dataset(
        self,
        candidate: Dict[str, str],
        eval_batch: EvaluationBatch[AsapTrace, AsapOutput],
        components_to_update: List[str],
    ) -> Dict[str, List[dict]]:
        dataset: Dict[str, List[dict]] = {c: [] for c in components_to_update}
        traces = eval_batch.trajectories or []

        for tr in traces:
            if tr.scored["valid_json"]:
                generated = json.dumps(
                    {"reasoning": tr.scored["reasoning"], "score": tr.scored["score_pred"]},
                    ensure_ascii=False,
                    indent=2,
                )
            else:
                generated = (tr.raw_response or "")[:2000]

            fb = (
                f"Set {tr.essay_set} ({tr.genre}, range=[{tr.r_min}, {tr.r_max}])\n"
                f"{tr.feedback}\n"
                "CONSTRAINT: Keep the SYSTEM instruction general across all 8 ASAP essay sets (Sets 1-8). "
                "Do NOT hardcode prompt-specific facts or template placeholders like {essay}. "
                'Preserve strict JSON output: {"reasoning": "<concise justification>", "score": <int in [R_min, R_max]>}.'
            )

            for comp in components_to_update:
                dataset.setdefault(comp, []).append(
                    {
                        "Inputs": {
                            "essay_id": tr.essay_id,
                            "essay_set": tr.essay_set,
                            "genre": tr.genre,
                            "target_range": f"[{tr.r_min}, {tr.r_max}]",
                            "essay_excerpt": tr.essay_excerpt,
                        },
                        "Generated Outputs": generated,
                        "Feedback": fb,
                    }
                )
        return dataset
