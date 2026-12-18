"""ASAP DataProcessor for ACE offline playbook training and select-set validation."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from typing import Any, Dict, List, Optional, Tuple

from apo_asap.constants import DATA_DIR, FEEDBACK_MODES
from apo_asap.feedback import format_asap_feedback
from apo_asap.prompt_assets import format_asap_messages
from apo_asap.scorer import evaluate_predictions, score_prediction

logger = logging.getLogger(__name__)


class AsapDataProcessor:
    """Bridges ASAP JSONL rows to GEAR ace-framework without leaking gold labels."""

    def __init__(
        self,
        *,
        seed_cfg: Dict[str, Any],
        feedback_mode: str = "verdicts_directional",
        calib_path: str = "",
        task_name: str = "asap_ace",
    ) -> None:
        if feedback_mode not in FEEDBACK_MODES:
            raise ValueError(f"Unsupported feedback_mode={feedback_mode!r}; expected one of {FEEDBACK_MODES}")
        self.seed_cfg = seed_cfg
        self.feedback_mode = feedback_mode
        self.calib_path = calib_path or str(DATA_DIR / "split4_calibration.json")
        self.task_name = task_name

        self._lock = threading.Lock()
        self._items_by_id: Dict[int, Dict[str, Any]] = {}
        self._score_cache: Dict[str, Tuple[bool, Dict[str, Any], str]] = {}
        self.last_scored: Optional[Dict[str, Any]] = None
        self.last_env_feedback: str = ""
        self.eval_history: List[Dict[str, Any]] = []
        self.val_eval_history: List[Dict[str, Any]] = []

    def process_task_data(self, raw_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        samples: List[Dict[str, Any]] = []
        for item in raw_data:
            eid = int(item["essay_id"])
            eset = int(item["essay_set"])
            y_true = int(item["score"])
            self._items_by_id[eid] = item
            sys_prompt, user_prompt = format_asap_messages(self.seed_cfg, item)
            target_payload = json.dumps(
                {"essay_id": eid, "essay_set": eset, "score": y_true},
                sort_keys=True,
            )
            samples.append(
                {
                    "context": sys_prompt,
                    "question": user_prompt,
                    "target": target_payload,
                    "others": {
                        "essay_id": eid,
                        "essay_set": eset,
                        "score": y_true,
                        "genre": item.get("genre", ""),
                    },
                }
            )
        return samples

    @staticmethod
    def parse_target(ground_truth: str) -> Tuple[Optional[int], int, int]:
        obj = json.loads(ground_truth)
        return (
            int(obj["essay_id"]) if obj.get("essay_id") is not None else None,
            int(obj["essay_set"]),
            int(obj["score"]),
        )

    @staticmethod
    def _cache_key(predicted: str, ground_truth: str) -> str:
        h = hashlib.sha1((predicted or "").encode("utf-8", errors="ignore")).hexdigest()
        return f"{ground_truth}::{h}"

    def score_one(self, predicted: str, ground_truth: str) -> Tuple[bool, Dict[str, Any], str]:
        ck = self._cache_key(predicted, ground_truth)
        with self._lock:
            if ck in self._score_cache:
                return self._score_cache[ck]

        essay_id, essay_set, y_true = self.parse_target(ground_truth)
        item = self._items_by_id.get(essay_id) if essay_id is not None else None
        scored = score_prediction(predicted, y_true, essay_set)
        if essay_id is not None:
            scored["essay_id"] = essay_id
        fb = format_asap_feedback(
            scored,
            essay_item=item,
            feedback_mode=self.feedback_mode,
            calib_path=self.calib_path,
        )
        passed = bool(scored["within_band_pass"])
        with self._lock:
            self._score_cache[ck] = (passed, scored, fb)
        return passed, scored, fb

    def answer_is_correct(self, predicted: str, ground_truth: str) -> bool:
        passed, scored, fb = self.score_one(predicted, ground_truth)
        with self._lock:
            self.last_scored = scored
            self.last_env_feedback = fb
        return passed

    def evaluate_detailed(self, predictions: List[str], ground_truths: List[str]) -> Dict[str, Any]:
        if not predictions:
            return {
                "n": 0,
                "select_score": 0.0,
                "macro_set_qwk": 0.0,
                "mean_soft_qwk": 0.0,
                "within_band_pass_rate": 0.0,
                "valid_json_rate": 0.0,
                "invalid_json_rate": 1.0,
            }
        records: List[Dict[str, Any]] = []
        for pred, gt in zip(predictions, ground_truths):
            _, scored, _ = self.score_one(pred, gt)
            records.append(scored)
        return evaluate_predictions(records)

    def evaluate_accuracy(self, predictions: List[str], ground_truths: List[str]) -> float:
        """Return select_score = 0.5 * macro_set_qwk + 0.5 * mean_soft_qwk."""
        summary = self.evaluate_detailed(predictions, ground_truths)
        if summary["n"] == 0:
            return 0.0
        with self._lock:
            self.eval_history.append(summary)
        logger.info(
            "ACE evaluate_accuracy (n=%d): select_score=%.4f | macro_qwk=%.4f | soft_qwk=%.4f | wbp=%.1f%% | invalid=%.1f%%",
            summary["n"],
            summary["select_score"],
            summary["macro_set_qwk"],
            summary["mean_soft_qwk"],
            100.0 * summary["within_band_pass_rate"],
            100.0 * summary["invalid_json_rate"],
        )
        return float(summary["select_score"])
