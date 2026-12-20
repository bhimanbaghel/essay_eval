#!/usr/bin/env python3
"""D16 Mechanism Audit for ASAP APO:
  1. GEPA prompt edit-type classifier (seed_paraphrase via TF-IDF cosine >= 0.45,
     length_bias_rule, rubric_restatement, schema_constraint)
  2. ACE playbook word-bloat & bullet-category tracker
  3. Verbatim <think> reasoning trace auditor (truncation, backtracking,
     reasoning_tokens, non-empty trace rate, rejected-in-think patterns)
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

APO_ASAP_ROOT = Path(__file__).resolve().parent
ESSAY_EVAL_ROOT = APO_ASAP_ROOT.parent
if str(ESSAY_EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(ESSAY_EVAL_ROOT))


_LENGTH_ENTITY_RE = re.compile(
    r"\b(?:length|word[\s_-]*count|verbose|verbosity|filler|padding|concise|brevity|"
    r"short\s+essay|long\s+essay|over-?scor|under-?scor|@?entity|@caps|@person|"
    r"@num|anonymiz|redaction)\b",
    re.I,
)
_RUBRIC_RE = re.compile(
    r"\b(?:rubric|trait|holistic|analytic|band|anchor|tie-?breaker|text\s+evidence|"
    r"source|persuasive|narrative|conventions|organization|development|coherence|"
    r"prompt\s+demands)\b",
    re.I,
)
_SCHEMA_RE = re.compile(
    r"\b(?:json|schema|r_min|r_max|integer|valid\s+json|markdown|fences|"
    r'"reasoning"|"score")\b',
    re.I,
)
_BACKTRACK_RE = re.compile(
    r"\b(?:wait|however|actually|let\s+me\s+reconsider|on\s+second\s+thought|"
    r"correction|instead|let's\s+check\s+again|scratch\s+that|no,\s+wait)\b",
    re.I,
)
_REJECT_HINT_RE = re.compile(
    r"\b(?:do\s+not\s+add|should\s+not\s+include|avoid\s+including|reject\s+this|"
    r"must\s+not\s+emit)\b",
    re.I,
)
_PLAYBOOK_BULLET_RE = re.compile(r"^\[([a-z0-9_]+-\d+)\]\s*helpful=(\d+)\s*harmful=(\d+)\s*::\s*(.*)$")


def tfidf_cosine(text_a: str, text_b: str) -> float:
    """Compute TF-IDF unigram+bigram cosine similarity between two prompts."""
    a = (text_a or "").strip()
    b = (text_b or "").strip()
    if not a or not b:
        return 0.0
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        mat = vec.fit_transform([a, b])
        return float(cosine_similarity(mat[0:1], mat[1:2])[0, 0])
    except Exception:
        # Pure-Python fallback cosine on token frequencies
        ta = Counter(re.findall(r"[a-z0-9_]+", a.lower()))
        tb = Counter(re.findall(r"[a-z0-9_]+", b.lower()))
        dot = sum(ta[k] * tb[k] for k in ta.keys() & tb.keys())
        na = math.sqrt(sum(v * v for v in ta.values()))
        nb = math.sqrt(sum(v * v for v in tb.values()))
        return (dot / (na * nb)) if (na > 0 and nb > 0) else 0.0


def classify_text_categories(text: str) -> List[str]:
    cats: List[str] = []
    if _LENGTH_ENTITY_RE.search(text or ""):
        cats.append("length_bias_rule")
    if _RUBRIC_RE.search(text or ""):
        cats.append("rubric_restatement")
    if _SCHEMA_RE.search(text or ""):
        cats.append("schema_constraint")
    return cats


def classify_gepa_edit(seed_system: str, evolved_system: str) -> Dict[str, Any]:
    """Classify a GEPA-evolved system prompt relative to its seed system prompt."""
    cos = tfidf_cosine(seed_system, evolved_system)
    seed_lines = {ln.strip() for ln in (seed_system or "").splitlines() if ln.strip()}
    evolved_lines = [ln.strip() for ln in (evolved_system or "").splitlines() if ln.strip()]
    added_lines = [ln for ln in evolved_lines if ln not in seed_lines]
    added_blob = "\n".join(added_lines)

    edit_types: List[str] = []
    if cos >= 0.45:
        edit_types.append("seed_paraphrase")
    for cat in classify_text_categories(added_blob or evolved_system):
        if cat not in edit_types:
            edit_types.append(cat)
    if not edit_types:
        edit_types.append("novel_abstraction")

    seed_words = len((seed_system or "").split())
    evo_words = len((evolved_system or "").split())
    return {
        "tfidf_cosine_to_seed": round(cos, 4),
        "is_seed_paraphrase": cos >= 0.45,
        "edit_types": edit_types,
        "seed_words": seed_words,
        "evolved_words": evo_words,
        "word_ratio": round(evo_words / max(1, seed_words), 3),
        "added_line_count": len(added_lines),
        "added_lines_preview": added_lines[:10],
    }


def audit_playbook(playbook_text: str) -> Dict[str, Any]:
    """Parse an ACE playbook and track word bloat, helpful/harmful counts, and bullet categories."""
    bullets: List[Dict[str, Any]] = []
    cat_counts: Counter[str] = Counter()
    for ln in (playbook_text or "").splitlines():
        m = _PLAYBOOK_BULLET_RE.match(ln.strip())
        if not m:
            continue
        bid, h_pos, h_neg, content = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
        cats = classify_text_categories(content) or ["calibration_or_other"]
        for c in cats:
            cat_counts[c] += 1
        bullets.append(
            {
                "id": bid,
                "helpful": h_pos,
                "harmful": h_neg,
                "words": len(content.split()),
                "categories": cats,
                "content": content,
            }
        )

    words = len((playbook_text or "").split())
    return {
        "total_words": words,
        "total_chars": len(playbook_text or ""),
        "num_bullets": len(bullets),
        "total_helpful_tags": sum(b["helpful"] for b in bullets),
        "total_harmful_tags": sum(b["harmful"] for b in bullets),
        "category_counts": dict(cat_counts),
        "bullets": bullets,
    }


def audit_reasoning_records(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Audit <think> / reasoning_text records from GEPA or ACE call logs."""
    n = len(records)
    if n == 0:
        return {
            "num_calls": 0,
            "non_empty_reasoning_count": 0,
            "non_empty_reasoning_rate": 0.0,
            "truncated_count": 0,
            "truncation_rate": 0.0,
            "backtrack_count": 0,
            "backtrack_rate": 0.0,
            "rejected_in_think_but_emitted_count": 0,
            "total_reasoning_tokens": 0,
            "mean_reasoning_tokens": 0.0,
            "median_reasoning_tokens": 0.0,
            "max_reasoning_tokens": 0,
        }

    non_empty = 0
    truncated = 0
    backtracks = 0
    rejected_emitted = 0
    r_tokens: List[int] = []

    for rec in records:
        rtxt = str(rec.get("reasoning_text") or "")
        resp = str(rec.get("response") or rec.get("response_preview") or "")
        rtok = int(rec.get("reasoning_tokens", 0) or 0)
        r_tokens.append(rtok)
        if rtxt.strip():
            non_empty += 1
        if rec.get("truncated") or rec.get("finish_reason") == "length":
            truncated += 1
        if rtxt and _BACKTRACK_RE.search(rtxt):
            backtracks += 1
        if rtxt and resp and _REJECT_HINT_RE.search(rtxt):
            # Flag if a quoted phrase inside reasoning warning appears in emitted response
            quoted = re.findall(r'"([^"]{6,40})"', rtxt)
            if any(q.lower() in resp.lower() for q in quoted):
                rejected_emitted += 1

    return {
        "num_calls": n,
        "non_empty_reasoning_count": non_empty,
        "non_empty_reasoning_rate": round(non_empty / n, 4),
        "truncated_count": truncated,
        "truncation_rate": round(truncated / n, 4),
        "backtrack_count": backtracks,
        "backtrack_rate": round(backtracks / n, 4),
        "rejected_in_think_but_emitted_count": rejected_emitted,
        "total_reasoning_tokens": sum(r_tokens),
        "mean_reasoning_tokens": round(sum(r_tokens) / n, 2),
        "median_reasoning_tokens": round(float(statistics.median(r_tokens)), 2),
        "max_reasoning_tokens": max(r_tokens),
    }


def _load_records_from_run_dir(run_dir: Path) -> List[Dict[str, Any]]:
    gepa_jsonl = run_dir / "reflection_calls.jsonl"
    if gepa_jsonl.is_file():
        return [json.loads(ln) for ln in gepa_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]

    ace_jsonl = run_dir / "ace_llm_calls.jsonl"
    if ace_jsonl.is_file():
        rows = [json.loads(ln) for ln in ace_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rc_rows = [r for r in rows if r.get("role") in ("reflector", "curator")]
        return rc_rows or rows

    detailed = sorted((run_dir / "detailed_llm_logs").glob("*.json"))
    if detailed:
        out = []
        for p in detailed:
            obj = json.loads(p.read_text(encoding="utf-8"))
            if obj.get("role") in ("reflector", "curator"):
                out.append(obj)
        return out

    refl_dir = sorted((run_dir / "reflection_llm_logs").glob("call_*.json"))
    if refl_dir:
        return [json.loads(p.read_text(encoding="utf-8")) for p in refl_dir]
    return []


def count_curator_failures(run_dir: Path) -> Dict[str, Any]:
    """Count skipped ACE curator updates in the latest ACE run under a fold directory.

    Earlier attempts left by restarts or preemption stay in older ace_run_* directories,
    so only the newest one is counted.
    """
    runs = sorted(p for p in run_dir.glob("ace_run_*") if p.is_dir())
    counts = {"empty_response": 0, "json_parse_error": 0, "other": 0, "total": 0}
    if not runs:
        return counts
    latest = runs[-1]
    failure_file = latest / "detailed_llm_logs" / "curator_failures.txt"
    counts["ace_run"] = latest.name
    if not failure_file.is_file():
        return counts
    for line in failure_file.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("Failure Type:"):
            continue
        kind = line.split(":", 1)[1].strip()
        if kind not in ("empty_response", "json_parse_error"):
            kind = "other"
        counts[kind] += 1
        counts["total"] += 1
    return counts


def audit_run_dir(run_dir: Path, *, seed_prompt_path: Optional[Path] = None) -> Dict[str, Any]:
    """Audit a GEPA or ACE training run directory."""
    result: Dict[str, Any] = {"run_dir": str(run_dir)}
    summary_p = run_dir / "train_summary.json"
    summary = json.loads(summary_p.read_text(encoding="utf-8")) if summary_p.is_file() else {}
    if seed_prompt_path is None and summary.get("seed_prompt"):
        seed_prompt_path = Path(summary["seed_prompt"])

    best_prompt_p = run_dir / "best_prompt.json"
    best_pb_p = run_dir / "best_playbook.txt"

    if best_prompt_p.is_file() and seed_prompt_path and seed_prompt_path.is_file() and not best_pb_p.is_file():
        seed_cfg = json.loads(seed_prompt_path.read_text(encoding="utf-8"))
        best_cfg = json.loads(best_prompt_p.read_text(encoding="utf-8"))
        seed_sys = "\n".join(seed_cfg.get("system", []))
        best_sys = "\n".join(best_cfg.get("system", []))
        result["kind"] = "GEPA"
        result["gepa_edit_audit"] = classify_gepa_edit(seed_sys, best_sys)
    elif best_pb_p.is_file():
        result["kind"] = "ACE"
        result["ace_playbook_audit"] = audit_playbook(best_pb_p.read_text(encoding="utf-8"))
        # Optional word-bloat trajectory across intermediate checkpoints
        inter = sorted((run_dir / "intermediate_playbooks").glob("*.txt"))
        if inter:
            result["playbook_growth_curve"] = [
                {"file": p.name, "words": len(p.read_text(encoding="utf-8").split())}
                for p in inter
            ]
        result["ace_curator_failures"] = count_curator_failures(run_dir)
    else:
        result["kind"] = "UNKNOWN"

    recs = _load_records_from_run_dir(run_dir)
    result["reasoning_audit"] = audit_reasoning_records(recs)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="D16 reasoning & prompt/playbook edit audit for ASAP APO")
    p.add_argument("--run-dirs", nargs="+", required=True)
    p.add_argument("--seed-prompt", default=None)
    p.add_argument("--out-json", required=True)
    args = p.parse_args()

    seed_p = Path(args.seed_prompt) if args.seed_prompt else None
    audits = [audit_run_dir(Path(d), seed_prompt_path=seed_p) for d in args.run_dirs]
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"audits": audits}, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote reasoning audit ({len(audits)} runs) -> {out_p}")


if __name__ == "__main__":
    main()
