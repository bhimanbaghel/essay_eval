"""Prompt serialization & sanitization for ASAP GEPA (optimizes 'system' only; locks userTemplate)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

COMPONENT_SYSTEM = "system"

_FORBIDDEN_SYSTEM_PLACEHOLDERS = (
    "{essay}",
    "{essay_prompt}",
    "{tier_assets}",
    "{r_min}",
    "{r_max}",
    "{essay_set}",
    "{genre}",
)


def load_seed_prompt_cfg(prompt_path: str | Path) -> Dict[str, Any]:
    with open(prompt_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_seed_candidate(prompt_path: str | Path) -> Dict[str, str]:
    cfg = load_seed_prompt_cfg(prompt_path)
    return {COMPONENT_SYSTEM: "\n".join(cfg.get("system", []))}


def sanitize_system_with_diagnostics(
    candidate: Dict[str, str],
    seed_candidate: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    raw_sys = str(candidate.get(COMPONENT_SYSTEM, "") or "")
    cleaned = raw_sys
    stripped_placeholders = []
    for ph in _FORBIDDEN_SYSTEM_PLACEHOLDERS:
        if ph in cleaned:
            stripped_placeholders.append(ph)
            cleaned = "\n".join(ln for ln in cleaned.splitlines() if ph not in ln)
            cleaned = cleaned.replace(ph, "")
    cleaned = cleaned.strip()

    restored_seed = False
    if len(cleaned) < 40 and seed_candidate:
        logger.warning("GEPA system candidate too short (%d chars); restoring seed system", len(cleaned))
        cleaned = str(seed_candidate.get(COMPONENT_SYSTEM, "") or "").strip()
        restored_seed = True

    diag = {
        "stripped_placeholders": stripped_placeholders,
        "restored_seed": restored_seed,
        "system_chars": len(cleaned),
    }
    return {COMPONENT_SYSTEM: cleaned}, diag


def sanitize_candidate(
    candidate: Dict[str, str],
    seed_candidate: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    out, _ = sanitize_system_with_diagnostics(candidate, seed_candidate=seed_candidate)
    return out


def candidate_to_prompt_cfg(
    candidate: Dict[str, str],
    seed_cfg: Dict[str, Any],
    *,
    version_suffix: str = "gepa",
) -> Dict[str, Any]:
    clean = sanitize_candidate(candidate, seed_candidate={COMPONENT_SYSTEM: "\n".join(seed_cfg.get("system", []))})
    base_ver = str(seed_cfg.get("version") or "asap_L0_naive")
    version = base_ver if version_suffix in base_ver else f"{base_ver}_{version_suffix}"
    return {
        "version": version,
        "system": clean[COMPONENT_SYSTEM].split("\n"),
        # Locked userTemplate from seed prompt
        "userTemplate": list(seed_cfg.get("userTemplate", [])),
    }


def save_prompt_cfg(
    candidate: Dict[str, str],
    seed_cfg: Dict[str, Any],
    out_path: str | Path,
    *,
    meta: Optional[Dict[str, Any]] = None,
    version_suffix: str = "gepa",
) -> str:
    cfg = candidate_to_prompt_cfg(candidate, seed_cfg, version_suffix=version_suffix)
    if meta:
        cfg["_gepa_meta"] = meta
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return str(out)
