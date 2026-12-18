"""Materialize ASAP ladder prompt JSONs with a frozen ACE playbook."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional


def load_playbook(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8").strip()


def materialize_ace_prompt(
    base_prompt_path: str | Path,
    playbook: str,
    out_path: str | Path,
) -> str:
    """Inject a frozen ACE playbook into an ASAP prompt JSON cleanly.

    Preserves system instructions, {tier_assets}, {essay}, and OUTPUT FORMAT (STRICT).
    """
    cfg = json.loads(Path(base_prompt_path).read_text(encoding="utf-8"))
    pb = playbook.strip() if playbook and playbook.strip() else "(empty playbook)"
    lines = list(cfg.get("userTemplate", []))
    sys_lines = list(cfg.get("system", []))

    has_placeholder = any("{playbook}" in ln for ln in lines) or any(
        "{playbook}" in ln for ln in sys_lines
    )
    if has_placeholder:
        cfg["userTemplate"] = [ln.replace("{playbook}", pb) for ln in lines]
        cfg["system"] = [ln.replace("{playbook}", pb) for ln in sys_lines]
    else:
        pb_block = [
            "---",
            "LEARNED PLAYBOOK (apply relevant cross-set strategies; cite bullet IDs like [str-00001] in reasoning when used)",
            "---",
            pb,
            "",
        ]
        anchor_idx = next(
            (i for i, ln in enumerate(lines) if "STUDENT ESSAY" in ln),
            None,
        )
        if anchor_idx is not None:
            insert_idx = anchor_idx
            if insert_idx > 0 and lines[insert_idx - 1].strip() == "---":
                insert_idx -= 1
        else:
            insert_idx = next(
                (i for i, ln in enumerate(lines) if "{essay}" in ln),
                len(lines),
            )
        cfg["userTemplate"] = lines[:insert_idx] + pb_block + lines[insert_idx:]

    ver = str(cfg.get("version") or "asap_L0_naive")
    if "ace" not in ver.lower():
        cfg["version"] = f"{ver}_ace"

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return str(out)


def materialize_from_files(
    base_prompt_path: str | Path,
    playbook_path: str | Path,
    out_path: str | Path,
) -> str:
    return materialize_ace_prompt(base_prompt_path, load_playbook(playbook_path), out_path)
