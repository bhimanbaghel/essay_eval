#!/usr/bin/env python3
"""Choose ACE_L3_expert or GEPA_L3_expert for KSample8_BestL3.

The choice uses the mean select-set score of each optimizer's selected prompt
across folds 0-3, so the held-out test scores do not decide which prompt is sampled.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

CANDIDATES = ("ACE_L3_expert", "GEPA_L3_expert")


def mean_select_score(results_root: Path, cell: str, folds: list[int]) -> float:
    scores = []
    for fold in folds:
        train_dir = results_root / "train" / cell / f"fold{fold}"
        summary_path = train_dir / "train_summary.json"
        prompt_path = train_dir / "best_prompt.json"
        eval_path = results_root / cell / f"fold{fold}" / "_summary.json"
        for required in (summary_path, prompt_path, eval_path):
            if not required.is_file():
                raise FileNotFoundError(f"Incomplete {cell} fold{fold}: missing {required}")
        score = json.loads(summary_path.read_text(encoding="utf-8")).get("best_select_score")
        if score is None:
            raise ValueError(f"Missing best_select_score in {summary_path}")
        scores.append(float(score))
    return sum(scores) / len(scores)


def choose_best_l3(results_root: Path, folds: list[int]) -> dict:
    means = {cell: mean_select_score(results_root, cell, folds) for cell in CANDIDATES}
    # A tie keeps GEPA_L3_expert.
    best = "ACE_L3_expert" if means["ACE_L3_expert"] > means["GEPA_L3_expert"] else "GEPA_L3_expert"
    return {
        "best_cell": best,
        "criterion": "mean best_select_score on the select split across folds",
        "folds": folds,
        "mean_select_scores": means,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root",
        default=str(Path(__file__).resolve().parent / "results"),
    )
    parser.add_argument(
        "--out-json",
        default=None,
        help="Defaults to <results-root>/KSample8_BestL3/selection.json",
    )
    args = parser.parse_args()
    results_root = Path(args.results_root)
    selection = choose_best_l3(results_root, [0, 1, 2, 3])
    out_json = Path(args.out_json) if args.out_json else results_root / "KSample8_BestL3" / "selection.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(selection, indent=2))
    print(selection["best_cell"])


if __name__ == "__main__":
    main()
