"""Tests for GEPA/ACE prompt sanitization, DataProcessor, TTC/R2R, Gate 1, bootstrap CIs, and D16 audit."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ESSAY_EVAL_ROOT = Path(__file__).resolve().parents[2]
if str(ESSAY_EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(ESSAY_EVAL_ROOT))

from apo_asap.ace_asap.data_processor import AsapDataProcessor  # noqa: E402
from apo_asap.ace_asap.playbook_inject import materialize_ace_prompt  # noqa: E402
from apo_asap.apo_paired_eval_asap import (  # noqa: E402
    check_gate1,
    paired_stratified_bootstrap_delta,
    rollout_dataset,
    stratified_bootstrap_ci,
)
from apo_asap.apo_reasoning_audit_asap import (  # noqa: E402
    audit_playbook,
    audit_reasoning_records,
    classify_gepa_edit,
)
from apo_asap.constants import DATA_DIR, PROMPTS_DIR  # noqa: E402
from apo_asap.generate_study_report import build_report, discover_cell_specs  # noqa: E402
from apo_asap.gepa_asap.prompt_io import load_seed_prompt_cfg, sanitize_system_with_diagnostics  # noqa: E402
from apo_asap.llm_client import normalize_reasoning_effort_for_model  # noqa: E402
from apo_asap.prepare_data import load_jsonl  # noqa: E402
from apo_asap.prompt_assets import format_asap_messages  # noqa: E402
from apo_asap.ttc_asap import run_k_sample_one, run_r2r_one  # noqa: E402


def test_reasoning_effort_normalization_qwen38():
    assert normalize_reasoning_effort_for_model("Qwen3.8-27B", "high") == "medium"
    assert normalize_reasoning_effort_for_model("Qwen3.8-27B", "low") == "low"
    assert normalize_reasoning_effort_for_model("Qwen3-30B-A3B-Instruct-2507", "") == ""


def test_gepa_prompt_sanitization_strips_placeholders_and_restores_short():
    seed = {"system": "You are an expert essay scorer across Sets 1-8. Return valid JSON."}
    cleaned, diag = sanitize_system_with_diagnostics(
        {"system": "Bad line with {essay}\nGood instruction that stays intact across sets."},
        seed_candidate=seed,
    )
    assert "{essay}" not in cleaned["system"]
    assert "{essay}" in diag["stripped_placeholders"]
    assert not diag["restored_seed"]

    cleaned2, diag2 = sanitize_system_with_diagnostics({"system": "too short"}, seed_candidate=seed)
    assert diag2["restored_seed"] is True
    assert cleaned2["system"] == seed["system"]


def test_ace_playbook_inject_and_data_processor(tmp_path):
    seed_p = PROMPTS_DIR / "asap_L1_defs.json"
    out_p = tmp_path / "ace_l1.json"
    pb = "## SCALE & CALIBRATION\n[scl-00001] helpful=2 harmful=0 :: Do not inflate score for length alone."
    materialize_ace_prompt(seed_p, pb, out_p)

    cfg = json.loads(out_p.read_text(encoding="utf-8"))
    assert "ace" in cfg["version"].lower()
    items = load_jsonl(DATA_DIR / "folds" / "smoke_select8.jsonl")
    sys_p, usr_p = format_asap_messages(cfg, items[0])
    assert "[scl-00001]" in usr_p
    assert "OUTPUT FORMAT (STRICT)" in usr_p

    proc = AsapDataProcessor(seed_cfg=load_seed_prompt_cfg(seed_p), feedback_mode="verdicts_directional")
    val_items = load_jsonl(DATA_DIR / "folds" / "fold0_select.jsonl")
    samples = proc.process_task_data(val_items)
    assert len(samples) == 32
    preds = [json.dumps({"reasoning": "ok", "score": int(it["score"])}) for it in val_items]
    gts = [s["target"] for s in samples]
    assert proc.answer_is_correct(preds[0], gts[0]) is True
    assert proc.evaluate_accuracy(preds, gts) == 1.0


def test_ttc_r2r_and_k_sample_mocked():
    items = load_jsonl(DATA_DIR / "folds" / "smoke_select8.jsonl")
    item = items[0]
    y_true = int(item["score"])

    draft_cfg = json.loads((PROMPTS_DIR / "asap_L3_expert.json").read_text(encoding="utf-8"))
    critic_cfg = json.loads((PROMPTS_DIR / "asap_r2r_critic.json").read_text(encoding="utf-8"))
    refiner_cfg = json.loads((PROMPTS_DIR / "asap_r2r_refiner.json").read_text(encoding="utf-8"))

    calls = {"n": 0}

    def mock_pass(model, prompt, system_prompt="", **kwargs):
        calls["n"] += 1
        if "SENIOR PSYCHOMETRIC" in system_prompt.upper():
            return (
                json.dumps({"verdict": "PASS", "issues": [], "suggested_adjustment": "NONE", "critique": "ok"}),
                0.01,
                {"prompt_tokens": 50, "completion_tokens": 20, "reasoning_tokens": 10},
            )
        return (
            json.dumps({"reasoning": "accurate", "score": y_true}),
            0.01,
            {"prompt_tokens": 40, "completion_tokens": 15, "reasoning_tokens": 0},
        )

    res = run_r2r_one(
        item,
        draft_cfg=draft_cfg,
        critic_cfg=critic_cfg,
        refiner_cfg=refiner_cfg,
        gen_model="mock-gen",
        gen_port=8000,
        gen_host="localhost",
        critic_model="mock-crit",
        critic_port=8001,
        critic_host="localhost",
        generate_fn=mock_pass,
    )
    assert res["iterations_used"] == 1
    assert res["score_flipped"] is False
    assert res["accurate_draft_flipped"] is False
    assert calls["n"] == 2

    def mock_unparsed_then_pass(model, prompt, system_prompt="", **kwargs):
        calls["n"] += 1
        if "SENIOR PSYCHOMETRIC" in system_prompt.upper():
            return ("not-json critic output", 0.01, {"prompt_tokens": 50, "completion_tokens": 20, "reasoning_tokens": 10})
        return (
            json.dumps({"reasoning": "accurate", "score": y_true}),
            0.01,
            {"prompt_tokens": 40, "completion_tokens": 15, "reasoning_tokens": 0},
        )

    calls["n"] = 0
    keep = run_r2r_one(
        item,
        draft_cfg=draft_cfg,
        critic_cfg=critic_cfg,
        refiner_cfg=refiner_cfg,
        gen_model="mock-gen",
        gen_port=8000,
        gen_host="localhost",
        critic_model="mock-crit",
        critic_port=8001,
        critic_host="localhost",
        generate_fn=mock_unparsed_then_pass,
    )
    assert keep["iterations_used"] == 1
    assert keep["score_flipped"] is False
    assert keep["trace"][0]["action"] == "STOP_PASS"
    assert calls["n"] == 2

    def mock_revise_none(model, prompt, system_prompt="", **kwargs):
        calls["n"] += 1
        if "SENIOR PSYCHOMETRIC" in system_prompt.upper():
            return (
                json.dumps({"verdict": "REVISE", "issues": ["borderline"], "suggested_adjustment": "NONE", "critique": "maybe"}),
                0.01,
                {"prompt_tokens": 50, "completion_tokens": 20, "reasoning_tokens": 10},
            )
        return (
            json.dumps({"reasoning": "accurate", "score": y_true}),
            0.01,
            {"prompt_tokens": 40, "completion_tokens": 15, "reasoning_tokens": 0},
        )

    calls["n"] = 0
    nodir = run_r2r_one(
        item,
        draft_cfg=draft_cfg,
        critic_cfg=critic_cfg,
        refiner_cfg=refiner_cfg,
        gen_model="mock-gen",
        gen_port=8000,
        gen_host="localhost",
        critic_model="mock-crit",
        critic_port=8001,
        critic_host="localhost",
        generate_fn=mock_revise_none,
    )
    assert nodir["iterations_used"] == 1
    assert nodir["score_flipped"] is False
    assert nodir["trace"][0]["action"] == "STOP_KEEP_DRAFT"
    assert calls["n"] == 2

    def mock_k(model, prompt, system_prompt="", seed=0, **kwargs):
        offset = (seed % 3) - 1
        meta_min, meta_max = int(item["r_min"]), int(item["r_max"])
        sc = max(meta_min, min(meta_max, y_true + offset))
        return json.dumps({"reasoning": f"s={seed}", "score": sc}), 0.01, {"prompt_tokens": 20, "completion_tokens": 10}

    k_res = run_k_sample_one(
        item,
        prompt_cfg=draft_cfg,
        gen_model="mock-gen",
        gen_port=8000,
        gen_host="localhost",
        k=8,
        generate_fn=mock_k,
    )
    assert k_res["k"] == 8
    assert k_res["oracle"]["soft_qwk"] == 1.0


def test_paired_eval_rollout_gate1_and_bootstrap(tmp_path):
    items = load_jsonl(DATA_DIR / "folds" / "fold0_select.jsonl")
    l0_p = PROMPTS_DIR / "asap_L0_naive.json"
    l3_p = PROMPTS_DIR / "asap_L3_expert.json"

    def bad_gen(model, prompt, system_prompt="", **kwargs):
        # Score 2 is valid across all 8 sets [2,12]..[0,3], yielding valid_json=1.0 and QWK=0.0
        return json.dumps({"reasoning": "flat", "score": 2}), 0.01, {"input_tokens": 10, "output_tokens": 5}

    def good_gen(model, prompt, system_prompt="", **kwargs):
        # Extract target set from prompt just for test mock? Better: look up essay_id from prompt text
        for it in items:
            if it["essay"][:40] in prompt:
                return (
                    json.dumps({"reasoning": "exact", "score": int(it["score"])}),
                    0.01,
                    {"input_tokens": 12, "output_tokens": 6},
                )
        return json.dumps({"reasoning": "fallback", "score": 2}), 0.01, {"input_tokens": 12, "output_tokens": 6}

    d0 = tmp_path / "l0"
    d3 = tmp_path / "l3"
    s0 = rollout_dataset(items, prompt_path=l0_p, out_dir=d0, workers=1, generate_fn=bad_gen)
    s3 = rollout_dataset(items, prompt_path=l3_p, out_dir=d3, workers=1, generate_fn=good_gen)
    assert s0["token_totals"]["gen_input_tokens"] > 0
    assert s3["token_totals"]["gen_input_tokens"] > 0
    assert s3["macro_set_qwk"] > s0["macro_set_qwk"]

    gate = check_gate1([d0], [d3], n_boot=200)
    assert gate["passed"] is True

    l3_recs = [json.loads(ln) for ln in (d3 / "predictions.jsonl").read_text().splitlines() if ln.strip()]
    l0_recs = [json.loads(ln) for ln in (d0 / "predictions.jsonl").read_text().splitlines() if ln.strip()]
    ci = stratified_bootstrap_ci(l3_recs, n_boot=200)
    assert ci["macro_qwk_ci95"][0] <= ci["macro_qwk_ci95"][1]
    delta = paired_stratified_bootstrap_delta(l3_recs, l0_recs, n_boot=200)
    assert delta["delta_macro_qwk"] > 0


def test_d16_reasoning_audit_functions():
    seed_sys = "You are an automated essay scorer. Assign a single integer score in [R_min, R_max] and return JSON."
    evo_sys = (
        seed_sys
        + "\nDo not inflate scores for word count or filler padding, and never penalize @ENTITY tags."
        + "\nReturn ONLY valid JSON with integer score inside [R_min, R_max]."
    )
    edit = classify_gepa_edit(seed_sys, evo_sys)
    assert edit["is_seed_paraphrase"] is True
    assert "length_bias_rule" in edit["edit_types"]
    assert "schema_constraint" in edit["edit_types"]

    pb = (
        "## SCALE & CALIBRATION\n"
        "[scl-00001] helpful=3 harmful=0 :: Avoid over-scoring verbose filler essays.\n"
        "[lng-00002] helpful=2 harmful=1 :: Do not penalize @CAPS/@PERSON redaction tags.\n"
    )
    pb_audit = audit_playbook(pb)
    assert pb_audit["num_bullets"] == 2
    assert pb_audit["total_helpful_tags"] == 5

    ra = audit_reasoning_records(
        [
            {"reasoning_text": "Wait, let me reconsider @CAPS1.", "reasoning_tokens": 120, "finish_reason": "stop", "response": "ok"},
            {"reasoning_text": "", "reasoning_tokens": 0, "finish_reason": "length", "response": "cut"},
        ]
    )
    assert ra["num_calls"] == 2
    assert ra["non_empty_reasoning_count"] == 1
    assert ra["truncated_count"] == 1
    assert ra["backtrack_count"] == 1


def test_ace_curator_failures_count_latest_run(tmp_path):
    from apo_asap.apo_reasoning_audit_asap import audit_run_dir

    old = tmp_path / "ace_run_20261218_070408_old" / "detailed_llm_logs"
    new = tmp_path / "ace_run_20261218_165938_new" / "detailed_llm_logs"
    old.mkdir(parents=True)
    new.mkdir(parents=True)
    (old / "curator_failures.txt").write_text("Failure Type: empty_response\n" * 4, encoding="utf-8")
    (new / "curator_failures.txt").write_text(
        "Epoch: 1\nFailure Type: empty_response\n\nFailure Type: json_parse_error\nFailure Type: empty_response\n",
        encoding="utf-8",
    )
    (tmp_path / "best_playbook.txt").write_text("[a-1] helpful=1 harmful=0 :: rule\n", encoding="utf-8")
    audit = audit_run_dir(tmp_path)
    failures = audit["ace_curator_failures"]
    assert failures["ace_run"] == "ace_run_20261218_165938_new"
    assert failures["total"] == 3
    assert failures["empty_response"] == 2
    assert failures["json_parse_error"] == 1


def test_final_report_lists_missing_required_cells(tmp_path):
    from apo_asap.generate_study_report import expected_cell_names, missing_requirements

    expected = expected_cell_names()
    assert len(expected) == 49
    assert "ACE_L3_expert" in expected
    assert "KSample8_Median8_BestL3" in expected
    assert "exp2a_full_rationale_ACE_L0_naive" in expected
    missing = missing_requirements(tmp_path, [n for n in expected if n != "ACE_L2_nodiag"])
    assert missing == ["ACE_L2_nodiag", "Gate 2 on fold 0 select"]

    gate = tmp_path / "gates" / "gate2_r2r_fold0_select"
    gate.mkdir(parents=True)
    (gate / "summary.json").write_text("{}", encoding="utf-8")
    assert missing_requirements(tmp_path, expected) == []

    old_r2r = tmp_path / "R2R_L3" / "fold0"
    old_r2r.mkdir(parents=True)
    (old_r2r / "summary.json").write_text("{}", encoding="utf-8")
    assert missing_requirements(tmp_path, expected) == [
        "R2R_L3 rerun with the conservative critic policy"
    ]
    (tmp_path / "R2R_L3_pre_conservative").mkdir()
    assert missing_requirements(tmp_path, expected) == []


def test_interim_report_marks_missing_results_and_lists_gates(tmp_path):
    from apo_asap.generate_study_report import build_report

    gates = tmp_path / "gates"
    gates.mkdir()
    (gates / "gate1_rb_l3_vs_l0.json").write_text(
        json.dumps({"passed": True, "macro_qwk_gain": 0.1909, "soft_qwk_gain": 0.03}),
        encoding="utf-8",
    )
    rep = build_report(
        results_root=tmp_path,
        out_json=tmp_path / "study_report.json",
        out_md=tmp_path / "study_summary.md",
        n_boot=20,
    )
    md = (tmp_path / "study_summary.md").read_text(encoding="utf-8")
    assert rep["complete"] is False
    assert "Interim report: required results are still missing." in md
    assert "- Gate 2 on fold 0 select" in md
    assert "| Gate 1: RB ladder progression | Passed |" in md
    assert "| Gate 2: R2R(L3) critic on fold 0 select | Missing |" in md

    gate2 = gates / "gate2_r2r_fold0_select"
    gate2.mkdir()
    (gate2 / "summary.json").write_text(
        json.dumps(
            {
                "n": 32,
                "macro_qwk_delta_vs_draft": -0.01,
                "accurate_draft_fp_flip_rate": 0.2,
                "gate2_pass": False,
            }
        ),
        encoding="utf-8",
    )
    rep = build_report(results_root=tmp_path, out_md=tmp_path / "study_summary.md", n_boot=20)
    md = (tmp_path / "study_summary.md").read_text(encoding="utf-8")
    assert rep["phase0_gates"]["gate2"]["passed"] is False
    assert "| Gate 2: R2R(L3) critic on fold 0 select | Failed |" in md
    assert "false-positive score-flip rate 20.0%" in md


def test_ace_patch_prompts_resolves_ace_utils():
    from apo_asap.ace_asap.run_train import _patch_ace_prompts

    _patch_ace_prompts()
    import utils as ace_utils

    assert "ace-framework" in str(getattr(ace_utils, "__file__", ""))
    assert ace_utils.get_section_slug("Scale and Calibration") == "scl"


def test_study_report_builder_synthetic(tmp_path):
    items = load_jsonl(DATA_DIR / "folds" / "fold0_select.jsonl")
    l0_p = PROMPTS_DIR / "asap_L0_naive.json"
    l3_p = PROMPTS_DIR / "asap_L3_expert.json"

    def gen_const(model, prompt, system_prompt="", **kwargs):
        return json.dumps({"reasoning": "flat", "score": 2}), 0.01, {"input_tokens": 10, "output_tokens": 5}

    def gen_exact(model, prompt, system_prompt="", **kwargs):
        for it in items:
            if it["essay"][:40] in prompt:
                return json.dumps({"reasoning": "ok", "score": int(it["score"])}), 0.01, {"input_tokens": 12, "output_tokens": 6}
        return json.dumps({"reasoning": "ok", "score": 2}), 0.01, {"input_tokens": 12, "output_tokens": 6}

    for fold in range(4):
        rollout_dataset(items, prompt_path=l0_p, out_dir=tmp_path / "RB_L0_naive" / f"fold{fold}", fold=fold, workers=1, generate_fn=gen_const)
        rollout_dataset(items, prompt_path=l3_p, out_dir=tmp_path / "RB_L3_expert" / f"fold{fold}", fold=fold, workers=1, generate_fn=gen_exact)

    specs = discover_cell_specs(tmp_path)
    names = [s["name"] for s in specs]
    assert "RB_L0_naive" in names and "RB_L3_expert" in names
    assert "exp2_f01_RB_L3_expert" in names
    rep = build_report(
        results_root=tmp_path,
        out_json=tmp_path / "study_report.json",
        out_md=tmp_path / "study_summary.md",
        n_boot=200,
    )
    assert rep["n_cells"] == len(names)
    md = (tmp_path / "study_summary.md").read_text(encoding="utf-8")
    assert "RB_L0_naive" in md and "RB_L3_expert" in md


def test_ace_ctx_shrink_preserves_fit_budget_and_curator_fallback(tmp_path):
    from types import SimpleNamespace
    from apo_asap.ace_asap.run_train import patch_ace_timed_llm_call
    import llm as ace_llm

    patch_ace_timed_llm_call(rc_reasoning="high")
    seen_max_tokens = []

    class _MockClient:
        class _Completions:
            def create(self, **kwargs):
                seen_max_tokens.append(kwargs.get("max_tokens"))
                if len(seen_max_tokens) == 1:
                    raise RuntimeError(
                        "Error code: 400 - maximum context length is 32768 tokens. "
                        "However, you requested 32769 tokens (24577 in the messages, 8192 in the completion)."
                    )
                msg = SimpleNamespace(content='{"operations": []}', reasoning_content="ok")
                choice = SimpleNamespace(message=msg, finish_reason="stop")
                usage = SimpleNamespace(prompt_tokens=24577, completion_tokens=10, completion_tokens_details=None)
                return SimpleNamespace(choices=[choice], usage=usage)

        def __init__(self):
            self.chat = SimpleNamespace(completions=self._Completions())

    content, _ = ace_llm.timed_llm_call(
        _MockClient(),
        "openai",
        "Qwen3.8-27B",
        "prompt",
        role="curator",
        call_id="curator_step_9",
        max_tokens=8192,
        sleep_seconds=0.01,
    )
    assert seen_max_tokens == [8192, 7679]
    assert content == '{"operations": []}'

    gen_seen = []

    class _GenTightClient:
        class _Completions:
            def create(self, **kwargs):
                gen_seen.append(kwargs.get("max_tokens"))
                if len(gen_seen) == 1:
                    raise RuntimeError(
                        "Error code: 400 - maximum context length is 24576 tokens. "
                        "However, you requested 1024 output tokens and your prompt contains at least 23553 input tokens."
                    )
                msg = SimpleNamespace(content='{"reasoning": "ok", "score": 3}', reasoning_content="")
                choice = SimpleNamespace(message=msg, finish_reason="stop")
                usage = SimpleNamespace(prompt_tokens=23553, completion_tokens=12, completion_tokens_details=None)
                return SimpleNamespace(choices=[choice], usage=usage)

        def __init__(self):
            self.chat = SimpleNamespace(completions=self._Completions())

    gen_out, _ = ace_llm.timed_llm_call(
        _GenTightClient(),
        "openai",
        "Qwen3-30B-A3B-Instruct-2507",
        "prompt",
        role="generator",
        call_id="train_e_4_s_40",
        max_tokens=2048,
        sleep_seconds=0.01,
    )
    assert gen_seen == [2048, 511]
    assert '"score": 3' in gen_out

    class _NoneClient:
        class _Completions:
            def create(self, **kwargs):
                msg = SimpleNamespace(content=None, reasoning_content="cut off")
                choice = SimpleNamespace(message=msg, finish_reason="length")
                return SimpleNamespace(choices=[choice], usage=None)

        def __init__(self):
            self.chat = SimpleNamespace(completions=self._Completions())

    fallback, _ = ace_llm.timed_llm_call(
        _NoneClient(),
        "openai",
        "Qwen3.8-27B",
        "prompt",
        role="curator",
        call_id="curator_step_10",
        max_tokens=4096,
        retries_on_timeout=2,
        sleep_seconds=0.01,
    )
    assert fallback == "INCORRECT_DUE_TO_EMPTY_RESPONSE"

    drift_seen = []

    class _DriftingInputClient:
        class _Completions:
            def create(self, **kwargs):
                requested = kwargs.get("max_tokens")
                drift_seen.append(requested)
                # Observed curator failures: each retry reported about 65 more input
                # tokens, leaving the request one token above 32768.
                reported_input = 20481 + 65 * (len(drift_seen) - 1)
                if requested + reported_input > 32768:
                    raise RuntimeError(
                        "Error code: 400 - This model's maximum context length is 32768 tokens. "
                        f"However, you requested {requested} output tokens and your prompt contains "
                        f"at least {reported_input} input tokens, for a total of at least "
                        f"{requested + reported_input} tokens."
                    )
                msg = SimpleNamespace(content='{"operations": []}', reasoning_content="ok")
                choice = SimpleNamespace(message=msg, finish_reason="stop")
                usage = SimpleNamespace(prompt_tokens=reported_input, completion_tokens=10, completion_tokens_details=None)
                return SimpleNamespace(choices=[choice], usage=usage)

        def __init__(self):
            self.chat = SimpleNamespace(completions=self._Completions())

    drift_out, _ = ace_llm.timed_llm_call(
        _DriftingInputClient(),
        "openai",
        "Qwen3.8-27B",
        "prompt",
        role="curator",
        call_id="curator_step_drift",
        max_tokens=12288,
        sleep_seconds=0.01,
    )
    assert drift_out == '{"operations": []}'
    assert len(drift_seen) <= 4


def test_select_best_l3_uses_select_scores(tmp_path):
    from apo_asap.select_best_l3 import choose_best_l3

    for cell, score in (("ACE_L3_expert", 0.80), ("GEPA_L3_expert", 0.70)):
        for f in range(4):
            train = tmp_path / "train" / cell / f"fold{f}"
            train.mkdir(parents=True)
            (train / "train_summary.json").write_text(
                json.dumps({"best_select_score": score}), encoding="utf-8"
            )
            (train / "best_prompt.json").write_text("{}", encoding="utf-8")
            ev = tmp_path / cell / f"fold{f}"
            ev.mkdir(parents=True)
            (ev / "_summary.json").write_text("{}", encoding="utf-8")
    selection = choose_best_l3(tmp_path, [0, 1, 2, 3])
    assert selection["best_cell"] == "ACE_L3_expert"
    assert selection["mean_select_scores"]["ACE_L3_expert"] == 0.80

    (tmp_path / "ACE_L3_expert" / "fold3" / "_summary.json").unlink()
    try:
        choose_best_l3(tmp_path, [0, 1, 2, 3])
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("Incomplete ACE L3 results must block BestL3 selection")


def test_report_skips_incomplete_and_discovers_best_l3(tmp_path):
    from apo_asap.generate_study_report import discover_and_audit_train_runs, discover_cell_specs

    for f in range(4):
        d = tmp_path / "KSample8_BestL3" / f"fold{f}"
        d.mkdir(parents=True)
        (d / "predictions.jsonl").write_text("{}\n", encoding="utf-8")

    names = [s["name"] for s in discover_cell_specs(tmp_path)]
    assert "KSample8_Median8_BestL3" in names
    assert "KSample8_Oracle8_BestL3" in names

    (tmp_path / "KSample8_BestL3" / "selection.json").write_text(
        '{"best_cell": "GEPA_L3_expert"}\n', encoding="utf-8"
    )
    for f in range(4):
        (tmp_path / "train" / "GEPA_L3_expert" / f"fold{f}").mkdir(parents=True)
    best_specs = {
        s["name"]: s
        for s in discover_cell_specs(tmp_path)
        if s["name"].startswith("KSample8_") and s["name"].endswith("_BestL3")
    }
    assert best_specs["KSample8_Median8_BestL3"]["train_dirs"] == [
        str(tmp_path / "train" / "GEPA_L3_expert" / f"fold{f}") for f in range(4)
    ]

    # Incomplete train dir (no train_summary.json) and smoke_* should be skipped
    (tmp_path / "train" / "ACE_L0_naive" / "fold0").mkdir(parents=True)
    (tmp_path / "train" / "smoke_test" / "fold0").mkdir(parents=True)
    (tmp_path / "train" / "smoke_test" / "fold0" / "train_summary.json").write_text("{}", encoding="utf-8")
    assert discover_and_audit_train_runs(tmp_path) == []

