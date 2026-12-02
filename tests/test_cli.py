import json

import pytest
from click.testing import CliRunner

from transcript_annotator import llm
from transcript_annotator.cli import main
from transcript_annotator.models import AI_PARADIGM, EXPORT_SCHEMA

from test_engine import GOOD, ann, study


@pytest.fixture
def files(tmp_path):
    s = tmp_path / "study.json"
    s.write_text(json.dumps(study()))
    a = tmp_path / "annotations.json"
    a.write_text(json.dumps({"annotations": [GOOD, ann(span="not there")]}))
    rv = tmp_path / "reviews.json"
    rv.write_text(json.dumps([{"annotation_id": "r2", "decision": "accept"}]))
    return {"study": str(s), "annotations": str(a), "reviews": str(rv), "dir": tmp_path}


def invoke(*args):
    r = CliRunner().invoke(main, list(args))
    assert r.exit_code == 0, r.output
    return r.output


def test_paradigm_and_version():
    assert AI_PARADIGM in invoke("paradigm")
    assert "transcript-annotator" in invoke("--version")


def test_run_no_llm_json_is_valid_and_versioned(files):
    payload = json.loads(invoke("run", files["study"], "--no-llm", "--format", "json"))
    assert payload["schema"] == EXPORT_SCHEMA
    assert payload["model"] is None
    assert payload["report"]["enrichment"] is None
    assert "_cpr_synthetic" not in payload


def test_run_no_llm_never_calls_model(files, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("model called under --no-llm")

    monkeypatch.setattr(llm, "_call_model", boom)
    assert "Deliberation prompts" in invoke("run", files["study"], "--no-llm")


def test_run_with_researcher_annotations_and_reviews(files):
    out = invoke("run", files["study"], "--no-llm", "--annotations", files["annotations"],
                 "--reviews", files["reviews"])
    assert "Researcher annotations (2)" in out
    assert "SPAN_NOT_FOUND" in out
    assert "REVIEW_ACCEPTED_WITH_HIGH" in out


def test_export_then_review_and_agreement(files, monkeypatch):
    reply = json.dumps({"annotations": [GOOD], "no_code": []})
    monkeypatch.setattr(llm, "_call_model", lambda s, u, m, *a: reply)
    run = files["dir"] / "run.json"
    invoke("export", files["study"], "--annotations", files["annotations"], "--model", "x/y", "-o", str(run))
    data = json.loads(run.read_text())
    assert data["model"] == "x/y"
    assert [v["annotation"]["id"] for v in data["report"]["annotations"]] == ["r1", "r2", "m1"]

    out = invoke("review", str(run), files["reviews"], "-o", str(files["dir"] / "reviewed.json"))
    assert "REVIEW_ACCEPTED_WITH_HIGH" in out and "UNREVIEWED" in out
    reviewed = json.loads((files["dir"] / "reviewed.json").read_text())
    assert reviewed["report"]["review"]

    table = invoke("agreement", str(run))
    assert "both 1" in table


def test_check_never_calls_model(files):
    out = invoke("check", files["study"])
    assert "Transcript readiness" in out and "Codebook" in out


def test_run_rejects_export_as_study(files):
    path = files["dir"] / "run.json"
    path.write_text(invoke("export", files["study"], "--no-llm"))
    r = CliRunner().invoke(main, ["run", str(path), "--no-llm"])
    assert r.exit_code != 0


def test_threshold_options():
    from pathlib import Path
    ex = str(Path(__file__).resolve().parent.parent / "examples" / "thin-transcript.json")
    assert "INTERVIEWER_HEAVY" in invoke("check", ex)
    assert "INTERVIEWER_HEAVY" not in invoke("check", ex, "--interviewer-share", "0.99")
    assert "SEG_LONG" not in invoke("run", ex, "--no-llm", "--long-segment", "1000")


def test_cli_prints_model_note_to_stderr(files, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("provider said no")

    monkeypatch.setattr(llm, "_call_model", boom)
    r = CliRunner().invoke(main, ["run", files["study"], "--model", "x/y", "--format", "json"])
    assert r.exit_code == 0, r.output
    assert "Note: model call failed (x/y): RuntimeError: provider said no" in r.stderr
    assert json.loads(r.stdout)["report"]["model_note"].startswith("model call failed (x/y)")


def test_cli_effort_flag_reaches_the_call(files, monkeypatch):
    seen = []
    monkeypatch.setattr(llm, "_reasoning_kwargs", lambda model, effort: {"reasoning_effort": effort})
    monkeypatch.setattr(llm, "_call_model", lambda s, u, m, effort=None, usage=None, timeout=None: seen.append(effort)
                        or json.dumps({"annotations": [GOOD], "no_code": []}))
    payload = json.loads(invoke("run", files["study"], "--model", "x/y", "--effort", "low", "--format", "json"))
    assert seen == ["low"] and payload["effort"] == "low"


def test_cli_rejects_bad_effort_env(files, monkeypatch):
    monkeypatch.setenv("CPR_LLM_EFFORT", "extreme")
    r = CliRunner().invoke(main, ["run", files["study"], "--model", "x/y"])
    assert r.exit_code == 2 and "CPR_LLM_EFFORT" in r.output


def test_cli_timeout_flag_cuts_a_stalled_call(files, monkeypatch):
    from test_llm import slow_litellm

    slow_litellm(monkeypatch, seconds=5.0)
    r = CliRunner().invoke(main, ["run", files["study"], "--model", "x/y", "--timeout", "0.3", "--format", "json"])
    assert r.exit_code == 0, r.output
    assert "CallTimeout: no reply within 0.3 s" in r.stderr
    assert "CallTimeout: no reply within 0.3 s" in json.loads(r.stdout)["report"]["model_note"]


def test_cli_rejects_bad_timeout(files, monkeypatch):
    r = CliRunner().invoke(main, ["run", files["study"], "--model", "x/y", "--timeout", "0"])
    assert r.exit_code == 2
    monkeypatch.setenv("CPR_LLM_TIMEOUT", "soon")
    r = CliRunner().invoke(main, ["run", files["study"], "--model", "x/y"])
    assert r.exit_code == 2 and "CPR_LLM_TIMEOUT" in r.output
