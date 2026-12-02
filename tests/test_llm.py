import json
import sys

import pytest

from transcript_annotator import llm
from transcript_annotator.engine import build_report
from transcript_annotator.io import report_from_export, to_export

from test_engine import GOOD, ann, study


def reply(*annotations, no_code=()):
    return json.dumps({"annotations": list(annotations), "no_code": list(no_code)})


def without_note(report):
    d = report.to_dict()
    d["model_note"] = None
    return d


def test_model_precedence(monkeypatch):
    monkeypatch.delenv("CPR_LLM_MODEL", raising=False)
    assert llm.resolve_model() == llm.DEFAULT_MODEL == "anthropic/claude-opus-5-5"
    monkeypatch.setenv("CPR_LLM_MODEL", "openai/gpt-5.5")
    assert llm.resolve_model() == "openai/gpt-5.5"
    assert llm.resolve_model("ollama/llama3.1") == "ollama/llama3.1"


@pytest.mark.parametrize("failure, note", [
    ("raise", "model call failed (any/model): RuntimeError: backend down. Showing the --no-llm report."),
    ("garbage", "model reply unusable (any/model): Reply holds no JSON object. Showing the --no-llm report."),
    ("wrong-shape", "model reply unusable (any/model): Reply has no 'annotations' list. Showing the --no-llm report."),
    ("refused", "model returned no content (any/model): reasoning_extraction. Showing the --no-llm report."),
])
def test_failure_degrades_to_no_llm_report_and_names_the_error(monkeypatch, failure, note):
    def fake(system, user, model, *a):
        if failure == "raise":
            raise RuntimeError("backend down")
        if failure == "refused":
            raise llm.ModelRefused("reasoning_extraction")
        return "not json at all" if failure == "garbage" else json.dumps({"annotations": "nope"})

    monkeypatch.setattr(llm, "_call_model", fake)
    doc = study(annotations=[GOOD])
    degraded = build_report(doc, model="any/model")
    baseline = build_report(doc, no_llm=True)
    assert degraded.model_note == note
    assert degraded.enrichment is None
    assert without_note(degraded) == baseline.to_dict()


def test_model_annotations_are_verified_by_engine(monkeypatch):
    invented = ann(span="I loved every minute", confidence=0.99, score=5)
    monkeypatch.setattr(llm, "_call_model", lambda s, u, m, *a: reply(GOOD, invented))
    r = build_report(study(), model="x/y")
    model = [v for v in r.annotations if v.annotation.source == "model"]
    assert [v.annotation.id for v in model] == ["m1", "m2"]
    assert [v.status for v in model] == ["anchored", "unanchored"]
    assert r.enrichment["model"] == "x/y"
    dumped = json.dumps(r.to_dict())
    assert "confidence" not in dumped and "0.99" not in dumped  # model self-grades discarded


def test_invented_code_is_flagged_not_added(monkeypatch):
    monkeypatch.setattr(llm, "_call_model", lambda s, u, m, *a: reply(ann(code_id="NEW")))
    r = build_report(study(), model="x/y")
    assert r.annotations[0].status == "unanchored"
    assert "ANN_UNKNOWN_CODE" in {f.rule_id for f in r.annotations[0].findings}
    assert "NEW" not in r.code_names


def test_batching_and_no_code(monkeypatch):
    calls = []

    def fake(system, user, model, *a):
        calls.append(json.loads(user))
        return reply(no_code=[{"segment_id": "s4", "reason": "Too general to code."}]) if len(calls) == 2 else reply(GOOD)

    monkeypatch.setattr(llm, "_call_model", fake)
    r = build_report(study(), model="x/y", batch_size=2)
    assert [[s["id"] for s in c["segments"]] for c in calls] == [["s1", "s2"], ["s3", "s4"]]
    assert all(c["codebook"][0]["include"][0]["id"] == "C1.i1" for c in calls)
    assert r.enrichment["batches"] == 2
    assert r.enrichment["no_code"] == [{"segment_id": "s4", "reason": "Too general to code."}]


def test_interviewer_only_batch_is_skipped(monkeypatch):
    calls = []
    monkeypatch.setattr(llm, "_call_model", lambda s, u, m, *a: calls.append(u) or reply())
    build_report(study(), model="x/y", batch_size=1)
    assert len(calls) == 3  # s1 is the interviewer's turn


def test_parse_reply_tolerates_fences():
    assert llm.parse_reply("```json\n" + reply(GOOD) + "\n```")["annotations"][0]["code_id"] == "C1"
    with pytest.raises(llm.ModelReplyError):
        llm.parse_reply("{broken")


def test_prompt_forbids_invention_and_verdicts():
    p = llm.SYSTEM_PROMPT
    assert "Do not invent codes" in p and "Do not invent quotes" in p
    assert "whether anything they say is true" in p and "confidence" in p


def test_no_llm_does_not_import_litellm(monkeypatch):
    monkeypatch.delitem(sys.modules, "litellm", raising=False)
    build_report(study(), no_llm=True)
    assert "litellm" not in sys.modules


# --------------------------------------------------------------------------- effort, usage, errors


class FakeLitellm:
    """Stands in for litellm: records every call, never touches a network."""

    def __init__(self, reasoning=True, content=None, usage=None, raises=None, refusal=None):
        self.calls, self.reasoning, self.raises = [], reasoning, raises
        self.content = reply(GOOD) if content is None else content
        self.refusal = refusal
        self.usage = usage or {"prompt_tokens": 100, "completion_tokens": 50,
                               "completion_tokens_details": {"reasoning_tokens": 30}}

    def supports_reasoning(self, model):
        if self.reasoning == "boom":
            raise RuntimeError("unknown model")
        return self.reasoning

    def completion(self, **kw):
        self.calls.append(kw)
        if self.raises:
            raise self.raises
        return {"choices": [{"message": {"content": self.content, "refusal": self.refusal}}], "usage": self.usage}


@pytest.fixture
def fake_litellm(monkeypatch):
    def install(**kw):
        fake = FakeLitellm(**kw)
        monkeypatch.setitem(sys.modules, "litellm", fake)
        return fake
    monkeypatch.delenv("CPR_LLM_EFFORT", raising=False)
    return install


def test_effort_precedence(monkeypatch):
    monkeypatch.delenv("CPR_LLM_EFFORT", raising=False)
    assert llm.resolve_effort() == llm.DEFAULT_EFFORT == "medium"
    monkeypatch.setenv("CPR_LLM_EFFORT", "low")
    assert llm.resolve_effort() == "low"
    assert llm.resolve_effort("max") == "max"
    monkeypatch.setenv("CPR_LLM_EFFORT", "extreme")
    with pytest.raises(ValueError, match="CPR_LLM_EFFORT"):
        llm.resolve_effort()
    assert llm.EFFORTS == ("low", "medium", "high", "xhigh", "max")


def test_effort_is_sent_to_reasoning_models(fake_litellm):
    fake = fake_litellm(reasoning=True)
    r = build_report(study(), model="anthropic/claude-opus-5-5", effort="medium")
    assert fake.calls[0]["reasoning_effort"] == "medium"
    assert r.effort == "medium"


@pytest.mark.parametrize("reasoning", [False, "boom"])
def test_effort_is_not_sent_to_other_models(fake_litellm, reasoning):
    fake = fake_litellm(reasoning=reasoning)
    r = build_report(study(), model="ollama/llama3.1")
    assert "reasoning_effort" not in fake.calls[0]
    assert r.effort is None


def test_no_sampling_settings_are_ever_sent(fake_litellm):
    fake = fake_litellm()
    build_report(study(), model="x/y", batch_size=1)
    assert fake.calls
    for call in fake.calls:
        assert not {"temperature", "top_p", "top_k"} & set(call)
        assert call.get("max_tokens", 32000) >= 32000


def test_usage_and_effort_reach_the_export(fake_litellm):
    fake_litellm()
    r = build_report(study(), model="x/y", batch_size=2)  # two batches with participants
    assert r.usage == {"calls": 2, "input_tokens": 200, "output_tokens": 100, "reasoning_tokens": 60}
    data = to_export(r)
    assert data["effort"] == "medium"
    assert data["report"]["effort"] == "medium"
    assert data["report"]["usage"]["reasoning_tokens"] == 60
    back = report_from_export(json.loads(json.dumps(data)))
    assert back.effort == "medium" and back.usage == r.usage


def test_missing_reasoning_details_count_as_zero(fake_litellm):
    fake_litellm(usage={"prompt_tokens": 10, "completion_tokens": 5, "completion_tokens_details": None})
    assert build_report(study(), model="x/y").usage["reasoning_tokens"] == 0


def test_provider_error_is_named_and_keys_are_redacted(fake_litellm):
    secret = "sk-ant-api03-" + "A" * 40
    fake_litellm(raises=RuntimeError(f"401 invalid x-api-key {secret}\nretry later " + "x" * 1400))
    r = build_report(study(annotations=[GOOD]), model="anthropic/claude-opus-5-5")
    assert r.model_note.startswith("model call failed (anthropic/claude-opus-5-5): RuntimeError: 401 invalid x-api-key [redacted] retry later")
    assert secret not in r.model_note and "\n" not in r.model_note
    assert len(r.model_note) < 1100
    assert without_note(r) == build_report(study(annotations=[GOOD]), no_llm=True).to_dict()


def test_google_style_key_is_redacted():
    assert llm._clean("bad key AIza" + "b" * 30 + " here") == "bad key [redacted] here"


def test_refusal_is_named(fake_litellm):
    fake_litellm(content="", refusal="stop_reason refusal: reasoning_extraction")
    r = build_report(study(), model="x/y")
    assert r.model_note.startswith("model returned no content (x/y): stop_reason refusal: reasoning_extraction")


def test_failed_batch_is_named_and_others_stand(monkeypatch):
    calls = []

    def fake(system, user, model, effort=None, usage=None, timeout=None):
        calls.append(user)
        if len(calls) == 2:
            raise TimeoutError("read timed out")
        return reply(GOOD)

    monkeypatch.setattr(llm, "_call_model", fake)
    r = build_report(study(), model="x/y", batch_size=2)
    assert r.enrichment["batches"] == 1
    assert [v.annotation.id for v in r.annotations] == ["m1"]
    assert r.model_note == ("Some batches failed and their segments have no model annotations: "
                            "batch 2 of 2 (s3-s4): model call failed (x/y): TimeoutError: read timed out")


# --------------------------------------------------------------------------- hard wall-clock limit per call


def slow_litellm(monkeypatch, seconds=5.0, seen=None):
    """A litellm whose completion stalls for `seconds`. Never touches a network."""
    import time
    import types

    def completion(**kw):
        if seen is not None:
            seen.append(kw)
        time.sleep(seconds)
        return {"choices": [{"message": {"content": reply(GOOD)}}], "usage": {}}

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(
        completion=completion, supports_reasoning=lambda model: True))
    monkeypatch.delenv("CPR_LLM_EFFORT", raising=False)
    monkeypatch.delenv("CPR_LLM_TIMEOUT", raising=False)


def test_timeout_precedence_and_validation(monkeypatch):
    monkeypatch.delenv("CPR_LLM_TIMEOUT", raising=False)
    assert llm.resolve_timeout() == llm.DEFAULT_TIMEOUT == 300
    monkeypatch.setenv("CPR_LLM_TIMEOUT", "45")
    assert llm.resolve_timeout() == 45 and llm.resolve_timeout(10) == 10
    for bad in ("soon", "0", "-3"):
        monkeypatch.setenv("CPR_LLM_TIMEOUT", bad)
        with pytest.raises(ValueError, match="CPR_LLM_TIMEOUT"):
            llm.resolve_timeout()
        with pytest.raises(ValueError, match="CPR_LLM_TIMEOUT"):
            build_report(study(), model="x/y")  # validated before any call
    monkeypatch.delenv("CPR_LLM_TIMEOUT")
    with pytest.raises(ValueError):
        llm.resolve_timeout(0)


def test_stalled_call_is_cut_at_the_wall_clock_and_the_rule_result_stands(monkeypatch):
    import time

    seen = []
    slow_litellm(monkeypatch, seconds=5.0, seen=seen)
    doc = study(annotations=[GOOD])
    t0 = time.monotonic()
    r = build_report(doc, model="x/y", timeout=0.3)
    assert time.monotonic() - t0 < 2
    assert r.model_note == ("model call failed (x/y): CallTimeout: no reply within 0.3 s (the time limit; "
                            "raise it with --timeout or CPR_LLM_TIMEOUT). Showing the --no-llm report.")
    assert seen[0]["timeout"] == 0.3  # litellm's own read timeout is set too
    assert without_note(r) == build_report(doc, no_llm=True).to_dict()


def test_each_batch_gets_its_own_limit_and_a_timed_out_batch_is_named(monkeypatch):
    import time

    calls = []

    def completion(**kw):
        calls.append(kw)
        if len(calls) == 2:
            time.sleep(5)
        return {"choices": [{"message": {"content": reply(GOOD)}}], "usage": {}}

    import types
    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(
        completion=completion, supports_reasoning=lambda model: False))
    t0 = time.monotonic()
    r = build_report(study(), model="x/y", batch_size=2, timeout=0.3)
    assert time.monotonic() - t0 < 2
    assert [c["timeout"] for c in calls] == [0.3, 0.3]
    assert r.enrichment["batches"] == 1
    assert r.model_note == ("Some batches failed and their segments have no model annotations: "
                            "batch 2 of 2 (s3-s4): model call failed (x/y): CallTimeout: no reply within 0.3 s "
                            "(the time limit; raise it with --timeout or CPR_LLM_TIMEOUT)")


def test_time_limit_works_off_the_main_thread(monkeypatch):
    # Streamlit runs the script in a worker thread, where signal-based limits cannot work.
    import threading

    slow_litellm(monkeypatch, seconds=5.0)
    box = {}
    t = threading.Thread(target=lambda: box.update(r=build_report(study(), model="x/y", timeout=0.3)))
    t.start()
    t.join(3)
    assert not t.is_alive() and "CallTimeout" in box["r"].model_note


def test_errors_inside_the_deadline_thread_reach_the_caller(fake_litellm):
    fake_litellm(raises=ConnectionError("provider down"))
    r = build_report(study(), model="x/y", timeout=5)
    assert r.model_note.startswith("model call failed (x/y): ConnectionError: provider down")
