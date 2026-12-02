"""Model layer for transcript-annotator: slow annotation with a written rationale per code.

One model reads the researcher's codebook and the transcript in consecutive batches and
proposes annotations, each with its span, the criteria it meets, the exclusions it considered,
its rationale, a counter-reading and the alternatives it rejected. The engine verifies every
one. Any confidence or score the model returns is discarded. On any failure or unparseable
reply, the caller falls back to the --no-llm report with a note that names the error.

Every model call has a hard wall-clock limit (default 300 s, --timeout or CPR_LLM_TIMEOUT). The
limit is per call, so each batch gets its own; a batch that times out fails like any other.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Optional

from .engine import parse_annotations, parse_study
from .models import Annotation

DEFAULT_MODEL = "anthropic/claude-opus-5-5"
DEFAULT_BATCH_SIZE = 20

EFFORTS = ("low", "medium", "high", "xhigh", "max")
DEFAULT_EFFORT = "medium"
EFFORT_ENV = "CPR_LLM_EFFORT"
DEFAULT_TIMEOUT = 300.0  # seconds of wall-clock time per model call
TIMEOUT_ENV = "CPR_LLM_TIMEOUT"
_NOTE_MAX = 1000
_KEY_LIKE = re.compile(r"(sk-[A-Za-z0-9_-]{8,}|AIza[0-9A-Za-z_-]{20,})")

SYSTEM_PROMPT = """You are helping a human researcher code an interview transcript slowly, \
against the researcher's own codebook. You propose annotations; the researcher reviews your \
reasoning and decides. You never decide.

For each participant segment, read it in context and decide which codebook codes, if any, \
apply. For every code you apply, show your work:
- span: an exact, verbatim quote from that segment's text. Copy it character for character. \
Never paraphrase, merge segments or invent words.
- criteria_met: the ids of the code's include criteria the span meets. Use only ids from the codebook.
- exclusions_considered: each of the code's exclude criteria, by id, with one line on why it \
does or does not rule the code out.
- reasoning: two to four sentences linking the span to the criteria.
- counter_reading: the strongest reason this might not be the code.
- alternatives: ids of other codebook codes you considered and rejected.

Rules:
- Use only codes in the codebook. Do not invent codes. If no code fits a participant segment, \
add it to no_code with a short reason.
- Do not code interviewer turns.
- Do not invent quotes, data, citations or facts about participants.
- Do not judge participants, and do not state whether anything they say is true.
- Do not give confidence scores, ratings or rankings.

Reply with JSON only, in this shape:
{"annotations": [{"segment_id": "...", "code_id": "...", "span": "...", "criteria_met": ["..."], \
"exclusions_considered": [{"id": "...", "reason": "..."}], "reasoning": "...", \
"counter_reading": "...", "alternatives": ["..."]}],
 "no_code": [{"segment_id": "...", "reason": "..."}]}"""


def resolve_model(model: Optional[str] = None) -> str:
    """--model flag, then CPR_LLM_MODEL, then the default."""
    return model or os.environ.get("CPR_LLM_MODEL") or DEFAULT_MODEL


def resolve_effort(effort: Optional[str] = None) -> str:
    """--effort flag, then CPR_LLM_EFFORT, then the default (medium)."""
    if effort:
        if effort not in EFFORTS:
            raise ValueError(f"Reasoning effort must be one of {', '.join(EFFORTS)}, got {effort!r}.")
        return effort
    env = os.environ.get(EFFORT_ENV)
    if env:
        if env not in EFFORTS:
            raise ValueError(f"{EFFORT_ENV}={env!r} is not a reasoning effort; use one of {', '.join(EFFORTS)}.")
        return env
    return DEFAULT_EFFORT


def resolve_timeout(timeout: Optional[float] = None) -> float:
    """--timeout flag, then CPR_LLM_TIMEOUT, then the default (300 s). Seconds per model call."""
    raw: Any = timeout if timeout is not None else os.environ.get(TIMEOUT_ENV)
    if raw is None or raw == "":
        return DEFAULT_TIMEOUT
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"Timeout must be a number of seconds, got {raw!r} (from {TIMEOUT_ENV} or --timeout).")
    if value <= 0:
        raise ValueError(f"Timeout must be more than 0 seconds, got {raw!r} (from {TIMEOUT_ENV} or --timeout).")
    return value


class CallTimeout(TimeoutError):
    """The model call did not finish within the wall-clock limit."""


def _with_deadline(fn, seconds: float):
    """Run fn() and wait at most `seconds` of wall-clock time for it.

    litellm's own `timeout` bounds each network read, so a connection that stalls while still
    open can run far past it. This is a real limit: fn runs in a daemon thread and is abandoned
    when time is up. It works off the main thread too (Streamlit), so no signals.
    """
    box: dict[str, Any] = {}

    def run() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:  # handed to the caller below
            box["error"] = exc

    worker = threading.Thread(target=run, name="tan-model-call", daemon=True)
    worker.start()
    worker.join(seconds)
    if worker.is_alive():
        raise CallTimeout(f"no reply within {seconds:g} s (the time limit; raise it with --timeout "
                          f"or {TIMEOUT_ENV})")
    if "error" in box:
        raise box["error"]
    return box["value"]


def _reasoning_kwargs(model: str, effort: Optional[str]) -> dict[str, Any]:
    """Send the effort only to models that reason; litellm maps it to each provider's setting."""
    if not effort:
        return {}
    try:
        import litellm

        with _silenced():  # litellm prints a provider banner for ids it does not know
            supported = bool(litellm.supports_reasoning(model=model))
    except Exception:
        supported = False
    return {"reasoning_effort": effort} if supported else {}


def _clean(message: Any) -> str:
    """One line, key-like strings redacted, at most _NOTE_MAX characters."""
    text = _KEY_LIKE.sub("[redacted]", " ".join(str(message).split()))
    return text if len(text) <= _NOTE_MAX else text[: _NOTE_MAX - 3] + "..."


def describe_failure(exc: BaseException, model: str) -> str:
    """The note a user sees when a model call fails. Names the error; never swallows it."""
    if isinstance(exc, ModelRefused):
        return f"model returned no content ({model}): {_clean(exc)}"
    if isinstance(exc, ModelReplyError):
        return f"model reply unusable ({model}): {_clean(exc)}"
    return f"model call failed ({model}): {type(exc).__name__}: {_clean(exc)}"


def _empty_usage() -> dict[str, int]:
    return {"calls": 0, "input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}


def _get(obj: Any, key: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _add_usage(total: dict[str, int], resp: Any) -> None:
    u = _get(resp, "usage")
    total["calls"] += 1
    total["input_tokens"] += int(_get(u, "prompt_tokens") or 0)
    total["output_tokens"] += int(_get(u, "completion_tokens") or 0)
    total["reasoning_tokens"] += int(_get(_get(u, "completion_tokens_details"), "reasoning_tokens") or 0)


@dataclass
class ModelResult:
    model: str
    annotations: list[Annotation] = field(default_factory=list)
    no_code: list[dict[str, str]] = field(default_factory=list)
    batches: int = 0
    effort: Optional[str] = None
    usage: dict[str, int] = field(default_factory=_empty_usage)
    failures: list[str] = field(default_factory=list)


class ModelReplyError(ValueError):
    """The model replied, but not with the JSON shape asked for."""


class ModelRefused(RuntimeError):
    """The provider returned no content (a refusal or an empty reply)."""


@contextlib.contextmanager
def _silenced():
    """litellm prints banners to stdout/stderr that corrupt JSON output. Swallow them."""
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        yield


def _call_model(system: str, user: str, model: str, effort: Optional[str] = None,
                usage: Optional[dict[str, int]] = None, timeout: Optional[float] = None) -> str:
    """One completion, cut at the wall-clock limit (CallTimeout). No temperature or other
    sampling setting is ever sent."""
    import litellm  # lazy: --no-llm paths never import it

    seconds = resolve_timeout(timeout)
    extra = _reasoning_kwargs(model, effort)
    with _silenced():
        resp = _with_deadline(lambda: litellm.completion(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            timeout=seconds,
            **extra,
        ), seconds)
    if usage is not None:
        _add_usage(usage, resp)
    msg = resp["choices"][0]["message"]
    content = _get(msg, "content")
    if not content:
        raise ModelRefused(str(_get(msg, "refusal") or "empty reply"))
    return content


def parse_reply(text: str) -> dict[str, Any]:
    """Pull the JSON object out of a reply (tolerates code fences and leading prose)."""
    if not isinstance(text, str):
        raise ModelReplyError("Reply is not text.")
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start, end = t.find("{"), t.rfind("}")
    if start < 0 or end <= start:
        raise ModelReplyError("Reply holds no JSON object.")
    try:
        data = json.loads(t[start:end + 1])
    except json.JSONDecodeError as exc:
        raise ModelReplyError(f"Reply is not valid JSON: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("annotations", []), list):
        raise ModelReplyError("Reply has no 'annotations' list.")
    return data


def _codebook_block(doc: dict[str, Any]) -> list[dict[str, Any]]:
    study = parse_study(doc)
    return [
        {"id": c.id, "name": c.name, "definition": c.definition,
         "include": [{"id": x.id, "text": x.text} for x in c.include],
         "exclude": [{"id": x.id, "text": x.text} for x in c.exclude],
         "examples": list(c.examples)}
        for c in study.codebook
    ]


def build_prompt(doc: dict[str, Any], batch: list[dict[str, Any]]) -> str:
    study = parse_study(doc)
    return json.dumps({
        "research_question": study.question,
        "codebook": _codebook_block(doc),
        "segments": batch,
    }, indent=1, ensure_ascii=False)


def annotate(doc: dict[str, Any], model: Optional[str] = None, batch_size: int = DEFAULT_BATCH_SIZE,
             effort: Optional[str] = None, timeout: Optional[float] = None) -> ModelResult:
    """Ask one model for slow annotations, batch by batch.

    A batch that fails is recorded in `failures` and the other batches stand. If every batch
    fails, the first error is raised and the caller (see `build_report`) degrades to the
    --no-llm report with a note naming that error.
    """
    model = resolve_model(model)
    effort = resolve_effort(effort)
    timeout = resolve_timeout(timeout)  # per call: each batch gets the full limit
    sent = _reasoning_kwargs(model, effort).get("reasoning_effort")
    study = parse_study(doc)
    segments = [{"id": s.id, "speaker": s.speaker, "role": s.role, "text": s.text} for s in study.transcript]
    size = max(1, int(batch_size))
    result = ModelResult(model=model, effort=sent)
    raw: list[dict[str, Any]] = []
    batches = [segments[i:i + size] for i in range(0, len(segments), size)]
    batches = [b for b in batches if any(s["role"] == "participant" for s in b)]
    first_error: Optional[BaseException] = None
    for idx, batch in enumerate(batches, start=1):
        try:
            reply = parse_reply(_call_model(SYSTEM_PROMPT, build_prompt(doc, batch), model, sent, result.usage,
                                            timeout))
        except Exception as exc:  # recorded and named, never swallowed
            first_error = first_error or exc
            span = f"{batch[0]['id']}-{batch[-1]['id']}" if len(batch) > 1 else batch[0]["id"]
            result.failures.append(f"batch {idx} of {len(batches)} ({span}): {describe_failure(exc, model)}")
            continue
        raw += [a for a in reply.get("annotations", []) if isinstance(a, dict)]
        result.no_code += [
            {"segment_id": str(n.get("segment_id", "")), "reason": str(n.get("reason", ""))}
            for n in reply.get("no_code", []) or [] if isinstance(n, dict)
        ]
        result.batches += 1
    if first_error is not None and result.batches == 0:
        raise first_error
    # Keep only the fields the engine verifies; any confidence or score is discarded here.
    result.annotations = parse_annotations(raw, "m", source="model")
    return result
