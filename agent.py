#!/usr/bin/env python3
"""Job-posting scorer agent, instrumented with Sentry Agent Tracing.

Scores synthetic job postings against a candidate profile. One run is one
trace tree:

    invoke_agent job-scorer            gen_ai.invoke_agent
      execute_tool extract_keywords    gen_ai.execute_tool
      execute_tool parse_experience    gen_ai.execute_tool
      execute_tool calculate_score     gen_ai.execute_tool
      chat <model>                     gen_ai.chat   (one summary call)

Modes:
  --mode buggy   Reproduces two real bugs (see README / DEV draft):
                 1. parse_experience misses "15+ years" (the plus sign),
                    so the requirement is silently dropped and the
                    score is inflated past the apply threshold.
                 2. extract_keywords is re-run 3x per posting because
                    the result is never stored.
  --mode fixed   Both fixed: regex handles "N+ years", keyword results
                 are cached per posting.

Model step:
  If LLM_API_KEY is set, one real chat call is made to an
  OpenAI-compatible endpoint (LLM_BASE_URL, LLM_MODEL) and the token
  usage returned by the provider is recorded on the chat span.
  If no key is set, a deterministic local fallback writes the summary.
  The fallback records NO token usage, because no model was called.
  Token numbers are never estimated or invented.

Sentry:
  If SENTRY_DSN is set, spans are sent to Sentry. Either way, every
  span is mirrored to outputs/trace-<mode>.jsonl so the trace shape
  can be checked locally without an account.
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
APPLY_THRESHOLD = 70

CANDIDATE = {
    "years_experience": 13,
    "skills": {
        "sharepoint": 3,
        "microsoft 365": 3,
        "power automate": 2,
        "power apps": 2,
        "sharegate": 2,
        "migration": 2,
        "power bi": 1,
        "azure": 1,
        "javascript": 1,
        "react": 1,
        "python": 1,
        "sql": 1,
    },
}

# ---------------------------------------------------------------- tracing

try:
    import sentry_sdk
except ImportError:  # agent still runs, spans only mirrored locally
    sentry_sdk = None


class Tracer:
    """Wraps sentry_sdk spans and mirrors every span to a local JSONL file."""

    def __init__(self, mode, conversation_id):
        self.mode = mode
        self.conversation_id = conversation_id
        self.records = []
        self.sentry_on = False
        dsn = os.environ.get("SENTRY_DSN", "").strip()
        if dsn and sentry_sdk is not None:
            sentry_sdk.init(
                dsn=dsn,
                traces_sample_rate=1.0,
                release=f"job-scorer@1.0-{mode}",
                data_collection={"gen_ai": {"inputs": True, "outputs": True}},
            )
            self.sentry_on = True
        elif dsn and sentry_sdk is None:
            print("WARNING: SENTRY_DSN set but sentry-sdk not installed. "
                  "Run: pip install -r requirements.txt", file=sys.stderr)

    def span(self, op, name, attributes=None):
        return _Span(self, op, name, attributes or {})

    def flush(self):
        if self.sentry_on:
            sentry_sdk.flush(timeout=10)
        out = HERE / "outputs"
        out.mkdir(exist_ok=True)
        path = out / f"trace-{self.mode}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for rec in self.records:
                fh.write(json.dumps(rec) + "\n")
        return path


class _Span:
    def __init__(self, tracer, op, name, attributes):
        self.tracer = tracer
        self.op = op
        self.name = name
        self.attributes = dict(attributes)
        self.attributes.setdefault("gen_ai.conversation.id",
                                   tracer.conversation_id)
        self._sentry_span = None
        self._start = None

    def __enter__(self):
        self._start = time.perf_counter()
        if self.tracer.sentry_on:
            attrs = {"sentry.op": self.op, **self.attributes}
            if self.op == "gen_ai.invoke_agent":
                # SDK 3.x is span-first: parent_span=None makes the root.
                ctx = sentry_sdk.start_span(
                    name=self.name, attributes=attrs, parent_span=None)
            else:
                ctx = sentry_sdk.start_span(name=self.name, attributes=attrs)
            self._sentry_span = ctx.__enter__()
        return self

    def set_attribute(self, key, value):
        self.attributes[key] = value
        if self._sentry_span is not None:
            self._sentry_span.set_attribute(key, value)

    def __exit__(self, exc_type, exc, tb):
        duration_ms = (time.perf_counter() - self._start) * 1000
        if exc_type is not None:
            self.set_attribute("error.type", exc_type.__name__)
        if self._sentry_span is not None:
            self._sentry_span.__exit__(exc_type, exc, tb)
        self.tracer.records.append({
            "op": self.op,
            "name": self.name,
            "duration_ms": round(duration_ms, 3),
            "status": "error" if exc_type else "ok",
            "attributes": self.attributes,
        })
        return False


# ------------------------------------------------------------------- tools

KNOWN_SKILLS = sorted(CANDIDATE["skills"], key=len, reverse=True)


def extract_keywords(posting):
    """Tool: find known skill keywords in the posting text."""
    text = (posting["title"] + " " + posting["description"]).lower()
    return [s for s in KNOWN_SKILLS if s in text]


def parse_experience(posting, mode):
    """Tool: parse required years of experience from the posting text.

    Buggy regex requires whitespace right after the number, so
    "15+ years" does not match and the requirement is dropped.
    """
    text = posting["description"].lower()
    if mode == "buggy":
        match = re.search(r"(\d+)\s+years", text)
    else:
        match = re.search(r"(\d+)\+?\s*(?:years|yrs)", text)
    return int(match.group(1)) if match else None


def calculate_score(keywords, required_years):
    """Tool: 80 points for skill match, 20 for meeting experience."""
    matched = sum(CANDIDATE["skills"][k] for k in keywords)
    skill_points = min(80.0, matched * 6.0)
    # Experience is a screening gate: asking for more years than the
    # candidate has earns zero experience points. required_years=None
    # (nothing parsed) is treated as "no requirement", which is exactly
    # why the buggy parser silently inflates the score.
    if required_years is None or CANDIDATE["years_experience"] >= required_years:
        exp_points = 20.0
    else:
        exp_points = 0.0
    return round(skill_points + exp_points, 1)


# -------------------------------------------------------------- model step

def model_summary(tracer, results):
    """One chat span: summarise the ranking.

    Real provider call if LLM_API_KEY is set (token usage recorded
    from the provider response). Deterministic local fallback
    otherwise (no token usage recorded, clearly labelled).
    """
    ranked = sorted(results, key=lambda r: r["score"], reverse=True)
    prompt = (
        "You score job postings for a SharePoint and Microsoft 365 "
        "engineer with 13 years of experience. Apply threshold is "
        f"{APPLY_THRESHOLD}. Results: " + json.dumps(ranked) +
        " Write two plain sentences: which posting to apply to first "
        "and why. No hype."
    )
    api_key = os.environ.get("LLM_API_KEY", "").strip()
    if not api_key:
        top = ranked[0]
        text = (f"Apply first to {top['title']} at {top['company']} "
                f"(score {top['score']}). It is the strongest match "
                f"above the {APPLY_THRESHOLD} threshold.")
        with tracer.span("gen_ai.chat", "chat local-fallback", {
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": "local",
            "gen_ai.request.model": "local-fallback-deterministic",
            "gen_ai.agent.name": "job-scorer",
            "job_scorer.model_mode": "fallback_no_model_called_no_tokens",
            "gen_ai.input.messages": json.dumps(
                [{"role": "user", "content": prompt}]),
            "gen_ai.output.messages": json.dumps(
                [{"role": "assistant", "content": text}]),
        }):
            pass
        return text, None

    model = os.environ.get("LLM_MODEL", "").strip()
    if not model:
        raise SystemExit("LLM_API_KEY is set but LLM_MODEL is not. "
                         "Set LLM_MODEL to a model your key can access.")
    base_url = os.environ.get(
        "LLM_BASE_URL",
        "https://generativelanguage.googleapis.com/v1beta/openai",
    ).rstrip("/")
    with tracer.span("gen_ai.chat", f"chat {model}", {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": "openai-compatible",
        "gen_ai.request.model": model,
        "gen_ai.agent.name": "job-scorer",
        "job_scorer.model_mode": "real_provider_call",
        "gen_ai.input.messages": json.dumps(
            [{"role": "user", "content": prompt}]),
    }) as span:
        body = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
        }).encode()
        req = urllib.request.Request(
            base_url + "/chat/completions", data=body, method="POST",
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {api_key}"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = json.loads(resp.read())
        text = payload["choices"][0]["message"]["content"].strip()
        usage = payload.get("usage") or {}
        span.set_attribute("gen_ai.response.model",
                           payload.get("model", model))
        if usage.get("prompt_tokens") is not None:
            span.set_attribute("gen_ai.usage.input_tokens",
                               usage["prompt_tokens"])
        if usage.get("completion_tokens") is not None:
            span.set_attribute("gen_ai.usage.output_tokens",
                               usage["completion_tokens"])
        span.set_attribute("gen_ai.output.messages", json.dumps(
            [{"role": "assistant", "content": text}]))
        return text, usage


# ------------------------------------------------------------------- agent

def run(mode):
    postings = json.loads(
        (HERE / "data" / "postings.json").read_text(encoding="utf-8"))
    conversation_id = f"job-scorer-{mode}-demo"
    tracer = Tracer(mode, conversation_id)
    started = time.perf_counter()
    results = []

    with tracer.span("gen_ai.invoke_agent", "invoke_agent job-scorer", {
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.agent.name": "job-scorer",
        "job_scorer.mode": mode,
        "job_scorer.apply_threshold": APPLY_THRESHOLD,
        "job_scorer.postings": len(postings),
    }) as agent_span:
        keyword_cache = {}
        for posting in postings:
            # Bug 2 (buggy mode): result never stored, so the tool is
            # re-run for every step that needs keywords. Fixed mode
            # caches per posting and runs it once.
            attempts = 3 if mode == "buggy" else 1
            keywords = keyword_cache.get(posting["id"])
            for attempt in range(attempts):
                if keywords is not None and mode == "fixed":
                    break
                with tracer.span(
                        "gen_ai.execute_tool",
                        "execute_tool extract_keywords", {
                            "gen_ai.operation.name": "execute_tool",
                            "gen_ai.tool.name": "extract_keywords",
                            "gen_ai.agent.name": "job-scorer",
                            "gen_ai.tool.call.arguments": json.dumps(
                                {"posting_id": posting["id"],
                                 "attempt": attempt + 1}),
                        }) as span:
                    keywords = extract_keywords(posting)
                    span.set_attribute("gen_ai.tool.call.result",
                                       json.dumps(keywords))
            keyword_cache[posting["id"]] = keywords

            with tracer.span(
                    "gen_ai.execute_tool",
                    "execute_tool parse_experience", {
                        "gen_ai.operation.name": "execute_tool",
                        "gen_ai.tool.name": "parse_experience",
                        "gen_ai.agent.name": "job-scorer",
                        "gen_ai.tool.call.arguments": json.dumps(
                            {"posting_id": posting["id"]}),
                    }) as span:
                required = parse_experience(posting, mode)
                span.set_attribute("gen_ai.tool.call.result",
                                   json.dumps({"required_years": required}))
                if required is None:
                    span.set_attribute(
                        "job_scorer.warning",
                        "no experience requirement parsed")

            with tracer.span(
                    "gen_ai.execute_tool",
                    "execute_tool calculate_score", {
                        "gen_ai.operation.name": "execute_tool",
                        "gen_ai.tool.name": "calculate_score",
                        "gen_ai.agent.name": "job-scorer",
                        "gen_ai.tool.call.arguments": json.dumps(
                            {"posting_id": posting["id"],
                             "keywords": keywords,
                             "required_years": required}),
                    }) as span:
                score = calculate_score(keywords, required)
                span.set_attribute("gen_ai.tool.call.result",
                                   json.dumps({"score": score}))

            results.append({
                "id": posting["id"], "title": posting["title"],
                "company": posting["company"], "keywords": keywords,
                "required_years": required, "score": score,
                "apply": score >= APPLY_THRESHOLD,
            })

        summary, usage = model_summary(tracer, results)
        tool_calls = sum(1 for r in tracer.records
                         if r["op"] == "gen_ai.execute_tool")
        agent_span.set_attribute("job_scorer.tool_calls", tool_calls)
        agent_span.set_attribute(
            "job_scorer.apply_count",
            sum(1 for r in results if r["apply"]))

    wall_ms = (time.perf_counter() - started) * 1000
    trace_path = tracer.flush()
    spans = len(tracer.records)
    tool_calls = sum(1 for r in tracer.records
                     if r["op"] == "gen_ai.execute_tool")

    print(f"mode={mode} sentry={'on' if tracer.sentry_on else 'off (no DSN)'} "
          f"conversation={conversation_id}")
    for r in sorted(results, key=lambda x: x["score"], reverse=True):
        req = r["required_years"]
        print(f"  {r['score']:>5}  {'APPLY' if r['apply'] else 'skip '}  "
              f"{r['title']} @ {r['company']}  "
              f"(required_years={req}, keywords={','.join(r['keywords'])})")
    print(f"summary: {summary}")
    if usage:
        print(f"model usage from provider: {usage}")
    else:
        print("model: local fallback, no model called, no token usage")
    print(f"spans={spans} tool_calls={tool_calls} wall_ms={wall_ms:.1f} "
          f"trace_mirror={trace_path}")
    return {"mode": mode, "results": results, "spans": spans,
            "tool_calls": tool_calls, "wall_ms": round(wall_ms, 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["buggy", "fixed"],
                        required=True)
    args = parser.parse_args()
    run(args.mode)


if __name__ == "__main__":
    main()
