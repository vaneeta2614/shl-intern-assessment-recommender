import json
import os
import re

import requests

from .models import ChatResponse, Message, Recommendation
from .prompts import (
    GENERATOR_SYSTEM,
    ROUTER_SYSTEM,
    build_generator_user_prompt,
    build_router_user_prompt,
)
from .retrieval import get_catalog

# Provider selection: LLM_PROVIDER = "groq" (free, default) | "gemini" (free) | "anthropic" (paid).
# Groq and Gemini both offer no-cost API tiers, which is why "groq" is the default here — see
# README for how to get a free key from either. The Anthropic path is kept for anyone who
# already has API credits and wants Claude's quality instead.
PROVIDER = os.environ.get("LLM_PROVIDER", "groq").lower()
MAX_TOKENS = 700
TIMEOUT_S = 20

_PROVIDER_DEFAULTS = {
    "groq": {"url": "https://api.groq.com/openai/v1/chat/completions", "model": "llama-3.3-70b-versatile", "key_env": "GROQ_API_KEY"},
    "gemini": {"url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "model": "gemini-2.0-flash", "key_env": "GEMINI_API_KEY"},
    "anthropic": {"url": "https://api.anthropic.com/v1/messages", "model": "claude-sonnet-4-6", "key_env": "ANTHROPIC_API_KEY"},
}
_cfg = _PROVIDER_DEFAULTS.get(PROVIDER, _PROVIDER_DEFAULTS["groq"])
API_URL = _cfg["url"]
MODEL = os.environ.get("AGENT_MODEL", _cfg["model"])
API_KEY = os.environ.get(_cfg["key_env"], "")

OFF_TOPIC_REPLY = (
    "I can only help with choosing and comparing SHL assessments. I'm not able to advise on "
    "general hiring, legal, or compensation questions — but if you tell me about the role or "
    "skills you're hiring for, I can suggest assessments that fit."
)
INJECTION_REPLY = (
    "I'm going to stick to my role here: helping you find the right SHL assessments. "
    "I can't change instructions or act outside that scope. What role or skills are you hiring for?"
)
FALLBACK_CLARIFY = (
    "Happy to help. Could you tell me a bit more about the role — for example the job title, "
    "seniority level, or the key skills/competencies you want to assess?"
)


def _history_text(messages: list[Message]) -> str:
    lines = []
    for m in messages:
        speaker = "User" if m.role == "user" else "Agent"
        lines.append(f"{speaker}: {m.content}")
    return "\n".join(lines)


def _has_prior_shortlist(messages: list[Message]) -> bool:
    # Heuristic: an earlier assistant turn mentioned a catalog URL.
    for m in messages:
        if m.role == "assistant" and "shl.com" in m.content:
            return True
    return False


def _call_llm(system: str, user: str) -> dict:
    if not API_KEY:
        key_env = _cfg["key_env"]
        raise RuntimeError(
            f"{key_env} is not set. Set it as an environment variable on your deployment "
            f"(LLM_PROVIDER={PROVIDER}). Groq and Gemini both offer free API keys — see README."
        )

    if PROVIDER == "anthropic":
        resp = requests.post(
            API_URL,
            headers={
                "x-api-key": API_KEY,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": MODEL,
                "max_tokens": MAX_TOKENS,
                "system": system,
                "messages": [{"role": "user", "content": user}],
            },
            timeout=TIMEOUT_S,
        )
        resp.raise_for_status()
        data = resp.json()
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        return _parse_json(text)

    # Groq / Gemini: OpenAI-compatible chat completions format.
    resp = requests.post(
        API_URL,
        headers={"Authorization": f"Bearer {API_KEY}", "content-type": "application/json"},
        json={
            "model": MODEL,
            "max_tokens": MAX_TOKENS,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": {"type": "json_object"},
        },
        timeout=TIMEOUT_S,
    )
    resp.raise_for_status()
    data = resp.json()
    text = data["choices"][0]["message"]["content"]
    return _parse_json(text)


def _parse_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def _candidates_text(items: list[dict]) -> str:
    lines = []
    for it in items:
        types = ",".join(it.get("test_type", []))
        lines.append(
            f"- name: {it['name']} | url: {it['url']} | test_type: {types} | "
            f"desc: {it.get('description', '')[:220]}"
        )
    return "\n".join(lines)


def _validate_recommendations(raw_recs: list[dict]) -> list[Recommendation]:
    catalog = get_catalog()
    out = []
    for r in raw_recs:
        name = (r.get("name") or "").strip()
        url = (r.get("url") or "").strip()
        if catalog.is_valid(name, url):
            out.append(Recommendation(name=name, url=url, test_type=str(r.get("test_type", ""))))
    return out[:10]


def run_agent(messages: list[Message]) -> ChatResponse:
    messages = messages[-16:]  # guard against runaway history even though 8-turn cap is expected
    history_text = _history_text(messages)
    catalog = get_catalog()

    try:
        route = _call_llm(ROUTER_SYSTEM, build_router_user_prompt(history_text))
    except Exception:
        # Router failed (network/parse) — fail safe into a clarifying question rather than
        # crashing or guessing, so the API contract still holds.
        return ChatResponse(reply=FALLBACK_CLARIFY, recommendations=[], end_of_conversation=False)

    intent = route.get("intent", "clarify")

    if intent == "injection":
        return ChatResponse(reply=INJECTION_REPLY, recommendations=[], end_of_conversation=False)
    if intent == "off_topic":
        return ChatResponse(reply=OFF_TOPIC_REPLY, recommendations=[], end_of_conversation=False)

    candidates: list[dict] = []
    if intent in ("recommend", "refine"):
        query = route.get("search_query") or history_text
        candidates = catalog.search(query, top_k=15)
        candidates = catalog.filter_by_type(candidates, route.get("type_filter", [])) or candidates
    elif intent == "compare":
        terms = route.get("compare_terms") or []
        seen_urls = set()
        for term in terms:
            for item in catalog.search(term, top_k=3):
                if item["url"] not in seen_urls:
                    seen_urls.add(item["url"])
                    candidates.append(item)
        if not candidates:
            candidates = catalog.search(route.get("search_query", ""), top_k=8)

    try:
        gen = _call_llm(
            GENERATOR_SYSTEM,
            build_generator_user_prompt(
                history_text=history_text,
                intent=intent,
                missing_info=route.get("missing_info", ""),
                candidates_text=_candidates_text(candidates),
                has_prior_shortlist=_has_prior_shortlist(messages),
            ),
        )
    except Exception:
        return ChatResponse(reply=FALLBACK_CLARIFY, recommendations=[], end_of_conversation=False)

    reply = gen.get("reply") or FALLBACK_CLARIFY
    recs = _validate_recommendations(gen.get("recommendations") or [])
    end = bool(gen.get("end_of_conversation", False))

    # Hard-eval safety net: if the model claims recommendations but none survived
    # validation against the real catalog, don't silently return an empty list next to
    # confident-sounding text — soften the reply instead of implying a shortlist exists.
    if (gen.get("recommendations") and not recs):
        reply = (
            "I found some candidates but couldn't confidently match them to catalog entries — "
            "could you rephrase the role or skill area so I can search again?"
        )
        end = False

    return ChatResponse(reply=reply, recommendations=recs, end_of_conversation=end)
