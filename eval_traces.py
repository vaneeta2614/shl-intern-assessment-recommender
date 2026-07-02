"""
Local replay harness so you can iterate before submitting.

It expects the 10 public traces (download link is in the assignment email)
unzipped into ./traces/, one JSON file per trace shaped roughly like:
{
  "persona": "Recruiter hiring for a mid-level backend role...",
  "facts": {"role": "Backend developer", "seniority": "Mid-level", ...},
  "expected_shortlist": ["Java 8 (New)", "SQL (New)"]
}
Adjust `load_trace` below if the real files use different keys once you've
opened one — the exact schema wasn't given in the assignment PDF, only that
each trace has a persona, a fact set, and a labeled expected shortlist.

This script is a dev-only tool for you to iterate locally before submitting — it is not part
of the deployed service, so its cost is separate from the free deployment. It calls Anthropic
by default; if you'd rather not spend anything here either, swap `simulate_user_reply` to hit
Groq's chat/completions endpoint the same way `app/agent.py` does (see LLM_PROVIDER=groq there).

Usage:
    ANTHROPIC_API_KEY=... python eval_traces.py --api-url http://localhost:8000
"""
import argparse
import json
import os
from pathlib import Path

import requests

SIM_USER_SYSTEM = """You are role-playing a hiring manager talking to an SHL assessment recommendation
chatbot. Your persona and known facts are given below. Answer the chatbot's questions truthfully using
ONLY these facts. If asked something not covered by your facts, say you don't have a strong preference.
When the chatbot gives you a shortlist of assessments, reply with exactly: END_CONVERSATION.
Keep replies short and natural, one or two sentences.

Persona: {persona}
Facts: {facts}
"""


def load_traces(dir_path: Path) -> list[dict]:
    traces = []
    for f in sorted(dir_path.glob("*.json")):
        traces.append({"file": f.name, **json.loads(f.read_text())})
    return traces


def simulate_user_reply(persona: str, facts: dict, history: list[dict], api_key: str) -> str:
    resp = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={
            "model": "claude-sonnet-4-6",
            "max_tokens": 200,
            "system": SIM_USER_SYSTEM.format(persona=persona, facts=json.dumps(facts)),
            "messages": [
                {"role": "user" if m["role"] == "assistant" else "assistant", "content": m["content"]}
                for m in history
            ]
            or [{"role": "user", "content": "(start the hiring conversation)"}],
        },
        timeout=20,
    )
    resp.raise_for_status()
    data = resp.json()
    return "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")


def recall_at_10(recommended_names: list[str], expected: list[str]) -> float:
    if not expected:
        return 1.0
    rec_lower = {n.lower() for n in recommended_names[:10]}
    hits = sum(1 for e in expected if e.lower() in rec_lower)
    return hits / len(expected)


def run_trace(trace: dict, api_url: str, api_key: str, max_turns: int = 8) -> dict:
    history: list[dict] = []
    final_recs: list[str] = []
    for turn in range(max_turns):
        if turn == 0 or history[-1]["role"] == "assistant":
            user_text = simulate_user_reply(trace["persona"], trace.get("facts", {}), history, api_key)
            if "END_CONVERSATION" in user_text:
                break
            history.append({"role": "user", "content": user_text})

        resp = requests.post(f"{api_url}/chat", json={"messages": history}, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        history.append({"role": "assistant", "content": data["reply"]})
        if data.get("recommendations"):
            final_recs = [r["name"] for r in data["recommendations"]]
        if data.get("end_of_conversation"):
            break

    score = recall_at_10(final_recs, trace.get("expected_shortlist", []))
    return {"trace": trace["file"], "recall_at_10": score, "final_recs": final_recs, "turns": len(history)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--traces-dir", default="traces")
    args = parser.parse_args()

    api_key = os.environ["ANTHROPIC_API_KEY"]
    traces = load_traces(Path(args.traces_dir))
    if not traces:
        print(f"No traces found in {args.traces_dir}/ — download the assignment's trace zip first.")
        return

    results = [run_trace(t, args.api_url, api_key) for t in traces]
    for r in results:
        print(f"{r['trace']}: recall@10={r['recall_at_10']:.2f} turns={r['turns']} recs={r['final_recs']}")
    mean_recall = sum(r["recall_at_10"] for r in results) / len(results)
    print(f"\nMean Recall@10: {mean_recall:.3f}")


if __name__ == "__main__":
    main()
