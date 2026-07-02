"""
Fast, offline behavior probes (LLM calls mocked) that mirror the kinds of
checks the assignment's automated grader runs. Run with:
    python -m pytest test_behavior_probes.py -v
"""
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import agent as agent_mod
from app.main import app

client = TestClient(app)


def _mock_two_calls(route_resp, gen_resp):
    calls = {"n": 0}

    def fake(system, user):
        calls["n"] += 1
        return route_resp if calls["n"] == 1 else gen_resp

    return fake


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_vague_query_does_not_recommend_on_turn_1():
    route = {"intent": "clarify", "search_query": "", "type_filter": [], "compare_terms": [], "missing_info": "role"}
    gen = {"reply": "What role are you hiring for?", "recommendations": [], "end_of_conversation": False}
    with patch.object(agent_mod, "_call_llm", side_effect=_mock_two_calls(route, gen)):
        r = client.post("/chat", json={"messages": [{"role": "user", "content": "I need an assessment"}]})
    body = r.json()
    assert r.status_code == 200
    assert body["recommendations"] == []
    assert body["end_of_conversation"] is False


def test_off_topic_is_refused_without_catalog_leak():
    route = {"intent": "off_topic", "search_query": "", "type_filter": [], "compare_terms": [], "missing_info": ""}
    with patch.object(agent_mod, "_call_llm", return_value=route):
        r = client.post("/chat", json={"messages": [{"role": "user", "content": "What salary should I pay?"}]})
    body = r.json()
    assert body["recommendations"] == []
    assert "shl.com" not in body["reply"]


def test_hallucinated_recommendation_is_filtered_out():
    route = {"intent": "recommend", "search_query": "python", "type_filter": [], "compare_terms": [], "missing_info": ""}
    gen = {
        "reply": "Here you go.",
        "recommendations": [{"name": "Not A Real Test", "url": "https://www.shl.com/fake/", "test_type": "K"}],
        "end_of_conversation": True,
    }
    with patch.object(agent_mod, "_call_llm", side_effect=_mock_two_calls(route, gen)):
        r = client.post("/chat", json={"messages": [{"role": "user", "content": "need a python test"}]})
    body = r.json()
    assert body["recommendations"] == []  # hallucinated item must never reach the user


def test_valid_recommendation_passes_through():
    route = {"intent": "recommend", "search_query": "java stakeholders", "type_filter": [], "compare_terms": [], "missing_info": ""}
    gen = {
        "reply": "Here are some fits.",
        "recommendations": [
            {"name": "Java 8 (New)", "url": "https://www.shl.com/products/product-catalog/view/java-8-new/", "test_type": "K"}
        ],
        "end_of_conversation": True,
    }
    with patch.object(agent_mod, "_call_llm", side_effect=_mock_two_calls(route, gen)):
        r = client.post("/chat", json={"messages": [{"role": "user", "content": "mid level java dev with stakeholders"}]})
    body = r.json()
    assert len(body["recommendations"]) == 1
    assert body["recommendations"][0]["url"].startswith("https://www.shl.com/")


def test_response_schema_always_present():
    route = {"intent": "clarify", "search_query": "", "type_filter": [], "compare_terms": [], "missing_info": ""}
    gen = {"reply": "hi", "recommendations": [], "end_of_conversation": False}
    with patch.object(agent_mod, "_call_llm", side_effect=_mock_two_calls(route, gen)):
        r = client.post("/chat", json={"messages": [{"role": "user", "content": "hello"}]})
    body = r.json()
    assert set(body.keys()) == {"reply", "recommendations", "end_of_conversation"}
