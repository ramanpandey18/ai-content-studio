# tests/test_api.py — automated tests. Run from repo root:
#   python -m pytest tests/ -q
# Fully offline: Gemini disabled (mock nodes), tmp SQLite DBs.
import asyncio
import threading
import time
from types import SimpleNamespace

from app.agents.nodes import _extract_llm_text
from app.api import routes
from app.core import storage


def _wait_for_status(client, job_id, want, timeout=10.0):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        last = client.get(f"/api/studio/{job_id}").json()
        if last.get("status") == want:
            return last
        time.sleep(0.1)
    raise AssertionError(f"job {job_id} never reached {want!r}; last={last}")


def test_health(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["gemini_configured"] is False
    assert body["checkpointer"] == "AsyncSqliteSaver"


def test_create_mock_job_completes_and_approves(client):
    res = client.post(
        "/api/studio/create",
        json={"prompt": "Write a blog about LangGraph reflection loops",
              "tone": "professional", "content_type": "blog"},
    )
    assert res.status_code == 202
    job_id = res.json()["job_id"]

    job = _wait_for_status(client, job_id, "awaiting_approval")
    assert job["drafts"], "expected at least one draft from the mock writer"
    assert job["final_content"]

    approved = client.post(f"/api/studio/{job_id}/approve", json={"approved": True})
    assert approved.status_code == 200
    assert approved.json()["status"] == "completed"


def test_sse_emits_token_delta_for_completed_job(client):
    storage.create_job("job-seeded", "Seed prompt")
    storage.update_job(
        "job-seeded",
        status="completed",
        drafts=[{"iteration": 1, "draft": "Hello scored draft", "score": 9,
                 "feedback": "Good", "suggestions": []}],
        final_content="Hello final",
    )

    res = client.get("/api/studio/job-seeded/stream")
    assert res.status_code == 200
    assert "text/event-stream" in res.headers["content-type"]
    assert "event: token" in res.text
    assert '"token": "Hello scored draft"' in res.text
    assert "event: draft" in res.text
    assert "event: completed" in res.text
    assert "[DONE]" in res.text


def test_sse_streams_growing_draft_as_token_deltas(client):
    storage.create_job("job-growing", "Grow prompt")
    storage.update_job(
        "job-growing", status="running",
        drafts=[{"iteration": 1, "draft": "Hello "}],
    )

    def grow():
        storage.update_job("job-growing", drafts=[{"iteration": 1, "draft": "Hello world"}])

    def finish():
        storage.update_job(
            "job-growing", status="completed",
            drafts=[{"iteration": 1, "draft": "Hello world", "score": 9,
                     "feedback": "Good", "suggestions": []}],
            final_content="Hello world final",
        )

    threading.Timer(0.3, grow).start()
    threading.Timer(0.6, finish).start()

    tokens = []
    with client.stream("GET", "/api/studio/job-growing/stream") as res:
        assert res.status_code == 200
        for line in res.iter_lines():
            if line.startswith("data: {"):
                import json

                payload = json.loads(line[len("data: "):])
                if payload.get("type") == "token":
                    tokens.append(payload["token"])
            if line == "data: [DONE]":
                break

    assert tokens == ["Hello ", "world"]


class _FakeGraph:
    """Minimal stand-in emitting the astream_events shape _run_graph_job consumes."""

    async def astream_events(self, _input, config=None, version=None):
        def chunk(text):
            return {"event": "on_chat_model_stream",
                    "metadata": {"langgraph_node": _node},
                    "data": {"chunk": SimpleNamespace(content=text)}}

        _node = "writer"
        yield {"event": "on_chain_start", "name": "writer",
               "metadata": {"langgraph_node": "writer"}}
        yield chunk("Hello ")
        yield chunk("world")
        yield {"event": "on_chain_end", "name": "writer",
               "data": {"output": {"draft": "Hello world", "iteration": 1,
                                   "drafts": [{"iteration": 1, "draft": "Hello world"}]}}}
        yield {"event": "on_chain_end", "name": "critic",
               "data": {"output": {"score": 9, "feedback": "Good", "suggestions": ["Tighten"]}}}
        _node = "editor"
        yield {"event": "on_chain_start", "name": "editor",
               "metadata": {"langgraph_node": "editor"}}
        yield chunk("Polished ")
        yield chunk("final")
        yield {"event": "on_chain_end", "name": "editor",
               "data": {"output": {"final_content": "Polished final",
                                   "status": "awaiting_approval"}}}

    async def aget_state(self, _config):
        return SimpleNamespace(next=["human_approval"],
                               values={"final_content": "Polished final"})


def test_token_capture_from_astream_events(client, monkeypatch):
    storage.create_job("job-tokens", "Token prompt")
    monkeypatch.setattr(routes, "build_stateful_graph", lambda checkpointer: _FakeGraph())

    asyncio.run(routes._run_graph_job("job-tokens"))

    job = storage.get_job("job-tokens")
    assert job["drafts"][0]["draft"] == "Hello world"
    assert job["drafts"][0]["score"] == 9
    assert job["final_content"] == "Polished final"
    assert job["status"] == "awaiting_approval"


def test_extract_llm_text_variants():
    assert _extract_llm_text(None) == ""
    assert _extract_llm_text("plain") == "plain"
    assert _extract_llm_text([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]) == "a\n\nb"
    assert _extract_llm_text([SimpleNamespace(text="chunky")]) == "chunky"
