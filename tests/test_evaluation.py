"""Scoring rules and the OpenAI-compatible client, against a local fake server."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from localrag.agent import Agent, NaiveRAG
from localrag.backends import OpenAICompatBackend
from localrag.evaluate import eval_agent, eval_retrieval


class Broken:
    name = "broken"
    device = "remote"

    def generate(self, *args, **kwargs):
        raise ConnectionError("server down")


def test_backend_failure_is_an_error_not_a_refusal(retriever, settings):
    question = {
        "id": "R1", "category": "refusal", "expected_doc_ids": [],
        "question": "What is the torque spec for the CNC-12 turret clamp bolts?",
    }
    backend = Broken()
    block = eval_agent(Agent(retriever, backend, settings), NaiveRAG(retriever, backend, settings),
                       [question], settings)
    for mode in ("agentic", "naive"):
        assert block[mode]["overall"]["errors"] == 1
        assert block[mode]["correct_refusal_rate"] == 0.0


def test_retrieval_eval_embeds_every_query_fresh(retriever, settings, monkeypatch):
    cached = []
    encode = retriever.embedder.encode

    def spy(texts, **kwargs):
        cached.append(kwargs.get("use_cache", True))
        return encode(texts, **kwargs)

    monkeypatch.setattr(retriever.embedder, "encode", spy)
    questions = [{"id": "Q", "question": "CNC-07 coolant check", "expected_doc_ids": ["MANUAL-CNC-07"]}]
    eval_retrieval(retriever, questions, settings=settings)
    assert cached == [False] * 4  # warm-up plus three configs with a dense stage; BM25 needs none
    assert retriever.cache_queries


@pytest.fixture
def stream_server():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            events = [{"choices": [{"delta": {"content": part}}]} for part in ("45 N", "·m")]
            if body.get("stream_options", {}).get("include_usage"):
                events.append({"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 11}})
            self.send_response(200)
            self.end_headers()
            for event in events:
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()


def test_endpoint_token_counts_come_from_the_server(stream_server, settings):
    gen = OpenAICompatBackend(endpoint=stream_server, settings=settings).generate("q")
    assert gen.text == "45 N·m"
    assert (gen.stats.prompt_tokens, gen.stats.completion_tokens) == (7, 11)
    assert gen.stats.ttft_s is not None


def test_retrieval_report_describes_the_index_it_used(tmp_path, retriever, settings):
    (tmp_path / "meta.json").write_text('{"chunk_count": 7}', encoding="utf-8")
    report = eval_retrieval(retriever, [], settings=settings, index_dir=tmp_path)
    assert report["index_meta"] == {"chunk_count": 7}
