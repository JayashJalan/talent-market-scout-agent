import threading
import time
from types import SimpleNamespace as NS

from fastapi.testclient import TestClient

from server import main
from server.runs import RunManager


class FakeGraph:
    """Real graph ki jagah: do steps stream karta hai; pause=True ho toh pehli baar interrupt par rukta hai."""

    def __init__(self, pause=False):
        self.pause, self.calls = pause, 0

    def stream(self, graph_input, cfg, stream_mode=None):
        self.calls += 1
        yield {"intake": {}}
        yield {"plan_search": {}}

    def get_state(self, cfg):
        if self.pause and self.calls == 1:
            q = NS(value={"questions": ["Which field?"]})
            return NS(next=("ask_user",), tasks=[NS(interrupts=[q])], values={})
        return NS(next=(), tasks=[], values={"brief": {"role": "X"}, "brief_markdown": "# X", "run_notes": ["n"]})


def _client(monkeypatch, graph, code=""):
    monkeypatch.setattr(main, "MANAGER", RunManager(graph))
    monkeypatch.setattr(main, "ACCESS_CODE", code)
    return TestClient(main.app)


def _wait(client, rid):
    for _ in range(100):
        r = client.get(f"/api/runs/{rid}").json()
        if r["status"] != "running":
            return r
        time.sleep(0.02)
    raise AssertionError("run did not finish")


def test_health_and_config(monkeypatch):
    client = _client(monkeypatch, FakeGraph())
    assert client.get("/api/health").json() == {"ok": True}
    assert client.get("/api/config").json() == {"access_code_required": False}


def test_access_code_is_enforced(monkeypatch):
    client = _client(monkeypatch, FakeGraph(), code="s3cret")
    assert client.get("/api/config").json() == {"access_code_required": True}
    assert client.post("/api/runs", json={"request": "Data Analyst, Bangalore"}).status_code == 401
    ok = client.post("/api/runs", json={"request": "Data Analyst, Bangalore"}, headers={"X-Access-Code": "s3cret"})
    assert ok.status_code == 200


def test_run_completes_and_returns_the_brief(monkeypatch):
    client = _client(monkeypatch, FakeGraph())
    rid = client.post("/api/runs", json={"request": "Data Analyst, Bangalore"}).json()["id"]
    r = _wait(client, rid)
    assert r["status"] == "done" and r["steps"] == ["intake", "plan_search"] and r["brief"]["role"] == "X"


def test_pause_and_resume_flow(monkeypatch):
    client = _client(monkeypatch, FakeGraph(pause=True))
    rid = client.post("/api/runs", json={"request": "Engineer, Texas"}).json()["id"]
    r = _wait(client, rid)
    assert r["status"] == "waiting" and r["questions"] == ["Which field?"]
    assert client.post(f"/api/runs/{rid}/answers", json={"answers": ["Software", "extra"]}).status_code == 400
    assert client.post(f"/api/runs/{rid}/answers", json={"answers": ["Software"]}).status_code == 200
    r = _wait(client, rid)
    assert r["status"] == "done" and r["brief"]["role"] == "X"


def test_only_one_run_at_a_time_and_bad_input_is_rejected(monkeypatch):
    gate = threading.Event()

    class Slow(FakeGraph):
        def stream(self, graph_input, cfg, stream_mode=None):
            gate.wait(5)
            yield from super().stream(graph_input, cfg, stream_mode)

    client = _client(monkeypatch, Slow())
    assert client.post("/api/runs", json={"request": "x"}).status_code == 422                 # bahut chhota
    assert client.post("/api/runs", json={"request": "Data Analyst, Bangalore"}).status_code == 200
    assert client.post("/api/runs", json={"request": "Nurse, Leeds"}).status_code == 409      # quota shared hai
    gate.set()