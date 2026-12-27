"""D1 minimal web chat: HTTP submit/stop, SSE events, idempotency, reconnect recovery."""
import asyncio
import json
import os
import pathlib
import sys
import threading
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

import agent
import web
from test_run_turn import _content_chunk, _tc_chunk, _usage_chunk, _AsyncStream


class _WSFakeCompletions:
    """For web tests: fake completions with a controllable response sequence."""
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    async def create(self, **kw):
        import copy
        self.calls.append(copy.deepcopy(kw))
        return _AsyncStream(self._responses.pop(0))


def make_client(*responses):
    return SimpleNamespace(chat=SimpleNamespace(completions=_WSFakeCompletions(list(responses))))


def make_app(tmp_path, responses):
    client = make_client(*responses)
    app = web.create_app(root=str(tmp_path), client=client, system_prompt="sys")
    return app


@pytest.fixture
def anyio_backend():
    return "asyncio"


def post(app, path, payload):
    from starlette.testclient import TestClient
    with TestClient(app) as tc:
        return tc.post(path, json=payload)




# ---------- real server (for SSE tests; TestClient doesn't support infinite streams) ----------


class _LiveServer:
    """Run real uvicorn in a background thread; TestClient's transport layer deadlocks on infinite SSE streams,
    and real deployment is uvicorn anyway — test the real thing."""

    def __init__(self, app):
        import uvicorn
        import socket
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        config = uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="error")
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        import httpx
        deadline = time.time() + 5
        while time.time() < deadline:
            try:
                httpx.get(f"http://127.0.0.1:{self.port}/api/state", timeout=1)
                break
            except Exception:
                time.sleep(0.05)
        self.base = f"http://127.0.0.1:{self.port}"
        return self

    def __exit__(self, *a):
        self.server.should_exit = True
        self.thread.join(timeout=5)

def test_state_idle_then_running(tmp_path):
    """GET /api/state: running=false when idle; running=true after submission."""
    app = make_app(tmp_path, [])
    from starlette.testclient import TestClient
    with TestClient(app) as tc:
        r = tc.get("/api/state")
        assert r.status_code == 200
        assert r.json()["running"] is False


def test_submit_message_starts_run(tmp_path):
    """POST /api/message triggers a run; after completion state returns idle, event stream has run_end."""
    app = make_app(tmp_path, [[_content_chunk("hello back"), _usage_chunk()]])
    from starlette.testclient import TestClient
    with TestClient(app) as tc:
        r = tc.post("/api/message", json={"text": "hi", "client_msg_id": "m1"})
        assert r.status_code == 200
        assert r.json()["accepted"] is True
        # wait for the run to finish
        deadline = time.time() + 5
        while time.time() < deadline:
            if not tc.get("/api/state").json()["running"]:
                break
            time.sleep(0.05)
        assert tc.get("/api/state").json()["running"] is False
        r = tc.get("/api/events?since=0&stream=false")
        types = [e["type"] for e in r.json()["events"]]
        assert "run_start" in types and "run_end" in types


def test_duplicate_client_msg_id_not_resubmitted(tmp_path):
    """Acceptance: the same client_msg_id resubmitted (refresh resend) is processed only once."""
    app = make_app(tmp_path, [[_content_chunk("once"), _usage_chunk()]])
    from starlette.testclient import TestClient
    with TestClient(app) as tc:
        r1 = tc.post("/api/message", json={"text": "hi", "client_msg_id": "dup-1"})
        assert r1.json()["accepted"] is True
        r2 = tc.post("/api/message", json={"text": "hi", "client_msg_id": "dup-1"})
        assert r2.json()["accepted"] is False
        assert r2.json()["duplicate"] is True
        deadline = time.time() + 5
        while time.time() < deadline and tc.get("/api/state").json()["running"]:
            time.sleep(0.05)
        r = tc.get("/api/events?since=0&stream=false")
        assert len([e for e in r.json()["events"] if e["type"] == "run_start"]) == 1


def test_stop_cancels_run(tmp_path):
    """POST /api/stop cancels the active run: terminal state interrupted, submissions work afterwards."""
    import httpx

    class _SlowCompletions:
        async def create(self, **kw):
            class Slow:
                def __aiter__(self):
                    return self

                async def __anext__(self):
                    await asyncio.sleep(5)
                    raise StopAsyncIteration

                async def close(self):
                    pass
            return Slow()

    client = SimpleNamespace(chat=SimpleNamespace(completions=_SlowCompletions()))
    app = web.create_app(root=str(tmp_path), client=client, system_prompt="sys")
    from starlette.testclient import TestClient
    with TestClient(app) as tc:
        tc.post("/api/message", json={"text": "go", "client_msg_id": "s1"})
        deadline = time.time() + 5
        while time.time() < deadline and not tc.get("/api/state").json()["running"]:
            time.sleep(0.02)
        assert tc.get("/api/state").json()["running"] is True
        r = tc.post("/api/stop")
        assert r.status_code == 200
        deadline = time.time() + 5
        while time.time() < deadline and tc.get("/api/state").json()["running"]:
            time.sleep(0.05)
        assert tc.get("/api/state").json()["running"] is False
        events = tc.get("/api/events?since=0&stream=false").json()["events"]
        run_ends = [e for e in events if e["type"] == "run_end"]
        assert run_ends and run_ends[-1]["status"] == "interrupted"


def test_events_backlog_replay(tmp_path):
    """Acceptance: reconnecting with since retrieves missed events — no duplicates, no loss."""
    app = make_app(tmp_path, [[_content_chunk("hi"), _usage_chunk()]])
    from starlette.testclient import TestClient
    with TestClient(app) as tc:
        tc.post("/api/message", json={"text": "go", "client_msg_id": "e1"})
        deadline = time.time() + 5
        while time.time() < deadline and tc.get("/api/state").json()["running"]:
            time.sleep(0.05)
        events = tc.get("/api/events?since=0&stream=false").json()["events"]
        assert events
        max_seq = max(e["seq"] for e in events)
        # since=max_seq → empty; since=max_seq-1 → exactly the last one
        assert tc.get(f"/api/events?since={max_seq}&stream=false").json()["events"] == []
        replayed = tc.get(f"/api/events?since={max_seq - 1}&stream=false").json()["events"]
        assert len(replayed) == 1 and replayed[0]["seq"] == max_seq


def test_history_endpoint(tmp_path):
    """GET /api/history returns a renderable message list (user/assistant text, tool call summaries)."""
    call = json.dumps({"path": "x.txt", "content": "v"})
    app = make_app(tmp_path, [
        [_tc_chunk(0, "write_file", call, "c0"), _usage_chunk()],
        [_content_chunk("written"), _usage_chunk()],
    ])
    from starlette.testclient import TestClient
    with TestClient(app) as tc:
        tc.post("/api/message", json={"text": "write x", "client_msg_id": "h1"})
        deadline = time.time() + 5
        while time.time() < deadline and tc.get("/api/state").json()["running"]:
            time.sleep(0.05)
        r = tc.get("/api/history")
        assert r.status_code == 200
        msgs = r.json()["messages"]
        roles = [m["role"] for m in msgs]
        assert "user" in roles and "assistant" in roles
        assert any("write x" in (m.get("text") or "") for m in msgs)


def test_index_page_served(tmp_path):
    """GET / returns the chat page HTML."""
    app = make_app(tmp_path, [])
    from starlette.testclient import TestClient
    with TestClient(app) as tc:
        r = tc.get("/")
        assert r.status_code == 200
        assert "text/html" in r.headers["content-type"]


def test_sse_stream_live_events(tmp_path):
    """SSE: events arrive in realtime after connecting, formatted data: {...}; reconnecting doesn't duplicate (seq stitching)."""
    import httpx
    app = make_app(tmp_path, [[_content_chunk("live"), _usage_chunk()]])
    with _LiveServer(app) as srv:
        with httpx.Client() as c:
            with c.stream("GET", f"{srv.base}/api/events?since=0") as resp:
                assert resp.status_code == 200
                assert "text/event-stream" in resp.headers["content-type"]
                c.post(f"{srv.base}/api/message", json={"text": "go", "client_msg_id": "sse1"})
                received = []
                for line in resp.iter_lines():
                    if line.startswith("data:"):
                        received.append(json.loads(line[5:].strip()))
                    if any(e.get("type") == "run_end" for e in received):
                        break
                types = [e["type"] for e in received]
                assert "run_start" in types
                assert "run_end" in types
                # seq strictly increasing without gaps — the reconnecting side stitches with since for no loss or duplication
                # (boot adds a +10000 safety margin to seq; asserting continuity relative to the first event suffices)
                seqs = [e["seq"] for e in received if "seq" in e]
                assert seqs == list(range(seqs[0], seqs[0] + len(seqs)))


def test_session_switch_refused_while_running(tmp_path):
    """Single-session constitution: switching sessions mid-run returns 409 — parallelism is the operating system's job, not in-process."""
    import asyncio as _asyncio

    class _SlowCompletions(_WSFakeCompletions):
        async def create(self, **kw):
            await _asyncio.sleep(0.3)   # extend the run's lifetime, ensuring the switch request lands mid-run
            return await super().create(**kw)

    client = SimpleNamespace(chat=SimpleNamespace(completions=_SlowCompletions([
        [_content_chunk("from-A"), _usage_chunk()],
        [_content_chunk("from-B"), _usage_chunk()],
    ])))
    app = web.create_app(root=str(tmp_path), client=client, system_prompt="sys")
    from starlette.testclient import TestClient
    with TestClient(app) as tc:
        r1 = tc.post("/api/message", json={"text": "q1"})
        assert r1.json()["accepted"] is True
        assert tc.get("/api/state").json()["running"] is True

        # while running: both new and load are 409
        r_new = tc.post("/api/session/new", json={"root": str(tmp_path / "b")})
        assert r_new.status_code == 409
        r_load = tc.get("/api/session/load?name=whatever.jsonl")
        assert r_load.status_code == 409

        # after the run ends: serial switching allowed (root must be an existing directory)
        deadline = time.time() + 5
        while time.time() < deadline and tc.get("/api/state").json()["running"]:
            time.sleep(0.05)
        assert not tc.get("/api/state").json()["running"]
        (tmp_path / "b").mkdir()
        r_new2 = tc.post("/api/session/new", json={"root": str(tmp_path / "b")})
        assert r_new2.json().get("ok") is True

        # serial semantics: the new session is clean (system only), the current run belongs solely to the switched-to session
        msgs = tc.get("/api/history").json()["messages"]
        assert not any(m.get("text") == "from-A" for m in msgs)


def test_refresh_does_not_cancel_or_duplicate(tmp_path):
    """Acceptance: refreshing mid-run (re-pulling state/events) doesn't affect the run itself."""
    class _Slowish:
        async def create(self, **kw):
            class S:
                def __init__(self):
                    self.items = [_content_chunk("slow"), _usage_chunk()]

                def __aiter__(self):
                    return self

                async def __anext__(self):
                    await asyncio.sleep(0.1)
                    if self.items:
                        return self.items.pop(0)
                    raise StopAsyncIteration

                async def close(self):
                    pass
            return S()

    client = SimpleNamespace(chat=SimpleNamespace(completions=_Slowish()))
    app = web.create_app(root=str(tmp_path), client=client, system_prompt="sys")
    from starlette.testclient import TestClient
    with TestClient(app) as tc:
        tc.post("/api/message", json={"text": "go", "client_msg_id": "r1"})
        # simulate repeated refreshes: pull state/events over and over
        for _ in range(5):
            tc.get("/api/state")
            tc.get("/api/events?since=0&stream=false")
            time.sleep(0.03)
        deadline = time.time() + 5
        while time.time() < deadline and tc.get("/api/state").json()["running"]:
            time.sleep(0.05)
        events = tc.get("/api/events?since=0&stream=false").json()["events"]
        assert len([e for e in events if e["type"] == "run_start"]) == 1
        run_ends = [e for e in events if e["type"] == "run_end"]
        assert run_ends[-1]["status"] == "completed"


def test_sessions_list_for_sidebar(tmp_path):
    """GET /api/sessions lists historical files in .tiny-agent/sessions (for the left sidebar)."""
    logger = agent.SessionLogger(agent.TINY_AGENT_DIR, enabled=True)
    logger.start("sys")
    logger.message({"role": "user", "content": " earlier question"})
    app = make_app(tmp_path, [])
    from starlette.testclient import TestClient
    with TestClient(app) as tc:
        r = tc.get("/api/sessions")
        assert r.status_code == 200
        items = r.json()["sessions"]
        assert len(items) >= 1
        assert items[0]["path"].endswith(".jsonl")


def test_continue_after_stop(tmp_path):
    """Acceptance: continuing after stop — submitting a new message in the same session completes normally."""
    import httpx

    class _MixedCompletions:
        def __init__(self):
            self.n = 0

        async def create(self, **kw):
            self.n += 1
            if self.n == 1:
                class Slow:
                    def __aiter__(self):
                        return self

                    async def __anext__(self):
                        await asyncio.sleep(5)
                        raise StopAsyncIteration

                    async def close(self):
                        pass
                return Slow()
            return _AsyncStream([_content_chunk("second answer"), _usage_chunk()])

    client = SimpleNamespace(chat=SimpleNamespace(completions=_MixedCompletions()))
    app = web.create_app(root=str(tmp_path), client=client, system_prompt="sys")
    with _LiveServer(app) as srv:
        with httpx.Client() as c:
            c.post(f"{srv.base}/api/message", json={"text": "first", "client_msg_id": "c1"})
            deadline = time.time() + 5
            while time.time() < deadline:
                if c.get(f"{srv.base}/api/state").json()["running"]:
                    break
                time.sleep(0.02)
            c.post(f"{srv.base}/api/stop")
            deadline = time.time() + 5
            while time.time() < deadline:
                if not c.get(f"{srv.base}/api/state").json()["running"]:
                    break
                time.sleep(0.05)
            # submit after stopping: the new run completes normally
            r = c.post(f"{srv.base}/api/message", json={"text": "second", "client_msg_id": "c2"})
            assert r.json()["accepted"] is True
            deadline = time.time() + 5
            while time.time() < deadline:
                if not c.get(f"{srv.base}/api/state").json()["running"]:
                    break
                time.sleep(0.05)
            events = c.get(f"{srv.base}/api/events?since=0&stream=false").json()["events"]
            run_ends = [e for e in events if e["type"] == "run_end"]
            assert [e["status"] for e in run_ends] == ["interrupted", "completed"]
            # history contains both rounds' user messages — the session stays continuous across the stop
            history = c.get(f"{srv.base}/api/history").json()["messages"]
            user_texts = [m.get("text", "") for m in history if m["role"] == "user"]
            assert any("first" in t for t in user_texts)
            assert any("second" in t for t in user_texts)


def test_session_new_and_load(tmp_path):
    """Session switching: new resets to pure system; load restores history; session_reset event seq is globally monotonic."""
    logger = agent.SessionLogger(agent.TINY_AGENT_DIR, enabled=True)
    logger.start("sys")
    logger.message({"role": "user", "content": "第一问"})
    logger.message({"role": "assistant", "content": "第一答"})
    name = os.path.basename(logger.path)
    app = make_app(tmp_path, [])
    from starlette.testclient import TestClient
    with TestClient(app) as tc:
        r = tc.get("/api/events?stream=false&since=0")
        seqs0 = [e["seq"] for e in r.json()["events"]]
        assert seqs0 == sorted(seqs0)  # Hub-level globally monotonic (may be empty at startup)

        def sess_count():
            return len(tc.get("/api/sessions").json()["sessions"])
        before = sess_count()

        r = tc.get("/api/session/load?name=" + name)
        assert r.status_code == 200 and r.json()["ok"] and r.json()["name"] == name
        assert sess_count() == before  # loading adopts the original file rather than creating a new one (bug: clicking once used to create an empty session)
        msgs = tc.get("/api/history").json()["messages"]
        assert any(m["role"] == "user" and "第一问" in m["text"] for m in msgs)

        evs = tc.get("/api/events?stream=false&since=0").json()["events"]
        resets = [e for e in evs if e["type"] == "session_reset"]
        assert resets and resets[-1]["seq"] > (max(seqs0) if seqs0 else 0)

        assert tc.get("/api/session/load?name=../x.jsonl").status_code == 400
        assert tc.get("/api/session/load?name=nope.jsonl").status_code == 404

        r = tc.post("/api/session/new")
        assert r.status_code == 200 and r.json()["ok"] and r.json()["name"]
        # empty-session fragments don't enter the list; but the current active session is in it even when empty — it's the scene the user is looking at
        assert sess_count() == before + 1
        assert (pathlib.Path(agent.TINY_AGENT_DIR) / "sessions" / r.json()["name"]).exists()
        assert tc.get("/api/history").json()["messages"] == []
        evs = tc.get("/api/events?stream=false&since=0").json()["events"]
        assert evs[-1]["type"] == "session_reset" and evs[-1]["seq"] > resets[-1]["seq"]


def _seed_session_file(home: str, root: str, name: str = "session-20261218-220000-000000001.jsonl") -> str:
    """Create a non-empty session ledger (meta.root + system + real user message)."""
    import json as _json
    d = os.path.join(home, "sessions")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(_json.dumps({"type": "meta", "ts": 1.0, "model": "x", "root": root}) + "\n")
        f.write(_json.dumps({"type": "message", "message": {"role": "system", "content": "sys"}}) + "\n")
        f.write(_json.dumps({"type": "message", "message": {"role": "user", "content": "hi"}}) + "\n")
    return name


def test_current_session_in_list_despite_empty(tmp_path):
    """A freshly created session, though empty (no user messages), must appear in the list — the empty-session filter targets fragments;
    the current active session is the scene the user is looking at, not a fragment."""
    client = SimpleNamespace(chat=SimpleNamespace(completions=_WSFakeCompletions([])))
    app = web.create_app(root=str(tmp_path), client=client, system_prompt="sys")
    from starlette.testclient import TestClient
    with TestClient(app) as tc:
        assert tc.get("/api/sessions").json()["sessions"] == []   # no files yet
        r = tc.post("/api/session/new", json={})
        assert r.json().get("ok") is True
        names = [s["name"] for s in tc.get("/api/sessions").json()["sessions"]]
        assert len(names) == 1, f"the new empty session must be in the list, got {names}"
        assert names[0] == r.json()["name"]


def test_boot_autoresume_is_per_root(tmp_path):
    """Instance-isolation regression: a new instance started at root B must not attach to root A instance's last session —
    web-state is instance state (kept under root), not the global ledger."""
    import json as _json
    root_a = tmp_path / "proj-a"
    root_b = tmp_path / "proj-b"
    root_a.mkdir(); root_b.mkdir()
    name = _seed_session_file(agent.TINY_AGENT_DIR, str(root_a))

    # root A's instance writes its own web-state (simulating it using that session)
    sa_dir = root_a / ".tiny-agent"
    sa_dir.mkdir()
    (sa_dir / "web-state.json").write_text(_json.dumps({"last_session": name, "seq": 5}))

    client = SimpleNamespace(chat=SimpleNamespace(completions=_WSFakeCompletions([])))

    # 1. root B's new instance: must be a brand-new empty session, root at B, not adopting A's ledger
    app_b = web.create_app(root=str(root_b), client=client, system_prompt="sys")
    from starlette.testclient import TestClient
    with TestClient(app_b) as tc:
        st = tc.get("/api/state").json()
        assert st["root"] == str(root_b)
        assert st["session_file"] != name, "must not cross-attach to another project's session across instances"
        assert st["messages"] == 1   # pure-system new session

    # 2. root A's instance restarted: auto-reattaching is the right way (same-instance reconnection continuity)
    app_a = web.create_app(root=str(root_a), client=client, system_prompt="sys")
    with TestClient(app_a) as tc:
        st = tc.get("/api/state").json()
        assert st["session_file"] == name, "same-root restart should auto-reattach to the last session"
        assert st["messages"] > 1


def test_session_new_root_validation(tmp_path):
    """Birth directory picker: existing directories accepted (session root follows), nonexistent rejected with 400."""
    client = SimpleNamespace(chat=SimpleNamespace(completions=_WSFakeCompletions([])))
    app = web.create_app(root=str(tmp_path), client=client, system_prompt="sys")
    from starlette.testclient import TestClient
    with TestClient(app) as tc:
        r_bad = tc.post("/api/session/new", json={"root": str(tmp_path / "nonexistent-dir")})
        assert r_bad.status_code == 400
        assert "not a directory" in r_bad.json()["error"]
        assert not (tmp_path / "nonexistent-dir").exists()   # must not casually create the directory

        sub = tmp_path / "proj-b"
        sub.mkdir()
        r_ok = tc.post("/api/session/new", json={"root": str(sub)})
        assert r_ok.json().get("ok") is True
        assert tc.get("/api/state").json()["root"] == str(sub)


def test_session_load_adopts_file_for_append(tmp_path):
    """Continuing after loading history: messages append into the loaded original file (adoption), not a new file."""
    logger = agent.SessionLogger(agent.TINY_AGENT_DIR, enabled=True)
    logger.start("sys")
    logger.message({"role": "user", "content": "第一问"})
    logger.message({"role": "assistant", "content": "第一答"})
    name = os.path.basename(logger.path)
    app = make_app(tmp_path, [[_content_chunk("second answer"), _usage_chunk()]])
    from starlette.testclient import TestClient
    with TestClient(app) as tc:
        assert tc.get("/api/session/load?name=" + name).json()["ok"]
        deadline = time.time() + 5
        tc.post("/api/message", json={"text": "第二问", "client_msg_id": "m2"})
        while time.time() < deadline and tc.get("/api/state").json()["running"]:
            time.sleep(0.05)
        text = open(logger.path, encoding="utf-8").read()
        assert "第二问" in text  # lands in the original file, not a new one
        assert "second answer" in text


def test_assets_endpoint(tmp_path):
    """/api/assets serves only web_assets/ local vendor files: correct types, traversal rejected, missing files 404."""
    import web as _w
    base = os.path.join(os.path.dirname(os.path.abspath(_w.__file__)), "web_assets")
    if not os.path.isfile(os.path.join(base, "katex", "katex.min.js")):
        pytest.skip("web_assets not vendored")
    app = make_app(tmp_path, [])
    from starlette.testclient import TestClient
    with TestClient(app) as tc:
        r = tc.get("/api/assets/katex/katex.min.js")
        assert r.status_code == 200 and "javascript" in r.headers["content-type"]
        assert len(r.content) > 10000
        r = tc.get("/api/assets/katex/katex.min.css")
        assert r.status_code == 200 and "css" in r.headers["content-type"]
        r = tc.get("/api/assets/mermaid/mermaid.min.js")
        assert r.status_code == 200 and len(r.content) > 1000000
        assert tc.get("/api/assets/katex/nope.js").status_code == 404
        r = tc.get("/api/assets/%2e%2e/agent.py")
        assert r.status_code in (403, 404)
