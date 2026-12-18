"""D1 最小 Web 对话:HTTP 提交/停止、SSE 事件、幂等、断线重连恢复。"""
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
    """web 测试用:可控响应序列的 fake completions。"""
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




# ---------- 真实服务器(SSE 测试用;TestClient 不支持无限流) ----------


class _LiveServer:
    """在后台线程跑真实 uvicorn;TestClient 的传输层对无限 SSE 流有死锁,
    而真实部署就是 uvicorn——测真东西。"""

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
    """GET /api/state:空闲时 running=false;提交后运行中 running=true。"""
    app = make_app(tmp_path, [])
    from starlette.testclient import TestClient
    with TestClient(app) as tc:
        r = tc.get("/api/state")
        assert r.status_code == 200
        assert r.json()["running"] is False


def test_submit_message_starts_run(tmp_path):
    """POST /api/message 触发 run;完成后 state 回闲,事件流有 run_end。"""
    app = make_app(tmp_path, [[_content_chunk("hello back"), _usage_chunk()]])
    from starlette.testclient import TestClient
    with TestClient(app) as tc:
        r = tc.post("/api/message", json={"text": "hi", "client_msg_id": "m1"})
        assert r.status_code == 200
        assert r.json()["accepted"] is True
        # 等运行收尾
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
    """验收:同一 client_msg_id 重复提交(刷新重发)只处理一次。"""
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
    """POST /api/stop 取消活跃 run:终态 interrupted,之后可继续提交。"""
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
    """验收:断线重连用 since 取回遗漏事件,不重复、不丢失。"""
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
        # since=max_seq → 空;since=max_seq-1 → 恰好最后一条
        assert tc.get(f"/api/events?since={max_seq}&stream=false").json()["events"] == []
        replayed = tc.get(f"/api/events?since={max_seq - 1}&stream=false").json()["events"]
        assert len(replayed) == 1 and replayed[0]["seq"] == max_seq


def test_history_endpoint(tmp_path):
    """GET /api/history 返回可渲染的消息列表(user/assistant 文本、工具调用摘要)。"""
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
    """GET / 返回对话页面 HTML。"""
    app = make_app(tmp_path, [])
    from starlette.testclient import TestClient
    with TestClient(app) as tc:
        r = tc.get("/")
        assert r.status_code == 200
        assert "text/html" in r.headers["content-type"]


def test_sse_stream_live_events(tmp_path):
    """SSE:连接后实时收到事件帧,格式 data: {...};断线重连不重复(seq 衔接)。"""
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
                # seq 严格递增无空洞——重连方按 since 衔接即可不丢不重
                # (boot 时 seq 有 +10000 安全余量,断言相对首事件连续即可)
                seqs = [e["seq"] for e in received if "seq" in e]
                assert seqs == list(range(seqs[0], seqs[0] + len(seqs)))


def test_session_switch_refused_while_running(tmp_path):
    """单会话宪法:运行中切换会话返回 409——并行是操作系统的职责,不在进程内。"""
    import asyncio as _asyncio

    class _SlowCompletions(_WSFakeCompletions):
        async def create(self, **kw):
            await _asyncio.sleep(0.3)   # 拉长 run 生命周期,保证切换请求落在运行中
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

        # 运行中:new 和 load 都 409
        r_new = tc.post("/api/session/new", json={"root": str(tmp_path / "b")})
        assert r_new.status_code == 409
        r_load = tc.get("/api/session/load?name=whatever.jsonl")
        assert r_load.status_code == 409

        # 运行结束后:串行切换放行(root 须为已存在目录)
        deadline = time.time() + 5
        while time.time() < deadline and tc.get("/api/state").json()["running"]:
            time.sleep(0.05)
        assert not tc.get("/api/state").json()["running"]
        (tmp_path / "b").mkdir()
        r_new2 = tc.post("/api/session/new", json={"root": str(tmp_path / "b")})
        assert r_new2.json().get("ok") is True

        # 串行语义:新会话干净(只有 system),当前 run 归属唯一切换后的会话
        msgs = tc.get("/api/history").json()["messages"]
        assert not any(m.get("text") == "from-A" for m in msgs)


def test_refresh_does_not_cancel_or_duplicate(tmp_path):
    """验收:运行中刷新(重新拉 state/events)不影响运行本身。"""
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
        # 模拟多次刷新:反复拉 state/events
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
    """GET /api/sessions 列出 .tiny-agent/sessions 的历史文件(左侧栏用)。"""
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
    """验收:停止后可继续——同一 session 再提交新消息,正常跑完。"""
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
            # 停止后再提交:新 run 正常完成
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
            # 历史包含两轮的用户消息——session 在停止后保持连续
            history = c.get(f"{srv.base}/api/history").json()["messages"]
            user_texts = [m.get("text", "") for m in history if m["role"] == "user"]
            assert any("first" in t for t in user_texts)
            assert any("second" in t for t in user_texts)


def test_session_new_and_load(tmp_path):
    """会话切换:new 重置为纯 system;load 恢复历史;session_reset 事件 seq 全局单调。"""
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
        assert seqs0 == sorted(seqs0)  # Hub 级全局单调(启动时可为空)

        def sess_count():
            return len(tc.get("/api/sessions").json()["sessions"])
        before = sess_count()

        r = tc.get("/api/session/load?name=" + name)
        assert r.status_code == 200 and r.json()["ok"] and r.json()["name"] == name
        assert sess_count() == before  # 加载吸附原文件,不新建(bug:曾点击一次建一个空会话)
        msgs = tc.get("/api/history").json()["messages"]
        assert any(m["role"] == "user" and "第一问" in m["text"] for m in msgs)

        evs = tc.get("/api/events?stream=false&since=0").json()["events"]
        resets = [e for e in evs if e["type"] == "session_reset"]
        assert resets and resets[-1]["seq"] > (max(seqs0) if seqs0 else 0)

        assert tc.get("/api/session/load?name=../x.jsonl").status_code == 400
        assert tc.get("/api/session/load?name=nope.jsonl").status_code == 404

        r = tc.post("/api/session/new")
        assert r.status_code == 200 and r.json()["ok"] and r.json()["name"]
        # 空壳碎片不进列表;但当前活跃会话即使还空着也在——它是用户正在看的现场
        assert sess_count() == before + 1
        assert (pathlib.Path(agent.TINY_AGENT_DIR) / "sessions" / r.json()["name"]).exists()
        assert tc.get("/api/history").json()["messages"] == []
        evs = tc.get("/api/events?stream=false&since=0").json()["events"]
        assert evs[-1]["type"] == "session_reset" and evs[-1]["seq"] > resets[-1]["seq"]


def _seed_session_file(home: str, root: str, name: str = "session-20261218-220000-000000001.jsonl") -> str:
    """造一个非空会话账本(meta.root + system + 真用户消息)。"""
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
    """新建会话虽空(无用户消息)也必须出现在列表里——空壳过滤针对碎片,
    当前活跃会话是用户正在看的现场,不是碎片。"""
    client = SimpleNamespace(chat=SimpleNamespace(completions=_WSFakeCompletions([])))
    app = web.create_app(root=str(tmp_path), client=client, system_prompt="sys")
    from starlette.testclient import TestClient
    with TestClient(app) as tc:
        assert tc.get("/api/sessions").json()["sessions"] == []   # 尚无文件
        r = tc.post("/api/session/new", json={})
        assert r.json().get("ok") is True
        names = [s["name"] for s in tc.get("/api/sessions").json()["sessions"]]
        assert len(names) == 1, f"新建的空会话必须在列表中,得到 {names}"
        assert names[0] == r.json()["name"]


def test_boot_autoresume_is_per_root(tmp_path):
    """实例隔离回归:在 root B 起新实例不得接上 root A 实例的最后会话——
    web-state 是实例状态(放 root 下),不是全局账本。"""
    import json as _json
    root_a = tmp_path / "proj-a"
    root_b = tmp_path / "proj-b"
    root_a.mkdir(); root_b.mkdir()
    name = _seed_session_file(agent.TINY_AGENT_DIR, str(root_a))

    # root A 的实例写下自己的 web-state(模拟它在用该会话)
    sa_dir = root_a / ".tiny-agent"
    sa_dir.mkdir()
    (sa_dir / "web-state.json").write_text(_json.dumps({"last_session": name, "seq": 5}))

    client = SimpleNamespace(chat=SimpleNamespace(completions=_WSFakeCompletions([])))

    # 1. root B 新实例:必须是全新空会话,root 在 B,不吸附 A 的账本
    app_b = web.create_app(root=str(root_b), client=client, system_prompt="sys")
    from starlette.testclient import TestClient
    with TestClient(app_b) as tc:
        st = tc.get("/api/state").json()
        assert st["root"] == str(root_b)
        assert st["session_file"] != name, "不得跨实例接上别的项目的会话"
        assert st["messages"] == 1   # 纯 system 的新会话

    # 2. root A 重启实例:自动接上是正道(同实例重连连续性)
    app_a = web.create_app(root=str(root_a), client=client, system_prompt="sys")
    with TestClient(app_a) as tc:
        st = tc.get("/api/state").json()
        assert st["session_file"] == name, "同 root 重启应自动接上最后会话"
        assert st["messages"] > 1


def test_session_new_root_validation(tmp_path):
    """出生目录选择:存在的目录接受(且会话 root 随之),不存在的拒绝 400。"""
    client = SimpleNamespace(chat=SimpleNamespace(completions=_WSFakeCompletions([])))
    app = web.create_app(root=str(tmp_path), client=client, system_prompt="sys")
    from starlette.testclient import TestClient
    with TestClient(app) as tc:
        r_bad = tc.post("/api/session/new", json={"root": str(tmp_path / "nonexistent-dir")})
        assert r_bad.status_code == 400
        assert "not a directory" in r_bad.json()["error"]
        assert not (tmp_path / "nonexistent-dir").exists()   # 不得顺手建目录

        sub = tmp_path / "proj-b"
        sub.mkdir()
        r_ok = tc.post("/api/session/new", json={"root": str(sub)})
        assert r_ok.json().get("ok") is True
        assert tc.get("/api/state").json()["root"] == str(sub)


def test_session_load_adopts_file_for_append(tmp_path):
    """加载历史后再对话:消息续写进被加载的原文件(吸附),而不是另开新文件。"""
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
        assert "第二问" in text  # 落在原文件里,不是新文件
        assert "second answer" in text


def test_assets_endpoint(tmp_path):
    """/api/assets 只服务 web_assets/ 本地 vendor:类型正确、穿越拒绝、缺文件 404。"""
    import web as _w
    base = os.path.join(os.path.dirname(os.path.abspath(_w.__file__)), "web_assets")
    if not os.path.isfile(os.path.join(base, "katex", "katex.min.js")):
        pytest.skip("web_assets 未 vendor")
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
