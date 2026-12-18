"""Web 对话界面:--web 启动,本机单用户。**一个进程一个会话一个循环**——
web 只是当前循环的视图;跨会话并行由操作系统承担(再开一个实例),
不在本进程内做并发路由。

- POST /api/message {text, client_msg_id} 提交;运行中自动转为插话;
  client_msg_id 幂等——刷新/断线重发不重复处理。
- POST /api/stop 取消活跃 run。
- GET  /api/events?since=N SSE 实时事件流;加 stream=false 返回 JSON backlog。
- GET  /api/state 运行状态(刷新后恢复 UI)。
- GET  /api/history 当前会话消息(渲染用)。
- GET  /api/sessions 会话拾取列表(纯磁盘扫描);切换是串行 load,
  运行中拒绝(409)——先看别处请开另一个实例。

事件流就是 core 的结构化事件;io.write 的状态/警告行桥接为 log 事件,
Web UI 不需要终端。
"""
import asyncio
import json
import os
import re
import time

import agent


class Hub:
    """事件缓冲区 + 直播分发:backlog 供重连补发,queue 供 SSE 实时推送。"""

    def __init__(self, maxlen=2000, seq0=0):
        self.events: list = []
        self.maxlen = maxlen
        self.queues: list[asyncio.Queue] = []
        self._seq = seq0
        self.persist = None  # fn(seq):seq 游标落盘回调(松耦合:重启后浏览器断点仍有效)

    def __call__(self, evt: dict) -> None:
        # Hub 级全局单调 seq:Run.emit 的 seq 是 run 内从 1 重计的,而前端把 seq 当
        # 全局游标(localStorage + since 断点),跨 run 会漏 backlog。这里统一覆盖。
        evt = dict(evt)
        self._seq += 1
        evt["seq"] = self._seq
        self.events.append(evt)
        if len(self.events) > self.maxlen:
            del self.events[: len(self.events) - self.maxlen]
        for q in list(self.queues):
            q.put_nowait(evt)
        if self.persist and self._seq % 200 == 0:
            self.persist(self._seq)

    def since(self, seq: int) -> list:
        return [e for e in self.events if e.get("seq", 0) > seq]

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        self.queues.append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        if q in self.queues:
            self.queues.remove(q)


class WebIO(agent.IO):
    """Web 场景的 IO:状态行桥接为 log 事件进事件流;插话走队列。"""

    # agent.py 每步 LLM 后打印的 ctx 明细行(时间戳/token/占比)——与 usage footer
    # 信息重复,web 端不再进折叠块;CLI 不受影响。占比信息由 usage 事件的
    # ctx_budget 在前端 footer 里呈现。
    _CTX_LINE_RE = re.compile(r"\[\d{2}:\d{2}:\d{2} ctx:")

    def __init__(self, session: agent.Session):
        super().__init__()
        self.session = session

    def write(self, text: str = "", style: str = "") -> None:
        run = self.session.run
        if run is not None and text and not self._CTX_LINE_RE.search(text):
            run.emit("log", text=text, style=style or "")

    def delta(self, text: str, kind: str = "content") -> None:
        pass  # 文本增量已由 core 的 text_delta/reasoning_delta 事件覆盖

    def add_steer(self, text: str) -> None:
        self.session.add_steer(text)  # 插话归属会话,防止跨会话诈尸

    def pending_steers(self) -> int:
        return self.session.pending_steers()

    def take_steers(self) -> list:
        return self.session.take_steers()

    # Web 端无终端输入;取消由 /api/stop 直接 cancel task
    async def read_input(self) -> str:
        return "/exit"


def _display_messages(messages: list, root: str = '',
                      usages: dict | None = None, run_usages: dict | None = None) -> list:
    """渲染用消息摘要:role + 文本 + 图片数 + 工具调用名。

    usages(单步)/run_usages(轮级汇总)按 msg_index 挂到对应消息,前端渲染 footer。"""
    out = []
    for idx, m in enumerate(messages):
        role = m.get("role")
        if role == "system":
            continue
        content = m.get("content")
        text, images = "", 0
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            text, images, _ = agent._parse_content_parts(content)
        item = {"role": role, "text": text}
        if images:
            item["images"] = images
            # 缩略图渲染需要引用路径;内联 data URL(旧日志)不重复编码传输
            paths = []
            if isinstance(content, list):
                for p in content:
                    if isinstance(p, dict) and p.get("type") == "image_ref":
                        ref = (p.get("image_ref") or {}).get("path")
                        if ref:
                            try:
                                paths.append(os.path.relpath(ref, root))
                            except ValueError:
                                pass
            if paths:
                item["image_paths"] = paths
        tcs = m.get("tool_calls") or []
        if tcs:
            item["tool_calls"] = [(tc.get("function") or {}).get("name", "?") for tc in tcs]
        rc = m.get("reasoning_content")
        if rc:
            item["reasoning_content"] = rc  # 思考块历史回放
        if usages and idx in usages:
            item["usage"] = {k: v for k, v in usages[idx].items() if k not in ("type", "msg_index")}
        if run_usages and idx in run_usages:
            item["run_usage"] = {k: v for k, v in run_usages[idx].items() if k not in ("type", "msg_index")}
        if role == "tool":
            item["text"] = (content if isinstance(content, str) else "[structured]")[:500]
        out.append(item)
    return out


def create_app(root: str, client=None, system_prompt: str | None = None,
               session: agent.Session | None = None):
    from starlette.applications import Starlette
    from starlette.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
    from starlette.routing import Route

    root = os.path.abspath(root)
    # ── 松耦合状态:<root>/.tiny-agent/web-state.json 记 seq 游标 + 最后活跃会话;
    #    浏览器关闭/服务器重启后重开页面自动接上(浏览器只是观看窗口,run 在服务器)。
    #    这是实例状态不是全局账本:放 root 下,不同目录的实例天然隔离——
    #    放全局家会导致在别的目录起新实例时接上别的项目的会话,且多实例互写游标 ──
    state_path = os.path.join(root, ".tiny-agent", "web-state.json")

    def _load_state() -> dict:
        try:
            with open(state_path, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    def _save_state(**kw) -> None:
        st = _load_state()
        st.update(kw)
        try:
            os.makedirs(os.path.dirname(state_path), exist_ok=True)
            with open(state_path, "w", encoding="utf-8") as f:
                json.dump(st, f)
        except OSError:
            pass

    _wstate = _load_state()
    if session is None:
        _last = _wstate.get("last_session") or ""
        if _last.endswith(".jsonl") and "/" not in _last and "\\" not in _last:
            _p = os.path.join(agent.TINY_AGENT_DIR, "sessions", _last)
            if os.path.isfile(_p):
                try:
                    _meta, _msgs = agent.SessionLogger.load(_p)
                    if _msgs and (_msgs[0] or {}).get("role") == "system":
                        logger = agent.SessionLogger(agent.TINY_AGENT_DIR, enabled=True)
                        session = agent.Session(root=(_meta.get("root") or root) if isinstance(_meta, dict) else root,
                                                logger=logger)
                        session.messages = list(_msgs)
                        logger.path = _p  # 吸附原文件续写(与 /api/session/load 同语义)
                        session.restore_usage_from_file(_p)
                except (OSError, ValueError):
                    session = None
    if session is None:
        logger = agent.SessionLogger(agent.TINY_AGENT_DIR, enabled=True)
        session = agent.Session(root=root, logger=logger)
        session.messages = [{"role": "system", "content": system_prompt or agent._system_prompt(root)}]
        # 不在启动时 logger.start:重启/空转不再产空壳文件,首条消息时才落盘(api_message 惰性启动)
    hub = Hub(maxlen=2000, seq0=int(_wstate.get("seq", 0)) + 10000)
    hub.persist = lambda seq: _save_state(seq=seq)
    state = {
        "session": session,   # 当前唯一会话;切换 = 整体替换(串行,运行中由 API 层 409 拒绝)
        "io": WebIO(session),
        "task": None,         # 当前 run 的 asyncio.Task
        "seen_ids": {},       # client_msg_id → True;幂等去重,上限裁断
    }
    session.subscribers.append(hub)

    def _busy() -> bool:
        task = state["task"]
        return task is not None and not task.done()

    def _swap_session(messages: list, adopt_path: str | None = None,
                      root_override: str | None = None) -> agent.Session:
        """串行切换会话:新建(或吸附 adopt_path)并整体替换当前会话。
        调用方须保证无活跃 run——旧会话若有残留 run,其事件会混进新会话视图。"""
        logger = agent.SessionLogger(agent.TINY_AGENT_DIR, enabled=True)
        ns = agent.Session(root=root_override or root, logger=logger)
        ns.messages = list(messages)
        if adopt_path:
            logger.path = adopt_path
            ns.restore_usage_from_file(adopt_path)  # 加载历史会话:轮级累计+末步快照从文件恢复
        else:
            sys0 = (messages[0].get("content") if messages else "") or agent._system_prompt(ns.root)
            logger.start(sys0, root=ns.root)
        state["session"] = ns
        state["io"] = WebIO(ns)
        ns.subscribers.append(hub)
        _save_state(last_session=os.path.basename(logger.path) if logger.path else None, seq=hub._seq)
        hub({"type": "session_reset"})
        return ns

    async def home(request):
        return HTMLResponse(_INDEX_HTML)

    async def api_state(request):
        s = state["session"]
        running = _busy()
        return JSONResponse({
            "running": running,
            "messages": len(s.messages),
            "root": s.root,
            "status": dict(s.status),
            "ctx_budget": getattr(s, "ctx_budget", 0),
            "last_run": getattr(s, "last_run", None),
            "session_file": os.path.basename(s.logger.path) if s.logger and s.logger.path else None,
            "run_ts": s.run.t0 if s.run is not None else None,
        })

    async def api_message(request):
        try:
            payload = await request.json()
        except json.JSONDecodeError:
            return JSONResponse({"error": "invalid json"}, status_code=400)
        text = (payload.get("text") or "").strip()
        msg_id = payload.get("client_msg_id")
        cur = state["session"]
        if not text:
            return JSONResponse({"error": "empty text"}, status_code=400)
        if msg_id and msg_id in state["seen_ids"]:
            return JSONResponse({"accepted": False, "duplicate": True})
        if msg_id:
            state["seen_ids"][msg_id] = True
            if len(state["seen_ids"]) > 1000:
                for k in list(state["seen_ids"])[:500]:
                    state["seen_ids"].pop(k, None)
        attachments = payload.get("attachments") or []
        if attachments:
            # 附加进文本:_build_user_message 的既有管线会提取图片路径、
            # 内容寻址存进 attachments 并生成 image_ref;非图片作路径引用
            # 用绝对路径:extract_image_paths 要 os.path.exists 核实;
            # 相对路径相对的是进程 cwd 不是项目 root,会静默漏图
            text = text + "\n" + "\n".join(
                os.path.join(cur.root, str(p)) if not os.path.isabs(str(p)) else str(p)
                for p in attachments)
        if _busy():
            # 运行中:注入为插话,与 CLI 语义一致;不打断当前工具批次
            state["io"].add_steer(text)
            return JSONResponse({"accepted": True, "steered": True})

        logger = cur.logger
        if logger is not None and logger.path is None:
            logger.start(cur.messages[0]["content"], root=cur.root)  # 惰性落盘:首条消息才建文件

        async def _run():
            try:
                await agent.run_turn(client, None, text, io=state["io"], session=cur)
            except asyncio.CancelledError:
                pass  # run_end(interrupted) 已由 run_turn 收尾发出
            except Exception as e:  # noqa: BLE001 —— 收尾异常不能让 task 静默消失
                if cur.run:
                    cur.run.emit("log", text=f"[run error: {type(e).__name__}: {e}]", style="err")
            finally:
                state["task"] = None

        state["task"] = asyncio.ensure_future(_run())
        return JSONResponse({"accepted": True})

    async def api_stop(request):
        if not _busy():
            return JSONResponse({"stopped": False, "reason": "no active run"})
        state["task"].cancel()
        return JSONResponse({"stopped": True})

    async def api_events(request):
        since = int(request.query_params.get("since", "0"))
        if request.query_params.get("stream") == "false":
            return JSONResponse({"events": hub.since(since)})

        async def gen():
            # 先发 backlog,再实时推送;重连用 since 衔接,不重复不丢
            for evt in hub.since(since):
                yield f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"
            q = hub.subscribe()
            try:
                while True:
                    try:
                        evt = await asyncio.wait_for(q.get(), timeout=15)
                        yield f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keep-alive\n\n"
            finally:
                hub.unsubscribe(q)

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    async def api_history(request):
        s = state["session"]
        # usage(单步)/run_usage(轮级)从 session 文件读,按 msg_index 挂回消息
        if s.logger.path:
            usages, run_usages = agent.SessionLogger.load_usages(s.logger.path)
        else:
            usages, run_usages = {}, {}
        return JSONResponse({"messages": _display_messages(s.messages, s.root, usages, run_usages)})

    async def api_session_new(request):
        """新会话:重置为纯 system;body.root 指定工作目录(缺省=server root)。
        运行中拒绝——并行是操作系统的职责:再开一个实例。"""
        try:
            payload = await request.json()
        except json.JSONDecodeError:
            payload = {}
        if _busy():
            return JSONResponse({"error": "run active — stop it first, or open another instance for parallel work"},
                                status_code=409)
        new_root = (os.path.abspath(os.path.expanduser(payload["root"]))
                    if payload.get("root") else root)
        if not os.path.isdir(new_root):
            return JSONResponse({"error": f"not a directory: {new_root}"}, status_code=400)
        ns = _swap_session([{"role": "system", "content": agent._system_prompt(new_root)}],
                           root_override=new_root)
        name = os.path.basename(ns.logger.path) if ns.logger.path else None
        return JSONResponse({"ok": True, "name": name})

    async def api_session_load(request):
        """加载历史会话:SessionLogger.load 恢复消息列表;仅接受 sessions 目录下的 .jsonl 文件名。
        运行中拒绝(409)——切换是串行替换,不是观看窗口移动。"""
        if _busy():
            return JSONResponse({"error": "run active — stop it first, or open another instance for parallel work"},
                                status_code=409)
        name = request.query_params.get("name", "")
        if not name.endswith(".jsonl") or "/" in name or "\\" in name or name.startswith("."):
            return JSONResponse({"error": "bad session name"}, status_code=400)
        path = os.path.join(agent.TINY_AGENT_DIR, "sessions", name)
        if not os.path.isfile(path):
            return JSONResponse({"error": "not found"}, status_code=404)
        try:
            _meta, msgs = agent.SessionLogger.load(path)
        except (OSError, ValueError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        if not msgs or (msgs[0] or {}).get("role") != "system":
            msgs = [{"role": "system", "content": agent._system_prompt()}] + list(msgs)
        ns = _swap_session(msgs, adopt_path=path)
        if isinstance(_meta, dict) and _meta.get("root"):
            ns.root = os.path.abspath(_meta["root"])  # 会话自带工作目录,恢复之
        return JSONResponse({"ok": True, "messages": len(ns.messages), "name": name})

    async def api_sessions(request):
        directory = os.path.join(agent.TINY_AGENT_DIR, "sessions")
        cur_name = None
        if state["session"].logger and state["session"].logger.path:
            cur_name = os.path.basename(state["session"].logger.path)
        items = []
        if os.path.isdir(directory):
            for name in sorted(os.listdir(directory), reverse=True):
                if not name.endswith(".jsonl"):
                    continue
                p = os.path.join(directory, name)
                if agent.SessionLogger._scan(p)[1] == "empty" and name != cur_name:
                    continue  # 空壳碎片不进列表;当前活跃会话不是碎片——哪怕还空着也是用户正在看的现场
                try:  # meta.root 供拾取提示(会话各带工作目录)
                    with open(p, encoding="utf-8") as f:
                        m = json.loads(f.readline())
                    sroot = m.get("root") or None
                except Exception:
                    sroot = None
                items.append({
                    "path": p,
                    "name": name,
                    "preview": agent.SessionLogger.preview(p, max_len=48),
                    "root": sroot,
                })
        return JSONResponse({"sessions": items[:50]})

    async def api_upload(request):
        """base64 上传(粘图/拖放):存进 attachments(内容寻址),返回 root 相对路径。

        上限 10MB;坏 base64 拒绝。免 multipart 依赖——本机单用户,
        base64 的 33% 膨胀无关紧要。
        """
        import base64
        import binascii
        try:
            payload = await request.json()
        except json.JSONDecodeError:
            return JSONResponse({"error": "invalid json"}, status_code=400)
        name = os.path.basename(payload.get("name") or "upload.bin")
        try:
            data = base64.b64decode(payload.get("data_base64") or "", validate=True)
        except (binascii.Error, ValueError):
            return JSONResponse({"error": "invalid base64"}, status_code=400)
        if not data:
            return JSONResponse({"error": "empty file"}, status_code=400)
        if len(data) > 10 * 1024 * 1024:
            return JSONResponse({"error": "file too large (10MB limit)"}, status_code=400)
        import hashlib
        sha = hashlib.sha256(data).hexdigest()[:16]
        base = state["session"].root
        directory = os.path.join(base, ".tiny-agent", "attachments")
        os.makedirs(directory, exist_ok=True)
        dest = os.path.join(directory, f"{sha}-{name}")
        if not os.path.isfile(dest):
            tmp = dest + ".tmp"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, dest)
        import mimetypes
        mime, _ = mimetypes.guess_type(name)
        return JSONResponse({
            "path": os.path.relpath(dest, base),
            "mime": mime or "application/octet-stream",
            "size": len(data),
        })

    def _resolve_in_root(rel: str, base: str | None = None):
        """把 base 相对路径解析为绝对路径;越出 base 返回 None。base 缺省=server root。"""
        base = os.path.realpath(base or root)
        full = os.path.realpath(os.path.join(base, rel))
        if full != base and not full.startswith(base + os.sep):
            return None
        return full

    async def api_file(request):
        """服务 root 内文件(预览/下载);路径穿越拒绝。"""
        from starlette.responses import FileResponse
        rel = request.query_params.get("path", "")
        if not rel or os.path.isabs(rel):
            return JSONResponse({"error": "invalid path"}, status_code=400)
        full = _resolve_in_root(rel, state["session"].root)
        if full is None or not os.path.isfile(full):
            return JSONResponse({"error": "not found"}, status_code=404)
        import mimetypes
        mime, _ = mimetypes.guess_type(full)
        return FileResponse(full, media_type=mime or "application/octet-stream")

    async def api_deliverables(request):
        import deliverables as dv
        return JSONResponse({"deliverables": dv.list_deliverables(root)})

    async def api_deliverable_file(request):
        """下载交付物快照:ref 是 index 里的 store 相对路径;附件名用原文件名。"""
        from starlette.responses import FileResponse
        rel = request.query_params.get("ref", "")
        if not rel or os.path.isabs(rel):
            return JSONResponse({"error": "invalid ref"}, status_code=400)
        full = _resolve_in_root(rel)
        if full is None or not os.path.isfile(full):
            return JSONResponse({"error": "not found"}, status_code=404)
        # blob 文件名是 <sha>-<原名>;下载名剥掉 sha 前缀
        base = os.path.basename(full)
        download_name = base[17:] if len(base) > 17 and base[16] == "-" else base
        import mimetypes
        mime, _ = mimetypes.guess_type(download_name)
        return FileResponse(full, media_type=mime or "application/octet-stream",
                            filename=download_name)


    _ASSET_TYPES = {".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css",
                    ".woff2": "font/woff2", ".woff": "font/woff", ".ttf": "font/ttf",
                    ".json": "application/json", ".md": "text/plain; charset=utf-8"}

    async def api_asset(request):
        """本地 vendor 资产(仅 web_assets/ 目录,防路径穿越);前端检测到 $/mermaid 才动态加载。"""
        rel = request.path_params.get("path", "")
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web_assets")
        full = os.path.abspath(os.path.normpath(os.path.join(base, rel)))
        if full != base and not full.startswith(base + os.sep):
            return JSONResponse({"error": "forbidden"}, status_code=403)
        if not os.path.isfile(full):
            return JSONResponse({"error": "not found"}, status_code=404)
        ext = os.path.splitext(full)[1].lower()
        return FileResponse(full, media_type=_ASSET_TYPES.get(ext, "application/octet-stream"))

    routes = [
        Route("/", home),
        Route("/api/state", api_state),
        Route("/api/message", api_message, methods=["POST"]),
        Route("/api/stop", api_stop, methods=["POST"]),
        Route("/api/events", api_events),
        Route("/api/history", api_history),
        Route("/api/sessions", api_sessions),
        Route("/api/session/new", api_session_new, methods=["POST"]),
        Route("/api/session/load", api_session_load),
        Route("/api/assets/{path:path}", api_asset),
        Route("/api/upload", api_upload, methods=["POST"]),
        Route("/api/file", api_file),
        Route("/api/deliverables", api_deliverables),
        Route("/api/deliverable/file", api_deliverable_file),
    ]
    return Starlette(routes=routes)



_INDEX_HTML = r"""<!DOCTYPE html>
<html lang="zh" data-theme="light">
<head>
<meta charset="utf-8">
<title>tiny-agent</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  /* ── design tokens: light/dark/midnight themes ── */
  :root, html[data-theme="light"] {
    --bg: #f8fafc; --surface: #ffffff; --surface-hover: #f1f5f9;
    --border: #e2e8f0; --text: #0f172a; --dim: #64748b;
    --accent: #3b82f6; --accent-dim: #2563eb;
    --userbg: #eff6ff; --codebg: #f6f8fa; --radius: 14px;
    --shadow: rgba(0, 0, 0, 0.06);
  }
  html[data-theme="dark"] {
    --bg: #0f172a; --surface: #1e293b; --surface-hover: #334155;
    --border: #334155; --text: #e2e8f0; --dim: #94a3b8;
    --accent: #60a5fa; --accent-dim: #3b82f6;
    --userbg: rgba(96, 165, 250, 0.14); --codebg: #0b1220; --radius: 14px;
    --shadow: rgba(0, 0, 0, 0.3);
  }
  html[data-theme="midnight"] {
    --bg: #1a1a1a; --surface: #222222; --surface-hover: #2a2a2a;
    --border: #333333; --text: #ededed; --dim: #9ca3af;
    --accent: #3b82f6; --accent-dim: #1d4ed8;
    --userbg: rgba(59, 130, 246, 0.16); --codebg: #111111; --radius: 14px;
    --shadow: rgba(0, 0, 0, 0.5);
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; }
  body { margin: 0; font: 14px/1.6 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
         background: var(--bg); color: var(--text); overflow: hidden; }
  ::-webkit-scrollbar { width: 8px; height: 8px; }
  ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 4px; }
  ::-webkit-scrollbar-track { background: transparent; }

  #app { display: flex; height: 100vh; }

  /* ── 左侧栏:固定展开,可折叠(localStorage),窄屏浮层 ── */
  #sidebar { width: 248px; flex-shrink: 0; display: flex; flex-direction: column;
             background: var(--surface); border-right: 1px solid var(--border);
             transition: width .18s ease, opacity .18s ease; overflow: hidden; }
  #app.side-collapsed #sidebar { width: 0; opacity: 0; border-right: none; }
  #sidehead { padding: 12px 12px 8px; }
  #newchat { width: 100%; padding: 8px 12px; border: 1px solid var(--border); border-radius: 10px;
             background: transparent; color: var(--text); font: inherit; cursor: pointer; text-align: left; }
  #newchat:hover { background: var(--surface-hover); border-color: var(--accent); }
  #sesslist { flex: 1; overflow-y: auto; padding: 4px 8px 12px; }
  #sesslist .sess { padding: 7px 10px; border-radius: 8px; font-size: 13px; color: var(--text);
                    white-space: nowrap; overflow: hidden; text-overflow: ellipsis; cursor: pointer; margin: 1px 0; }
  #sesslist .sess:hover { background: var(--surface-hover); }
  #sesslist .sess.active { background: var(--surface-hover); font-weight: 600; }
  #sesslist .empty { color: var(--dim); font-size: 12px; padding: 8px 10px; }
  /* ── New chat 目录选择:会话出生即绑定 root,出生时在此选定 ── */
  #ncpanel { display: none; margin-top: 8px; border: 1px solid var(--border); border-radius: 10px;
             padding: 6px; background: var(--surface); }
  #ncpanel.open { display: block; }
  #ncdirs .ncdir { padding: 6px 8px; border-radius: 7px; font-size: 12px; cursor: pointer;
                   white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: var(--text);
                   font-family: ui-monospace, Menlo, Consolas, monospace; }
  #ncdirs .ncdir:hover { background: var(--surface-hover); color: var(--accent); }
  #ncdirs .nchint { color: var(--dim); font-size: 11px; padding: 4px 8px 2px; font-family: inherit; }
  #ncrow { display: flex; gap: 4px; margin-top: 5px; padding-top: 5px; border-top: 1px solid var(--border); }
  #ncinput { flex: 1; min-width: 0; border: 1px solid var(--border); border-radius: 7px; background: transparent;
             color: var(--text); font: 12px ui-monospace, Menlo, Consolas, monospace; padding: 5px 7px; outline: none; }
  #ncinput:focus { border-color: var(--accent); }
  #ncgo { border: none; background: var(--accent); color: #fff; border-radius: 7px; width: 26px; cursor: pointer; }
  #ncerr { color: #dc2626; font-size: 11px; padding: 2px 4px 0; display: none; }

  /* ── 主列 ── */
  #main { flex: 1; min-width: 0; display: flex; flex-direction: column; }
  #topbar { display: flex; align-items: center; gap: 8px; padding: 10px 14px; flex-shrink: 0; }
  #topbar .brand { font-weight: 600; font-size: 14px; }
  /* root 徽章:会话绑定的工作目录常显——防"以为在改 A 实际在 B"的肉眼护栏 */
  #rootbadge { color: var(--dim); font: 12px ui-monospace, Menlo, Consolas, monospace;
               max-width: 320px; white-space: nowrap; overflow: hidden; cursor: default; }
  #topbar .spacer { flex: 1; }
  .iconbtn { border: none; background: transparent; color: var(--dim); cursor: pointer;
             font-size: 16px; padding: 4px 8px; border-radius: 8px; line-height: 1; }
  .iconbtn:hover { background: var(--surface-hover); color: var(--text); }

  #chatscroll { flex: 1; overflow-y: auto; }
  #chat { max-width: 820px; width: 100%; margin: 0 auto; padding: 8px 16px 16px; }

  /* ── 消息 ── */
  .row-user { display: flex; justify-content: flex-end; margin: 10px 0; }
  .bubble { background: var(--userbg); border-radius: var(--radius); padding: 8px 13px;
            max-width: 78%; white-space: pre-wrap; word-break: break-word; }
  .bubble .thumbs { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }
  /* 缩略图双向封顶:只限高的话横条截图会按比例放大宽度冲出视口 */
  .bubble .thumbs img { max-width: 100%; max-height: 96px; width: auto; height: auto; border-radius: 8px; cursor: zoom-in; display: block; }
  .msg-assistant { margin: 12px 0 4px; }
  .msg-assistant .md { word-break: break-word; overflow-wrap: anywhere; }
  .md img { max-width: 100%; max-height: 320px; border-radius: 8px; }
  .md p { margin: 0 0 10px; }
  .md p:last-child { margin-bottom: 0; }
  .md h1, .md h2, .md h3, .md h4 { margin: 14px 0 8px; line-height: 1.35; }
  .md h1 { font-size: 1.35em; } .md h2 { font-size: 1.22em; } .md h3 { font-size: 1.1em; } .md h4 { font-size: 1em; }
  .md ul, .md ol { margin: 0 0 10px; padding-left: 1.5em; }
  .md li { margin: 3px 0; }
  .md blockquote { margin: 8px 0; padding: 2px 12px; border-left: 3px solid var(--accent); color: var(--dim); }
  .md hr { border: none; border-top: 1px solid var(--border); margin: 12px 0; }
  .md a { color: var(--accent); }
  .md pre.code { background: var(--codebg); border: 1px solid var(--border); border-radius: 8px;
                 padding: 10px 12px; overflow-x: auto; margin: 8px 0; }
  .md pre.code code { font: 12.5px/1.5 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
                      white-space: pre; }
  .md code.ic { background: var(--codebg); border: 1px solid var(--border); border-radius: 5px;
                padding: 1px 5px; font: 12.5px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
  .md table { border-collapse: collapse; margin: 8px 0; font-size: 13px; width: 100%; }
  .md th, .md td { border: 1px solid var(--border); padding: 4px 9px; text-align: left; }
  .md th { background: var(--surface-hover); }
  .dimline { color: var(--dim); font-size: 12px; font-family: ui-monospace, Menlo, Consolas, monospace;
             margin: 3px 0; white-space: pre-wrap; word-break: break-word; }
  .mfoot { color: var(--dim); font-size: 12px; font-family: ui-monospace, Menlo, Consolas, monospace;
           margin: 6px 0 2px; user-select: none; }
  .mfoot .model { color: var(--accent); font-weight: 600; }

  /* ── 执行过程折叠块(DeepSeek 思考块交互) ── */
  .proc { margin: 10px 0; border: 1px solid var(--border); border-radius: 10px;
          background: var(--surface); overflow: hidden; }
  .proc-head { display: flex; align-items: center; gap: 8px; padding: 7px 12px;
               font-size: 12.5px; color: var(--dim); cursor: pointer; user-select: none; }
  .proc-head .chev { font-size: 10px; transition: transform .15s; width: 10px; }
  .proc.open .chev { transform: rotate(90deg); }
  .proc-head .spinner { display: none; width: 12px; height: 12px; flex-shrink: 0;
                        border: 2px solid var(--border); border-top-color: var(--accent);
                        border-radius: 50%; animation: spin .8s linear infinite; }
  .proc.run .spinner { display: block; }
  .proc.run .chev { display: none; }
  .proc-body { display: none; padding: 2px 12px 8px; }
  .proc.open .proc-body { display: block; }
  .proc-body .dimline { margin: 2px 0; }
  /* 思考块变体:reasoning 流式暗字,内部限高滚动贴尾 */
  .proc.think .proc-body { color: var(--dim); font-style: italic; max-height: 160px; overflow-y: auto; }
  .proc.think .proc-head { font-style: italic; }
  @keyframes spin { to { transform: rotate(360deg); } }
  .md .mmd { margin: 8px 0; overflow-x: auto; }
  .md .mmd svg { max-width: 100%; }

  /* ── 底部:状态 + 待发附件 + composer ── */
  #composershell { flex-shrink: 0; padding: 0 16px 14px; }
  #composerwrap { max-width: 820px; margin: 0 auto; width: 100%; }
  #status { font-size: 12px; color: var(--dim); min-height: 18px; padding: 0 4px 4px; }
  #pending { display: flex; gap: 6px; flex-wrap: wrap; padding: 0 4px 6px; }
  #pending:empty { display: none; }
  .chip { border: 1px solid var(--border); border-radius: 8px; padding: 3px 8px; font-size: 12px;
          background: var(--surface); display: inline-flex; align-items: center; gap: 6px; }
  .chip img { height: 26px; border-radius: 4px; }
  .chip .x { cursor: pointer; color: #c00; padding: 0 2px; }
  #composer { display: flex; align-items: flex-end; gap: 8px; background: var(--surface);
              border: 1px solid var(--border); border-radius: 16px; padding: 8px 10px;
              box-shadow: 0 1px 4px var(--shadow); }
  #composer:focus-within { border-color: var(--accent); }
  #input { flex: 1; border: none; outline: none; resize: none; background: transparent;
           color: var(--text); font: inherit; line-height: 1.5; max-height: 180px; padding: 4px 2px; }
  #send { border: none; background: var(--accent); color: #fff; width: 34px; height: 34px;
          border-radius: 10px; cursor: pointer; font-size: 15px; flex-shrink: 0; }
  #send:hover { background: var(--accent-dim); }
  #stop { display: none; border: 1px solid #dc2626; background: #dc2626; color: #fff;
          width: 34px; height: 34px; border-radius: 10px; cursor: pointer; font-size: 13px; flex-shrink: 0; }
  #stop:hover { background: #b91c1c; }
  /* ctx 圆环:输入框旁常驻水位仪表(Devin 式);数值细节 hover 看,footer 管每轮账单 */
  #ctxring { position: relative; width: 18px; height: 18px; margin: 0 2px; flex: none; align-self: center; opacity: .85; }
  #ctxring:hover { opacity: 1; }
  #ctxring svg { width: 100%; height: 100%; transform: rotate(-90deg); display: block; }
  #ctxring circle { fill: none; stroke-width: 3.6; }
  #ctxring .bg { stroke: var(--border); }
  #ctxring .fg { stroke: var(--accent); transition: stroke-dasharray .4s, stroke .3s; }
  #ctxring.warn .fg { stroke: #d99a3d; }
  #ctxring.crit .fg { stroke: #d9584a; opacity: 1; }
  .ctstip { display: none; position: absolute; bottom: 30px; right: -8px; background: var(--surface);
            border: 1px solid var(--border); border-radius: 10px; padding: 8px 12px; font-size: 12px;
            color: var(--text); box-shadow: 0 4px 16px var(--shadow); white-space: nowrap; z-index: 40; text-align: left; }
  #ctxring:hover .ctstip { display: block; }
  .ctstip .cold { color: #d99a3d; margin-top: 3px; }

  /* ── lightbox / 拖放遮罩 ── */
  #lightbox { display: none; position: fixed; inset: 0; background: rgba(0,0,0,.78); z-index: 50;
              cursor: zoom-out; align-items: center; justify-content: center; }
  #lightbox.open { display: flex; }
  #lightbox img { max-width: 92vw; max-height: 92vh; border-radius: 6px; }
  #dropmask { display: none; position: fixed; inset: 0; background: rgba(59,130,246,.14); z-index: 40;
              text-align: center; padding-top: 42vh; font-size: 20px; color: var(--text); }

  @media (max-width: 720px) {
    #sidebar { position: fixed; z-index: 30; left: 0; top: 0; bottom: 0; box-shadow: 0 4px 30px var(--shadow); }
    #app.side-collapsed #sidebar { width: 0; }
  }
</style>
</head>
<body>
<div id="app">
  <aside id="sidebar">
    <div id="sidehead"><button id="newchat" title="New session">＋ New chat</button>
      <div id="ncpanel">
        <div id="ncdirs"></div>
        <div id="ncrow"><input id="ncinput" placeholder="or type a path…" spellcheck="false"><button id="ncgo" title="Create">→</button></div>
        <div id="ncerr"></div>
      </div>
    </div>
    <div id="sesslist"><div class="empty">(no sessions)</div></div>
  </aside>
  <main id="main">
    <header id="topbar">
      <button id="toggleside" class="iconbtn" title="Toggle sidebar">☰</button>
      <span class="brand">tiny-agent</span>
      <span id="rootbadge" title=""></span>
      <span class="spacer"></span>
      <button id="themebtn" class="iconbtn" title="Switch theme">🌓</button>
    </header>
    <div id="chatscroll"><div id="chat"></div></div>
    <div id="composershell"><div id="composerwrap">
      <div id="status"></div>
      <div id="pending"></div>
      <div id="composer">
        <textarea id="input" rows="1" placeholder="Message… (Enter to send; Shift+Enter for newline; paste or drop images/files)"></textarea>
        <div id="ctxring"><svg viewBox="0 0 36 36"><circle class="bg" cx="18" cy="18" r="15.9" pathLength="100"/><circle class="fg" cx="18" cy="18" r="15.9" pathLength="100" stroke-dasharray="0 100"/></svg><div id="ctstip" class="ctstip"></div></div>
        <button id="send" title="Send">➤</button>
        <button id="stop" title="Stop">■</button>
      </div>
    </div></div>
  </main>
</div>
<div id="lightbox"><img alt=""></div>
<div id="dropmask">Drop to upload</div>
<script>
"use strict";
const chat = document.getElementById('chat');
const chatscroll = document.getElementById('chatscroll');
const input = document.getElementById('input');
const sendBtn = document.getElementById('send');
const stopBtn = document.getElementById('stop');
const statusEl = document.getElementById('status');
const pendingEl = document.getElementById('pending');
const sessList = document.getElementById('sesslist');
const app = document.getElementById('app');
const lightbox = document.getElementById('lightbox');
let lastSeq = parseInt(localStorage.getItem('tiny-agent-last-seq') || '0');
let currentAssistant = null;   // {md, buf, timer}
let lastRunWrap = null;        // 本轮最后一个正文消息块:run_end 的轮级 footer 挂这里
let pendingAttachments = [];   // {path, name, mime}
let runTimer = null;
let runActive = false;         // 本页视角的运行态(驱动单按钮状态机:有文字=发送,无文字+运行=停止)
function updateActionButtons() {
  const hasText = input.value.trim().length > 0;
  sendBtn.style.display = (hasText || !runActive) ? 'inline-block' : 'none';
  stopBtn.style.display = (!hasText && runActive) ? 'inline-block' : 'none';
}
let activeSession = null;      // 当前加载的 session 文件名(列表高亮用)

function esc(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}
let stickBottom = true;   // 吸底守卫:用户向上滚离底部就停止自动吸底,滚回底部附近恢复
chatscroll.addEventListener('scroll', () => {
  stickBottom = chatscroll.scrollHeight - chatscroll.scrollTop - chatscroll.clientHeight < 120;
});
function scrollDown(force) {
  if (!force && !stickBottom) return;   // 强拽会掩盖用户正在看的内容(流式期间滚不上去的元凶)
  chatscroll.scrollTop = chatscroll.scrollHeight;
}

/* ── 轻量 Markdown 渲染器:escape-first;覆盖 fenced code/行内码/标题/列表/引用/
      表格/hr/链接(仅 http(s) 与根相对)/粗体/斜体;单换行→<br>。
      流式、run_end 终渲染、历史渲染三处共用,保证一致;不可识别的行原样进段落。 ── */
function renderMD(src) {
  if (!src) return '';
  let t = esc(src);
  const stash = [];
  const keep = h => { stash.push(h); return '\u0000' + (stash.length - 1) + '\u0000'; };
  t = t.replace(/```[^\S\n]*([^\n`]*)\n?([\s\S]*?)(?:```|$)/g, (m, lang, code) =>
    keep('<pre class="code"><code>' + code.replace(/\n+$/, '') + '</code></pre>'));
  t = t.replace(/`([^`\n]+)`/g, (m, c) => keep('<code class="ic">' + c + '</code>'));
  t = t.replace(/\[([^\]\n]+)\]\((https?:\/\/[^)\s]+|\/[^)\s]+)\)/g, (m, txt, url) =>
    keep('<a href="' + url.replace(/"/g, '%22') + '" target="_blank" rel="noopener">' + txt + '</a>'));
  const lines = t.split('\n');
  const out = [];
  let i = 0;
  const inline = s => s
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    .replace(/\*([^*\n]+)\*/g, '<em>$1</em>');
  const isBlockStart = l => /^\s*$/.test(l) || /^\s*(-{3,}|\*{3,})\s*$/.test(l) ||
    /^\s{0,3}#{1,4}\s/.test(l) || /^\s*[-*+]\s+/.test(l) || /^\s*\d+[.)]\s+/.test(l) ||
    /^\s*&gt;\s?/.test(l) || /^\s*\|.*\|\s*$/.test(l);
  while (i < lines.length) {
    const line = lines[i];
    if (/^\s*$/.test(line)) { i++; continue; }
    if (/^\s*(-{3,}|\*{3,})\s*$/.test(line)) { out.push('<hr>'); i++; continue; }
    const hm = line.match(/^\s{0,3}(#{1,4})\s+(.*)$/);
    if (hm) { out.push('<h' + hm[1].length + '>' + inline(hm[2]) + '</h' + hm[1].length + '>'); i++; continue; }
    if (/^\s*&gt;\s?/.test(line)) {
      const buf = [];
      while (i < lines.length && /^\s*&gt;\s?/.test(lines[i])) { buf.push(lines[i].replace(/^\s*&gt;\s?/, '')); i++; }
      out.push('<blockquote>' + inline(buf.join('<br>')) + '</blockquote>'); continue;
    }
    if (/^\s*[-*+]\s+/.test(line)) {
      const buf = [];
      while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) { buf.push('<li>' + inline(lines[i].replace(/^\s*[-*+]\s+/, '')) + '</li>'); i++; }
      out.push('<ul>' + buf.join('') + '</ul>'); continue;
    }
    if (/^\s*\d+[.)]\s+/.test(line)) {
      const buf = [];
      while (i < lines.length && /^\s*\d+[.)]\s+/.test(lines[i])) { buf.push('<li>' + inline(lines[i].replace(/^\s*\d+[.)]\s+/, '')) + '</li>'); i++; }
      out.push('<ol>' + buf.join('') + '</ol>'); continue;
    }
    if (/^\s*\|.*\|\s*$/.test(line) && i + 1 < lines.length && /^\s*\|[\s:|-]+\|\s*$/.test(lines[i + 1])) {
      const parseRow = l => l.trim().replace(/^\||\|$/g, '').split('|').map(c => c.trim());
      const rows = ['<tr>' + parseRow(line).map(h => '<th>' + inline(h) + '</th>').join('') + '</tr>'];
      i += 2;
      while (i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i])) { rows.push('<tr>' + parseRow(lines[i]).map(c => '<td>' + inline(c) + '</td>').join('') + '</tr>'); i++; }
      out.push('<table>' + rows.join('') + '</table>'); continue;
    }
    const buf = [];
    while (i < lines.length && !isBlockStart(lines[i])) { buf.push(lines[i]); i++; }
    if (buf.length) out.push('<p>' + inline(buf.join('<br>')) + '</p>'); else i++;
  }
  return out.join('').replace(/\u0000(\d+)\u0000/g, (m, n) => stash[+n]);
}

/* ── 富渲染:KaTeX 公式 + mermaid 图。三条纪律(docs/web-ui-redesign.md):
      本地 vendor 按需加载(检测到才拉)/完成后才渲染(finalize 与历史)/失败降级原文本。
      单 $ 行内定界:中文财务文本裸 $ 罕见,接受残余误伤风险(定稿讨论结论)。 ── */
const assetCache = {};
function loadAsset(url, kind) {
  if (assetCache[url]) return assetCache[url];
  const p = new Promise((res, rej) => {
    let el;
    if (kind === 'css') {
      el = document.createElement('link');
      el.rel = 'stylesheet';
      el.href = url;
    } else {
      el = document.createElement('script');
      el.src = url;
    }
    el.onload = () => res(true);
    el.onerror = () => { delete assetCache[url]; rej(new Error('load fail: ' + url)); };
    document.head.appendChild(el);
  });
  assetCache[url] = p;
  return p;
}
function themeIsDark() { return (document.documentElement.dataset.theme || 'light') !== 'light'; }
function ensureKatex() {
  return loadAsset('/api/assets/katex/katex.min.css', 'css')
    .then(() => loadAsset('/api/assets/katex/katex.min.js', 'js'))
    .then(() => loadAsset('/api/assets/katex/auto-render.min.js', 'js'))
    .then(() => !!(window.katex && window.renderMathInElement));
}
function ensureMermaid(dark) {
  return loadAsset('/api/assets/mermaid/mermaid.min.js', 'js').then(() => {
    window.mermaid.initialize({ startOnLoad: false, securityLevel: 'strict', theme: dark ? 'dark' : 'neutral' });
    return !!window.mermaid;
  });
}
function renderRich(el) {
  const text = el.textContent || '';
  const hasMath = /\$\$[\s\S]+\$\$|\\\([\s\S]+?\\\)|\\\[[\s\S]+?\\\]|(^|[^\\])\$[^$\n]+\$/.test(text);
  const codes = Array.from(el.querySelectorAll('pre.code code'))
    .filter(c => /^mermaid(\s*\n|$)/.test(c.textContent.trim()));
  if (!hasMath && !codes.length) return Promise.resolve();
  let p = Promise.resolve();
  if (hasMath) {
    p = p.then(ensureKatex).then(ok => {
      if (!ok) return;
      try {
        window.renderMathInElement(el, {
          delimiters: [
            { left: '$$', right: '$$', display: true },
            { left: '\\(', right: '\\)', display: false },
            { left: '\\[', right: '\\]', display: true },
            { left: '$', right: '$', display: false },
          ],
          ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'],
          throwOnError: false,
        });
      } catch (err) { /* 降级:保持原文本 */ }
    }).catch(() => {});
  }
  if (codes.length) {
    p = p.then(() => ensureMermaid(themeIsDark())).then(ok => {
      if (!ok) return;
      codes.forEach((c, i) => {
        const pre = c.closest('pre.code');
        const code = c.textContent.trim().replace(/^mermaid\s*/, '');
        const holder = document.createElement('div');
        holder.className = 'mmd';
        holder.dataset.code = code;
        pre.replaceWith(holder);
        window.mermaid.render('mmd-' + Date.now() + '-' + i, code).then(out => {
          holder.innerHTML = out.svg;
        }).catch(() => { holder.replaceWith(pre); });   // 语法错:降级回代码块
      });
    }).catch(() => {});
  }
  return p;
}
function rerenderMermaidTheme() {
  if (!(window.mermaid && assetCache['/api/assets/mermaid/mermaid.min.js'])) return;
  ensureMermaid(themeIsDark()).then(ok => {
    if (!ok) return;
    document.querySelectorAll('.mmd').forEach((h, i) => {
      const code = h.dataset.code || '';
      if (!code) return;
      window.mermaid.render('mmd-r' + Date.now() + '-' + i, code)
        .then(out => { h.innerHTML = out.svg; }).catch(() => {});
    });
  });
}

/* ── 消息 DOM ── */
function addUserMsg(text, imgPaths) {
  const row = document.createElement('div');
  row.className = 'row-user';
  const b = document.createElement('div');
  b.className = 'bubble';
  b.textContent = text;
  const thumbs = document.createElement('div');
  thumbs.className = 'thumbs';
  for (const p of imgPaths || []) {
    const img = document.createElement('img');
    img.src = '/api/file?path=' + encodeURIComponent(p);
    img.onclick = () => openLightbox(img.src);
    thumbs.appendChild(img);
  }
  if (thumbs.childNodes.length) b.appendChild(thumbs);
  row.appendChild(b);
  chat.appendChild(row);
  scrollDown();
  return row;
}
function addDimLine(text) {
  const d = document.createElement('div');
  d.className = 'dimline';
  d.textContent = text;
  chat.appendChild(d);
  scrollDown();
  return d;
}

/* ── 执行过程折叠块:运行中展开(spinner+当前工具+灰字明细),结束折叠为
      "执行过程(N 步 · Xs)",点击头部切换;plan/todo 事件渲染为清单口子。 ── */
let procBlock = null;   // {root, label, body, lines, t0}
function ensureProc() {
  if (procBlock) return procBlock;
  if (thinkBlock) closeThink();
  if (currentAssistant) finalizeAssistant();
  const root = document.createElement('div');
  root.className = 'proc run open';
  const head = document.createElement('div');
  head.className = 'proc-head';
  head.innerHTML = '<span class="spinner"></span><span class="chev">▶</span><span class="label">Working…</span>';
  const body = document.createElement('div');
  body.className = 'proc-body';
  head.onclick = () => root.classList.toggle('open');
  root.appendChild(head);
  root.appendChild(body);
  chat.appendChild(root);
  procBlock = { root, label: head.querySelector('.label'), body, lines: 0, tools: 0, t0: Date.now() };
  scrollDown();
  return procBlock;
}
function procLine(text) {
  const p = ensureProc();
  const d = document.createElement('div');
  d.className = 'dimline';
  d.textContent = text;
  p.body.appendChild(d);
  p.lines++;
  scrollDown();
}
function procTool(name) {
  const p = ensureProc();
  p.tools++;   // 步数口径=工具调用数,与历史恢复(histCloseProc p.tools)一致
  p.label.textContent = 'Running ' + name + '…';
  // 不再自加 '→ name' 行:agent 的 log 事件已带 '→ name 摘要',避免重复
}
function closeProc() {
  if (!procBlock) return;
  const p = procBlock;
  procBlock = null;
  p.root.classList.remove('run');
  const dur = Math.floor((Date.now() - p.t0) / 1000);
  // 步数只数工具调用;纯灰字无工具的块(未来 plan/todo)退化为「N 条」
  p.label.textContent = 'Execution (' + (p.tools > 0 ? p.tools + (p.tools === 1 ? ' tool call' : ' tool calls') : p.lines + ' lines') + (dur >= 1 ? ' · ' + dur + 's' : '') + ')';
  p.root.classList.remove('open');
  scrollDown();
}

/* ── 思考块:reasoning_delta 流式暗字(DeepSeek 式);每轮一块,段间分隔线;
      正文/工具开始时收起成「Thought · N segments · Xs」,可点开回看 ── */
let thinkBlock = null;   // {root, label, body, buf, timer, t0}
function ensureThink() {
  if (thinkBlock) return thinkBlock;   // 同一段思考的后续 delta:续用
  if (currentAssistant) finalizeAssistant();
  if (procBlock) closeProc();
  const root = document.createElement('div');
  root.className = 'proc think run open';
  const head = document.createElement('div');
  head.className = 'proc-head';
  head.innerHTML = '<span class="spinner"></span><span class="chev">▶</span><span class="label">Thinking…</span>';
  const body = document.createElement('div');
  body.className = 'proc-body';
  head.onclick = () => root.classList.toggle('open');
  root.appendChild(head); root.appendChild(body);
  chat.appendChild(root);
  scrollDown();
  thinkBlock = { root, label: head.querySelector('.label'), body, buf: '', timer: null, t0: Date.now() };
  return thinkBlock;
}
function onReasoningDelta(text) {
  const t = ensureThink();
  t.buf += text;
  if (!t.timer) t.timer = setTimeout(() => {
    if (thinkBlock === t) { t.timer = null; appendThinkBuf(t); scrollDown(); }
  }, 150);
}
function appendThinkBuf(t) {
  const d = document.createElement('div');
  d.className = 'dimline';
  d.textContent = t.buf;
  t.buf = '';
  t.body.appendChild(d);
  t.body.scrollTop = t.body.scrollHeight;
}
function closeThink() {
  if (!thinkBlock) return;
  const t = thinkBlock;
  if (t.timer) { clearTimeout(t.timer); t.timer = null; appendThinkBuf(t); }
  t.root.classList.remove('run', 'open');
  const secs = Math.max(1, Math.round((Date.now() - t.t0) / 1000));
  t.label.textContent = 'Thought · ' + secs + 's';
  thinkBlock = null;   // 下一段思考在当前位置新开一块,保证时序正确
  scrollDown();
}
function ensureAssistant() {
  if (currentAssistant) return currentAssistant;
  if (thinkBlock) closeThink();   // 正文开始:思考块收起
  if (procBlock) closeProc();   // 工具后又有正文:折叠过程块,正文另起一段
  const wrap = document.createElement('div');
  wrap.className = 'msg-assistant';
  const md = document.createElement('div');
  md.className = 'md';
  wrap.appendChild(md);
  chat.appendChild(wrap);
  currentAssistant = { wrap, md, buf: '', timer: null };
  lastRunWrap = wrap;
  return currentAssistant;
}
function onTextDelta(text) {
  const a = ensureAssistant();
  a.buf += text;
  if (!a.timer) a.timer = setTimeout(() => {
    if (currentAssistant === a) { a.timer = null; a.md.innerHTML = renderMD(a.buf); scrollDown(); }
  }, 120);
}
function finalizeAssistant() {
  if (!currentAssistant) return;
  const a = currentAssistant;
  currentAssistant = null;
  if (a.timer) { clearTimeout(a.timer); a.timer = null; }
  a.md.innerHTML = renderMD(a.buf);
  renderRich(a.md);
  scrollDown();
}

/* ── usage footer:签名行(模型 · 时间戳 · 时长)。
      token 明细全部进圆环 tooltip(三作用域)与 session 文件,历史流保持干净。 ── */
function fmtTok(n) {
  n = Number(n) || 0;
  if (n >= 1e6) return (n / 1e6).toFixed(1).replace(/\.0$/, '') + 'M';
  if (n >= 1e3) return (n / 1e3).toFixed(1).replace(/\.0$/, '') + 'k';
  return String(n);
}
function fmtDur(s) {
  s = Math.max(0, Math.round(Number(s) || 0));
  if (s < 60) return s + 's';
  return Math.floor(s / 60) + 'm ' + (s % 60) + 's';
}
function makeUsageEl(u) {
  const d = document.createElement('div');
  d.className = 'mfoot';
  const t = new Date((Number(u.ts) || Date.now() / 1000) * 1000);
  const pad = x => String(x).padStart(2, '0');
  const stamp = (t.getMonth() + 1) + '/' + t.getDate() + ' ' + pad(t.getHours()) + ':' + pad(t.getMinutes());
  const model = document.createElement('span');
  model.className = 'model';
  model.textContent = u.model || '';
  d.appendChild(model);
  d.appendChild(document.createTextNode(' · ' + stamp + ' · ' + fmtDur(u.dur)));
  return d;
}
function attachUsage(u) {
  // 轮级 footer:挂本轮最后正文块尾;无正文(纯工具/中断)落独立灰行
  (lastRunWrap || chat).appendChild(makeUsageEl(u));
  scrollDown();
}
function openLightbox(src) {
  lightbox.querySelector('img').src = src;
  lightbox.classList.add('open');
}
lightbox.onclick = () => { lightbox.classList.remove('open'); lightbox.querySelector('img').removeAttribute('src'); };
document.addEventListener('keydown', e => { if (e.key === 'Escape') lightbox.classList.remove('open'); });

/* ── 历史恢复(刷新后):消息 + usage footer + 执行过程折叠块都从 session
      文件重建——assistant.tool_calls/tool 结果消息一直在落盘,之前只是没渲染。 ── */
let histProc = null;   // {root, label, body, tools: 0}
let pendingRunFoot = null;   // 轮级 footer 延迟到折叠块关闭后落位(块尾顺序与实时一致)
function histEnsureProc() {
  if (histProc) return histProc;
  const root = document.createElement('div');
  root.className = 'proc';
  const head = document.createElement('div');
  head.className = 'proc-head';
  head.innerHTML = '<span class="chev">▶</span><span class="label">Execution</span>';
  const body = document.createElement('div');
  body.className = 'proc-body';
  head.onclick = () => root.classList.toggle('open');
  root.appendChild(head);
  root.appendChild(body);
  chat.appendChild(root);
  histProc = { root, label: head.querySelector('.label'), body, tools: 0 };
  return histProc;
}
function histProcLine(text) {
  const p = histEnsureProc();
  const d = document.createElement('div');
  d.className = 'dimline';
  d.textContent = text;
  p.body.appendChild(d);
  scrollDown();
}
function histCloseProc() {
  // pending 的轮级 footer:块关闭即落位(上一轮的 footer 在下一轮内容之前)
  if (pendingRunFoot) { chat.appendChild(makeUsageEl(pendingRunFoot)); pendingRunFoot = null; }
  if (!histProc) return;
  const p = histProc;
  histProc = null;
  if (!p.tools) { p.root.remove(); return; }   // 只有灰字没有工具:不值得折叠
  p.label.textContent = 'Execution (' + p.tools + (p.tools === 1 ? ' tool call' : ' tool calls') + ')';
  scrollDown();
}
async function loadHistory() {
  const r = await fetch('/api/history');
  const data = await r.json();
  chat.innerHTML = '';
  currentAssistant = null;
  lastRunWrap = null;
  histProc = null;
  pendingRunFoot = null;
  // 新格式会话有 run_usage(轮级);旧格式只有单步 usage,回退为旧渲染
  const hasRuns = (data.messages || []).some(m => m.run_usage);
  for (const m of data.messages || []) {
    if (m.role === 'user') {
      histCloseProc();
      addUserMsg(m.text, m.image_paths);
    } else if (m.role === 'assistant') {
      const tcs = m.tool_calls || [];
      let foot = m.run_usage || (!hasRuns ? m.usage : null);
      if (foot && foot.steps !== undefined && !(Number(foot.steps) > 0)) foot = null;   // 0 步轮不出
      if (m.reasoning_content) {
        // 持久化的思考内容:折叠块回放(默认收起)
        histCloseProc();
        const root = document.createElement('div');
        root.className = 'proc think';
        root.innerHTML = '<div class="proc-head"><span class="chev">▶</span><span class="label">Thought</span></div><div class="proc-body"></div>';
        root.querySelector('.proc-body').textContent = m.reasoning_content;
        root.querySelector('.proc-head').onclick = () => root.classList.toggle('open');
        chat.appendChild(root);
        scrollDown();
      }
      if (m.text) {
        histCloseProc();
        const wrap = document.createElement('div');
        wrap.className = 'msg-assistant';
        const md = document.createElement('div');
        md.className = 'md';
        md.innerHTML = renderMD(m.text);
        wrap.appendChild(md);
        if (foot) wrap.appendChild(makeUsageEl(foot));
        chat.appendChild(wrap);
        lastRunWrap = wrap;
      }
      if (tcs.length) {
        // 纯 tool_call 步:旧格式单步 usage 独立灰行放块前;新格式轮级 footer 延迟到块尾
        if (!m.text && foot && !m.run_usage) chat.appendChild(makeUsageEl(foot));
        if (!m.text && m.run_usage) pendingRunFoot = m.run_usage;
        const p = histEnsureProc();
        for (const tc of tcs) { histProcLine('→ ' + tc); p.tools++; }
      }
    } else if (m.role === 'tool') {
      if (m.run_usage) pendingRunFoot = m.run_usage;   // 中断在工具结果后的轮
      if (histProc) histProcLine('· ' + (m.text || '').slice(0, 200));
      else addDimLine('· ' + (m.text || '').slice(0, 200));
    }
  }
  histCloseProc();
  document.querySelectorAll('#chat .msg-assistant .md').forEach(renderRich);
  scrollDown(true);   // 换会话/刷新重建后强制回到底部
}

/* ── 侧栏会话列表 ── */
let lastSessionItems = [];
async function loadSessions() {
  const r = await fetch('/api/sessions');
  const data = await r.json();
  const items = data.sessions || [];
  lastSessionItems = items;
  if (!items.length) { sessList.innerHTML = '<div class="empty">(no sessions)</div>'; return; }
  sessList.innerHTML = '';
  for (const s of items) {
    const d = document.createElement('div');
    d.className = 'sess' + (s.name === activeSession ? ' active' : '');
    d.title = (s.root ? s.root + '\n' : '') + s.name;
    d.textContent = s.preview || s.name;
    d.onclick = () => loadSession(s.name);
    sessList.appendChild(d);
  }
}
async function loadSession(name) {
  const r = await fetch('/api/session/load?name=' + encodeURIComponent(name));
  const data = await r.json();
  if (data.error) { addDimLine('Switch failed: ' + data.error); return; }
  if (data.ok) {
    activeSession = data.name || name;
    loadHistory();
    refreshState();
  }
}

/* ── 事件流 ── */
function handleEvent(e) {
  if (e.seq != null) {
    if (e.type === 'session_reset') lastSeq = e.seq;       // 基线标记:只从此处继续
    else lastSeq = Math.max(lastSeq, e.seq);
    localStorage.setItem('tiny-agent-last-seq', String(lastSeq));
  }
  if (e.type === 'session_reset') {
    chat.innerHTML = '';
    currentAssistant = null;
    procBlock = null;
    thinkBlock = null;
    loadHistory();
    loadSessions();
    refreshState();   // 换会话后水位变了,圆环即时校正
  } else if (e.type === 'text_delta') {
    onTextDelta(e.text || '');
  } else if (e.type === 'reasoning_delta') {
    onReasoningDelta(e.text || '');
  } else if (e.type === 'tool_start') {
    procTool(e.name || '?');
  } else if (e.type === 'file_delivered') {
    procLine('📄 ' + (e.path || '').split('/').pop());
  } else if (e.type === 'log') {
    procLine(e.text || '');
  } else if (e.type === 'plan' || e.type === 'todos') {
    // plan/todo 口子:事件流未来携带计划时渲染成清单;无此事件时块内退化为灰字
    for (const it of (e.items || e.steps || [])) {
      const st = it.status || it.state || '';
      const mark = st === 'done' || st === 'completed' ? '✓' : (st === 'doing' || st === 'in_progress' ? '…' : '○');
      procLine(mark + ' ' + (it.text || it.title || it.content || ''));
    }
  } else if (e.type === 'run_start') {
    finalizeAssistant();
    closeProc();
    thinkBlock = null;   // 新一轮:思考块另起
    lastRunWrap = null;
    runActive = true;
    updateActionButtons();
    refreshState();
    if (runTimer) clearInterval(runTimer);
    const t0 = Date.now();
    statusEl.textContent = 'Running…';
    runTimer = setInterval(() => { statusEl.textContent = 'Running… ' + Math.floor((Date.now() - t0) / 1000) + 's'; }, 1000);
  } else if (e.type === 'run_end') {
    finalizeAssistant();
    closeProc();
    closeThink();
    runActive = false;
    updateActionButtons();
    // 轮级汇总 footer;0 步(未产生响应即停止)不出
    if (e.usage && (e.usage.steps === undefined || Number(e.usage.steps) > 0)) attachUsage(e.usage);
    if (runTimer) { clearInterval(runTimer); runTimer = null; }
    refreshState();
    loadSessions();   // 首轮对话落账后:当前会话从空壳变真身,列表 preview 出现
  }
}
function connectEvents() {
  const es = new EventSource('/api/events?since=' + lastSeq);
  es.onmessage = m => handleEvent(JSON.parse(m.data));
  es.onerror = () => { es.close(); setTimeout(connectEvents, 1500); };
}

/* ── 状态 ── */
async function refreshState() {
  const r = await fetch('/api/state');
  const s = await r.json();
  const badge = document.getElementById('rootbadge');
  if (s.root) {
    let disp = s.root.replace(/^\/home\/[^/]+/, '~');
    if (disp.length > 42) {
      const parts = disp.split('/');
      disp = '…/' + parts.slice(-2).join('/');
    }
    badge.textContent = disp;
    badge.title = s.root;
  }
  runActive = s.running;
  sendBtn.title = runActive ? 'Steer' : 'Send';
  updateActionButtons();
  if (!runActive && !runTimer) statusEl.textContent = '';
  // 松耦合:页面重载落在活跃 run 中段 → 用服务器时间戳恢复 Running 计时
  if (runActive && s.run_ts && !runTimer) {
    const t0 = s.run_ts * 1000;
    statusEl.textContent = 'Running… ' + Math.floor((Date.now() - t0) / 1000) + 's';
    runTimer = setInterval(() => { statusEl.textContent = 'Running… ' + Math.floor((Date.now() - t0) / 1000) + 's'; }, 1000);
  }
  // 侧栏高亮跟随后端真实活跃会话(服务器重启自动接上的场景)
  if (s.session_file && s.session_file !== activeSession) {
    activeSession = s.session_file;
    loadSessions();
  }
  // ctx 圆环:常驻水位仪表;tooltip = 三作用域读数台(现场/轮/会话),签名行不再带 token
  const st = s.status || {};
  const used = Number(st.prompt_tokens) || 0;
  const bud = Number(s.ctx_budget) || 0;
  const pct = bud > 0 ? used / bud * 100 : 0;
  const ring = document.getElementById('ctxring');
  ring.classList.toggle('warn', pct >= 70 && pct < 90);
  ring.classList.toggle('crit', pct >= 90);
  ring.querySelector('.fg').setAttribute('stroke-dasharray', Math.min(100, pct).toFixed(1) + ' 100');
  const cached = Number(st.cached_tokens) || 0;
  const rows = [];
  rows.push('<b>' + (bud > 0 ? Math.round(pct) + '% (' + fmtTok(used) + ' / ' + fmtTok(bud) + ') context used' : fmtTok(used) + ' context used') + '</b>');
  rows.push('<div><b>Last LLM Call</b> · Input ' + fmtTok(used) + ' · Cached ' + fmtTok(cached) + '</div>');
  const lr = s.last_run;
  if (lr) rows.push('<div><b>Last Round</b> · ' + (Number(lr.steps) || 0) + ' calls · ' + fmtTok(lr.prompt) + ' in · ' + fmtTok(lr.completion) + ' out · ' + fmtTok(lr.cached) + ' cached · ' + fmtDur(lr.dur) + '</div>');
  if ((Number(st.total_rounds) || 0) > 0) rows.push('<div><b>This Session</b> · ' + st.total_rounds + ' rounds · ' + fmtTok(st.total_prompt) + ' in · ' + fmtTok(st.total_completion) + ' out · ' + fmtTok(st.total_cached) + ' cached</div>');
  if (cached === 0 && (Number(st.messages) || 0) > 4) rows.push('<div class="cold">Prompt cache cold; higher cost expected.</div>');
  document.getElementById('ctstip').innerHTML = rows.join('');
}

/* ── 上传:粘贴 / 拖放 ── */
async function uploadB64(name, b64) {
  const r = await fetch('/api/upload', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name, data_base64: b64 }),
  });
  const data = await r.json();
  if (data.error) { addDimLine('Upload failed: ' + data.error); return null; }
  pendingAttachments.push(data);
  renderPending();
  return data;
}
function renderPending() {
  pendingEl.innerHTML = '';
  pendingAttachments.forEach((a, i) => {
    const chip = document.createElement('span');
    chip.className = 'chip';
    if ((a.mime || '').startsWith('image/')) {
      const img = document.createElement('img');
      img.src = '/api/file?path=' + encodeURIComponent(a.path);
      chip.appendChild(img);
    }
    chip.appendChild(document.createTextNode(a.path.split('/').pop()));
    const x = document.createElement('span');
    x.className = 'x';
    x.textContent = '×';
    x.onclick = () => { pendingAttachments.splice(i, 1); renderPending(); };
    chip.appendChild(x);
    pendingEl.appendChild(chip);
  });
}
async function readAsB64(file) {
  const buf = await file.arrayBuffer();
  const bytes = new Uint8Array(buf);
  let binary = '';
  for (let i = 0; i < bytes.length; i += 8192) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + 8192));
  }
  return btoa(binary);
}
input.onpaste = async e => {
  for (const item of e.clipboardData.items) {
    if (item.kind === 'file') {
      e.preventDefault();
      const file = item.getAsFile();
      await uploadB64(file.name || 'pasted.png', await readAsB64(file));
    }
  }
};
document.body.ondragover = e => { e.preventDefault(); document.getElementById('dropmask').style.display = 'block'; };
document.body.ondragleave = e => { if (e.target === document.body) document.getElementById('dropmask').style.display = 'none'; };
document.body.ondrop = async e => {
  e.preventDefault();
  document.getElementById('dropmask').style.display = 'none';
  for (const file of e.dataTransfer.files) await uploadB64(file.name, await readAsB64(file));
};

/* ── 发送 / 停止 ── */
async function send() {
  const text = input.value.trim();
  if (!text && !pendingAttachments.length) return;
  input.value = '';
  input.style.height = 'auto';
  updateActionButtons();
  const msgId = Date.now() + '-' + Math.random().toString(36).slice(2);
  const atts = pendingAttachments.slice();
  addUserMsg(text, atts.filter(a => (a.mime || '').startsWith('image/')).map(a => a.path));
  pendingAttachments = [];
  renderPending();
  const r = await fetch('/api/message', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text, client_msg_id: msgId, attachments: atts.map(a => a.path) }),
  });
  const data = await r.json();
  if (data.error) addDimLine('Send failed: ' + data.error);
  if (data.steered) addDimLine('↑ queued as interjection into the current run; it will be answered in this run or the next one.');
  refreshState();
}
sendBtn.onclick = send;
stopBtn.onclick = async () => { await fetch('/api/stop', { method: 'POST' }); refreshState(); };
  // Enter 发送,Shift+Enter 换行,Ctrl/Cmd+Enter 保留(肌肉记忆兼容);
  // isComposing 守卫:中文输入法选词回车是确认候选词,不能当成发送
  input.onkeydown = e => {
    if (e.key !== 'Enter' || e.shiftKey) return;
    if (e.isComposing || e.keyCode === 229) return;
    e.preventDefault();
    send();
  };
function autogrow() { input.style.height = 'auto'; input.style.height = Math.min(input.scrollHeight, 180) + 'px'; }
input.addEventListener('input', () => { autogrow(); updateActionButtons(); });

/* ── 顶栏:侧栏折叠 / 新会话 / 主题 ── */
document.getElementById('toggleside').onclick = () => {
  app.classList.toggle('side-collapsed');
  localStorage.setItem('tiny-agent-side', app.classList.contains('side-collapsed') ? '1' : '');
};
/* ── New chat 目录选择:会话出生即永久绑定 root,出生时在此选定。
      常用目录从历史会话的 meta.root 去重(最近在前);自由输入由服务端校验。 ── */
const ncpanel = document.getElementById('ncpanel');
const ncdirs = document.getElementById('ncdirs');
const ncinput = document.getElementById('ncinput');
const ncerr = document.getElementById('ncerr');
async function createSession(root) {
  ncerr.style.display = 'none';
  const r = await fetch('/api/session/new', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(root ? { root } : {}),
  });
  const data = await r.json();
  if (data.error) {
    ncerr.textContent = data.error;
    ncerr.style.display = 'block';
    return;
  }
  if (data.ok) {
    ncpanel.classList.remove('open');
    ncinput.value = '';
    activeSession = data.name || null;
    loadHistory();
    refreshState();
    loadSessions();
  }
}
function fillNcDirs() {
  const seen = new Set();
  const roots = [];
  for (const s of lastSessionItems) {   // 列表已按时间倒序,去重即最近优先
    if (s.root && !seen.has(s.root)) { seen.add(s.root); roots.push(s.root); }
  }
  ncdirs.innerHTML = '';
  const hint = document.createElement('div');
  hint.className = 'nchint';
  hint.textContent = roots.length ? 'Pick a working directory (recent):' : 'No recent directories — type a path below, or create in the server root:';
  ncdirs.appendChild(hint);
  if (!roots.length) {
    const d = document.createElement('div');
    d.className = 'ncdir';
    d.textContent = '(server root)';
    d.onclick = () => createSession(null);
    ncdirs.appendChild(d);
  }
  for (const r of roots.slice(0, 8)) {
    const d = document.createElement('div');
    d.className = 'ncdir';
    d.textContent = r.replace(/^\/home\/[^/]+/, '~');
    d.title = r;
    d.onclick = () => createSession(r);
    ncdirs.appendChild(d);
  }
}
document.getElementById('newchat').onclick = async () => {
  if (!ncpanel.classList.contains('open')) await loadSessions();   // 保证 root 清单新鲜
  fillNcDirs();
  ncpanel.classList.toggle('open');
};
document.getElementById('ncgo').onclick = () => {
  const v = ncinput.value.trim();
  if (v) createSession(v);
};
ncinput.onkeydown = e => {
  if (e.key === 'Enter') { e.preventDefault(); const v = ncinput.value.trim(); if (v) createSession(v); }
  if (e.key === 'Escape') ncpanel.classList.remove('open');
};
const THEMES = ['light', 'dark', 'midnight'];
function applyTheme(t) {
  document.documentElement.dataset.theme = t;
  localStorage.setItem('tiny-agent-theme', t);
}
document.getElementById('themebtn').onclick = () => {
  const cur = document.documentElement.dataset.theme || 'light';
  applyTheme(THEMES[(THEMES.indexOf(cur) + 1) % THEMES.length]);
  rerenderMermaidTheme();
};
applyTheme(localStorage.getItem('tiny-agent-theme') || 'light');
if (localStorage.getItem('tiny-agent-side') === '1') app.classList.add('side-collapsed');

refreshState().then(() => { loadHistory(); loadSessions(); });
connectEvents();
</script>
</body>
</html>
"""


def main(argv=None) -> None:
    """`python agent.py --web` 或 `python web.py` 的入口:本机单用户,指定项目。"""
    import argparse
    from openai import AsyncOpenAI

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=os.getcwd(), help="default working directory for new sessions (default: cwd; session list is global)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--customer", action="store_true",
                        help="customer mode: originals read-only, outputs under output/, bash removed from tool surface")
    args = parser.parse_args(argv)
    if args.customer:
        import tools as _t
        _t.enable_customer_mode()
        os.makedirs(os.path.join(os.path.abspath(args.root), "output"), exist_ok=True)

    api_key = agent._env("TINY_AGENT_API_KEY", "none")
    # 与 CLI 一致的能力注入(多模态/web 搜索);缺这一步工具层按未配置行为
    import tools
    tools.configure(
        multimodal=agent.MULTIMODAL,
        web=agent.WEB_ENABLED,
        tavily_key=agent.TAVILY_API_KEY,
    )
    client = AsyncOpenAI(base_url=agent.BASE_URL, api_key=api_key)
    app = create_app(args.root, client=client)

    import uvicorn
    url = f"http://{'localhost' if args.host in ('0.0.0.0', '::') else args.host}:{args.port}"
    print(f"\033[2mtiny-agent web\033[0m | {url} | root={os.path.abspath(args.root)}")
    if args.customer:
        print("  customer mode: originals read-only, outputs under output/, bash removed from tool surface")
    print("  open the URL above in a browser; Ctrl+C to quit")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
