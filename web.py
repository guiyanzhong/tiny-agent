"""Web chat UI: launched with --web, single local user. **One process, one session, one loop** —
web is only a view of the current loop; cross-session parallelism is the operating system's job (start another instance),
not concurrent routing inside this process.

- POST /api/message {text, client_msg_id} submits; while running it auto-becomes a steering message;
  client_msg_id is idempotent — refreshes/reconnect resends are not processed twice.
- POST /api/stop cancels the active run.
- GET  /api/events?since=N SSE realtime event stream; with stream=false returns JSON backlog.
- GET  /api/state run state (for restoring the UI after refresh).
- GET  /api/history current session messages (for rendering).
- GET  /api/sessions session picker list (pure disk scan); switching is a serial load,
  rejected while running (409) — to look elsewhere, start another instance.

The event stream is exactly the core's structured events; io.write status/warning lines are bridged as log events —
the web UI needs no terminal.
"""
import asyncio
import json
import os
import re
import time

import agent


class Hub:
    """Event buffer + live distribution: backlog replays for reconnects, queue feeds SSE realtime pushes."""

    def __init__(self, maxlen=2000, seq0=0):
        self.events: list = []
        self.maxlen = maxlen
        self.queues: list[asyncio.Queue] = []
        self._seq = seq0
        self.persist = None  # fn(seq): seq-cursor persistence callback (loose coupling: browser resume point survives restarts)

    def __call__(self, evt: dict) -> None:
        # Hub-level globally monotonic seq: Run.emit's seq restarts from 1 per run, but the frontend treats seq as
        # a global cursor (localStorage + since resume point); across runs backlog would be lost. Overridden uniformly here.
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
    """IO for the web scenario: status lines bridged as log events into the event stream; steering goes through a queue."""

    # The per-LLM-step ctx detail lines agent.py prints (timestamp/token/share) — redundant with the usage footer,
    # so they no longer enter the collapse block on web; CLI unaffected. The share is rendered in the frontend footer
    # from the usage event's ctx_budget.
    _CTX_LINE_RE = re.compile(r"\[\d{2}:\d{2}:\d{2} ctx:")

    def __init__(self, session: agent.Session):
        super().__init__()
        self.session = session

    def write(self, text: str = "", style: str = "") -> None:
        run = self.session.run
        if run is not None and text and not self._CTX_LINE_RE.search(text):
            run.emit("log", text=text, style=style or "")

    def delta(self, text: str, kind: str = "content") -> None:
        pass  # text deltas are already covered by the core's text_delta/reasoning_delta events

    def add_steer(self, text: str) -> None:
        self.session.add_steer(text)  # steering belongs to the session, preventing cross-session resurrection

    def pending_steers(self) -> int:
        return self.session.pending_steers()

    def take_steers(self) -> list:
        return self.session.take_steers()

    # No terminal input on web; cancellation is done by /api/stop cancelling the task directly
    async def read_input(self) -> str:
        return "/exit"


def _display_messages(messages: list, root: str = '',
                      usages: dict | None = None, run_usages: dict | None = None) -> list:
    """Message digest for rendering: role + text + image count + tool call names.

    usages (per-step) / run_usages (per-round summary) are attached to their message by msg_index; the frontend renders the footer."""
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
            # thumbnail rendering needs reference paths; inline data URLs (legacy logs) are not re-encoded for transport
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
            item["reasoning_content"] = rc  # thought-block history replay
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
    # ── loose-coupling state: <root>/.tiny-agent/web-state.json holds the seq cursor + last active session;
    #    after browser close / server restart, reopening the page reattaches automatically (the browser is only a viewport; the run lives on the server).
    #    This is instance state, not the global ledger: kept under root so instances in different directories are naturally isolated —
    #    in the global home a new instance started elsewhere would attach to another project's session, and multiple instances would corrupt each other's cursor ──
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
                        logger.path = _p  # adopt the original file for appending (same semantics as /api/session/load)
                        session.restore_usage_from_file(_p)
                except (OSError, ValueError):
                    session = None
    if session is None:
        logger = agent.SessionLogger(agent.TINY_AGENT_DIR, enabled=True)
        session = agent.Session(root=root, logger=logger)
        session.messages = [{"role": "system", "content": system_prompt or agent._system_prompt(root)}]
        # no logger.start at startup: restarts/idling no longer produce empty session files; the file is born at the first message (lazy start in api_message)
    hub = Hub(maxlen=2000, seq0=int(_wstate.get("seq", 0)) + 10000)
    hub.persist = lambda seq: _save_state(seq=seq)
    state = {
        "session": session,   # the one current session; switching = wholesale replacement (serial, rejected with 409 at the API layer while running)
        "io": WebIO(session),
        "task": None,         # asyncio.Task of the current run
        "seen_ids": {},       # client_msg_id → True; idempotent dedup, evicted at cap
    }
    session.subscribers.append(hub)

    def _busy() -> bool:
        task = state["task"]
        return task is not None and not task.done()

    def _swap_session(messages: list, adopt_path: str | None = None,
                      root_override: str | None = None) -> agent.Session:
        """Serial session switch: create new (or adopt adopt_path) and replace the current session wholesale.
        The caller must guarantee no active run — a leftover run in the old session would leak its events into the new session view."""
        logger = agent.SessionLogger(agent.TINY_AGENT_DIR, enabled=True)
        ns = agent.Session(root=root_override or root, logger=logger)
        ns.messages = list(messages)
        if adopt_path:
            logger.path = adopt_path
            ns.restore_usage_from_file(adopt_path)  # loading a historical session: per-round totals + last-step snapshot restored from file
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
            # appended into the text: the existing _build_user_message pipeline extracts image paths,
            # stores them content-addressed into attachments and generates image_ref; non-images become path references
            # absolute paths are used: extract_image_paths verifies with os.path.exists;
            # relative paths resolve against process cwd, not project root, and would silently drop images
            text = text + "\n" + "\n".join(
                os.path.join(cur.root, str(p)) if not os.path.isabs(str(p)) else str(p)
                for p in attachments)
        if _busy():
            # while running: injected as a steering message, same semantics as CLI; does not interrupt the current tool batch
            state["io"].add_steer(text)
            return JSONResponse({"accepted": True, "steered": True})

        logger = cur.logger
        if logger is not None and logger.path is None:
            logger.start(cur.messages[0]["content"], root=cur.root)  # lazy persistence: file is born only at the first message

        async def _run():
            try:
                await agent.run_turn(client, None, text, io=state["io"], session=cur)
            except asyncio.CancelledError:
                pass  # run_end(interrupted) is already emitted by run_turn's teardown
            except Exception as e:  # noqa: BLE001 — teardown exceptions must not let the task vanish silently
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
            # send backlog first, then push live; reconnects stitch with since — no duplicates, no loss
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
        # usage (per-step)/run_usage (per-round) read back from the session file, attached to messages by msg_index
        if s.logger.path:
            usages, run_usages = agent.SessionLogger.load_usages(s.logger.path)
        else:
            usages, run_usages = {}, {}
        return JSONResponse({"messages": _display_messages(s.messages, s.root, usages, run_usages)})

    async def api_session_new(request):
        """New session: reset to pure system; body.root specifies the working directory (default = server root).
        Rejected while running — parallelism is the operating system's job: start another instance."""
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
        """Load a historical session: SessionLogger.load restores the message list; only .jsonl filenames under the sessions directory accepted.
        Rejected while running (409) — switching is serial replacement, not moving a viewing window."""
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
        meta_root = os.path.abspath(_meta["root"]) if isinstance(_meta, dict) and _meta.get("root") else ""
        if not msgs or (msgs[0] or {}).get("role") != "system":
            # build against the session's own root — the server cwd may be a different project
            msgs = [{"role": "system", "content": agent._system_prompt(meta_root)}] + list(msgs)
        ns = _swap_session(msgs, adopt_path=path)
        if meta_root:
            ns.root = meta_root  # the session carries its working directory; restore it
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
                    continue  # empty-session fragments don't enter the list; the current active session is not a fragment — even empty, it's the scene the user is looking at
                try:  # meta.root feeds the picker hint (each session carries its working directory)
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
        """base64 upload (paste/drag-drop): stored content-addressed into attachments, returns root-relative path.

        10MB cap; bad base64 rejected. No multipart dependency — single local user,
        base64's 33% inflation is irrelevant.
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
        """Resolve a base-relative path to absolute; escaping base returns None. base defaults to server root."""
        base = os.path.realpath(base or root)
        full = os.path.realpath(os.path.join(base, rel))
        if full != base and not full.startswith(base + os.sep):
            return None
        return full

    async def api_file(request):
        """Serve files inside root (preview/download); path traversal rejected."""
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
        """Download a deliverable snapshot: ref is the store-relative path in the index; attachment name uses the original filename."""
        from starlette.responses import FileResponse
        rel = request.query_params.get("ref", "")
        if not rel or os.path.isabs(rel):
            return JSONResponse({"error": "invalid ref"}, status_code=400)
        full = _resolve_in_root(rel)
        if full is None or not os.path.isfile(full):
            return JSONResponse({"error": "not found"}, status_code=404)
        # blob filename is <sha>-<original>; strip the sha prefix for the download name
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
        """Local vendor assets (web_assets/ only, traversal-proofed); the frontend loads them on demand when it detects $/mermaid."""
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

  /* ── left sidebar: expanded by default, collapsible (localStorage), overlay on narrow screens ── */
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
  /* ── New chat directory picker: a session is bound to its root at birth, chosen here ── */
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

  /* ── main column ── */
  #main { flex: 1; min-width: 0; display: flex; flex-direction: column; }
  #topbar { display: flex; align-items: center; gap: 8px; padding: 10px 14px; flex-shrink: 0; }
  #topbar .brand { font-weight: 600; font-size: 14px; }
  /* root badge: the session-bound working directory always visible — an eyeball guard against "editing B while thinking it's A" */
  #rootbadge { color: var(--dim); font: 12px ui-monospace, Menlo, Consolas, monospace;
               max-width: 320px; white-space: nowrap; overflow: hidden; cursor: default; }
  #topbar .spacer { flex: 1; }
  .iconbtn { border: none; background: transparent; color: var(--dim); cursor: pointer;
             font-size: 16px; padding: 4px 8px; border-radius: 8px; line-height: 1; }
  .iconbtn:hover { background: var(--surface-hover); color: var(--text); }

  #chatscroll { flex: 1; overflow-y: auto; }
  #chat { max-width: 820px; width: 100%; margin: 0 auto; padding: 8px 16px 16px; }

  /* ── messages ── */
  .row-user { display: flex; justify-content: flex-end; margin: 10px 0; }
  .bubble { background: var(--userbg); border-radius: var(--radius); padding: 8px 13px;
            max-width: 78%; white-space: pre-wrap; word-break: break-word; }
  .bubble .thumbs { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }
  /* thumbnails capped in both dimensions: height-only capping would scale wide screenshots out of the viewport */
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

  /* ── execution-process collapse block (DeepSeek thought-block interaction) ── */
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
  /* thought-block variant: streaming dim reasoning text, internally height-capped scroll pinning to tail */
  .proc.think .proc-body { color: var(--dim); font-style: italic; max-height: 160px; overflow-y: auto; }
  .proc.think .proc-head { font-style: italic; }
  @keyframes spin { to { transform: rotate(360deg); } }
  .md .mmd { margin: 8px 0; overflow-x: auto; }
  .md .mmd svg { max-width: 100%; }

  /* ── bottom: status + pending attachments + composer ── */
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
  /* ctx ring: persistent water-level gauge next to the input box (Devin-style); numeric details on hover, footer carries per-round billing */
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

  /* ── lightbox / drag-drop overlay ── */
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
const PH_IDLE = input.placeholder;  // capture the static HTML placeholder once; running state swaps in PH_GUIDE
const PH_GUIDE = 'Type to guide \u2014 your message joins at the next step\u2026';
const sendBtn = document.getElementById('send');
const stopBtn = document.getElementById('stop');
const statusEl = document.getElementById('status');
const pendingEl = document.getElementById('pending');
const sessList = document.getElementById('sesslist');
const app = document.getElementById('app');
const lightbox = document.getElementById('lightbox');
let lastSeq = parseInt(localStorage.getItem('tiny-agent-last-seq') || '0');
let currentAssistant = null;   // {md, buf, timer}
let lastRunWrap = null;        // last body message block of this round: run_end's per-round footer attaches here
let pendingAttachments = [];   // {path, name, mime}
let runTimer = null;
let runActive = false;         // run state from this page's view (drives the single-button state machine: text=send, no text+running=stop)
function updateActionButtons() {
  const hasText = input.value.trim().length > 0;
  sendBtn.style.display = (hasText || !runActive) ? 'inline-block' : 'none';
  stopBtn.style.display = (!hasText && runActive) ? 'inline-block' : 'none';
}
let activeSession = null;      // currently loaded session filename (for list highlighting)

function esc(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}
let stickBottom = true;   // stick-to-bottom guard: scrolling up away from bottom stops auto-stick, scrolling back near bottom resumes
chatscroll.addEventListener('scroll', () => {
  stickBottom = chatscroll.scrollHeight - chatscroll.scrollTop - chatscroll.clientHeight < 120;
});
function scrollDown(force) {
  if (!force && !stickBottom) return;   // force-dragging would hide what the user is reading (the culprit behind unscrollable streaming)
  chatscroll.scrollTop = chatscroll.scrollHeight;
}

/* ── lightweight Markdown renderer: escape-first; covers fenced code/inline code/headings/lists/quotes/
      tables/hr/links (http(s) and root-relative only)/bold/italic; single newline→<br>.
      shared by streaming, run_end final rendering and history rendering for consistency; unrecognized lines go into paragraphs as-is. ── */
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

/* ── rich rendering: KaTeX math + mermaid diagrams. Three disciplines:
      vendored locally, loaded on demand (fetched only when detected) / rendered only when complete (finalize and history) / degrade to plain text on failure.
      single-$ inline delimiters: bare $ is rare in Chinese financial text; residual false-positive risk accepted (finalized discussion). ── */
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
      } catch (err) { /* degrade: keep original text */ }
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
        }).catch(() => { holder.replaceWith(pre); });   // syntax error: degrade back to code block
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

/* ── message DOM ── */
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

/* ── execution-process collapse block: expanded while running (spinner + current tool + dim detail lines), collapsed at end to
      "Steps (N · Xs)", click header to toggle; plan/todo events render as a checklist slot. ── */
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
  p.tools++;   // step count = tool call count, consistent with history restoration (histCloseProc p.tools)
  p.label.textContent = 'Running ' + name + '…';
  // no longer adding its own '→ name' line: the agent's log events already carry '→ name summary', avoiding duplication
}
function closeProc() {
  if (!procBlock) return;
  const p = procBlock;
  procBlock = null;
  p.root.classList.remove('run');
  const dur = Math.floor((Date.now() - p.t0) / 1000);
  // steps count only tool calls; blocks with dim text but no tools (future plan/todo) degrade to "N items"
  p.label.textContent = 'Execution (' + (p.tools > 0 ? p.tools + (p.tools === 1 ? ' tool call' : ' tool calls') : p.lines + ' lines') + (dur >= 1 ? ' · ' + dur + 's' : '') + ')';
  p.root.classList.remove('open');
  scrollDown();
}

/* ── thought block: streaming dim reasoning_delta text (DeepSeek-style); one block per round, dividers between segments;
      collapses to "Thought · N segments · Xs" when body text/tools start, clickable to review ── */
let thinkBlock = null;   // {root, label, body, buf, timer, t0}
function ensureThink() {
  if (thinkBlock) return thinkBlock;   // subsequent deltas of the same thought segment: reuse the block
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
  thinkBlock = null;   // the next thought segment opens a new block at the current position, keeping temporal order correct
  scrollDown();
}
function ensureAssistant() {
  if (currentAssistant) return currentAssistant;
  if (thinkBlock) closeThink();   // body text begins: collapse the thought block
  if (procBlock) closeProc();   // body text after tools: collapse the process block, body starts a fresh segment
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

/* ── usage footer: signature line (model · timestamp · duration).
      all token details go into the ring tooltip (three scopes) and the session file, keeping the history stream clean. ── */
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
  // per-round footer: attaches to the tail of the round's last body block; without body text (pure tools/interruption) it lands as a standalone dim line
  (lastRunWrap || chat).appendChild(makeUsageEl(u));
  scrollDown();
}
function openLightbox(src) {
  lightbox.querySelector('img').src = src;
  lightbox.classList.add('open');
}
lightbox.onclick = () => { lightbox.classList.remove('open'); lightbox.querySelector('img').removeAttribute('src'); };
document.addEventListener('keydown', e => { if (e.key === 'Escape') lightbox.classList.remove('open'); });

/* ── history restoration (after refresh): messages + usage footer + execution-process collapse blocks are all rebuilt from the session
      file — assistant.tool_calls/tool result messages were always persisted, just not rendered before. ── */
let histProc = null;   // {root, label, body, tools: 0}
let pendingRunFoot = null;   // per-round footer deferred until the collapse block closes (block-tail order matches realtime)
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
  // pending per-round footer: lands as soon as the block closes (the previous round's footer comes before the next round's content)
  if (pendingRunFoot) { chat.appendChild(makeUsageEl(pendingRunFoot)); pendingRunFoot = null; }
  if (!histProc) return;
  const p = histProc;
  histProc = null;
  if (!p.tools) { p.root.remove(); return; }   // dim text without tools: not worth collapsing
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
  // new-format sessions have run_usage (per-round); old format has only per-step usage, falling back to old rendering
  const hasRuns = (data.messages || []).some(m => m.run_usage);
  for (const m of data.messages || []) {
    if (m.role === 'user') {
      histCloseProc();
      addUserMsg(m.text, m.image_paths);
    } else if (m.role === 'assistant') {
      const tcs = m.tool_calls || [];
      let foot = m.run_usage || (!hasRuns ? m.usage : null);
      if (foot && foot.steps !== undefined && !(Number(foot.steps) > 0)) foot = null;   // zero-step rounds render nothing
      if (m.reasoning_content) {
        // persisted thought content: replayed in a collapse block (collapsed by default)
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
        // pure tool_call steps: old-format per-step usage goes as a standalone dim line before the block; new-format per-round footer defers to the block tail
        if (!m.text && foot && !m.run_usage) chat.appendChild(makeUsageEl(foot));
        if (!m.text && m.run_usage) pendingRunFoot = m.run_usage;
        const p = histEnsureProc();
        for (const tc of tcs) { histProcLine('→ ' + tc); p.tools++; }
      }
    } else if (m.role === 'tool') {
      if (m.run_usage) pendingRunFoot = m.run_usage;   // rounds interrupted after tool results
      if (histProc) histProcLine('· ' + (m.text || '').slice(0, 200));
      else addDimLine('· ' + (m.text || '').slice(0, 200));
    }
  }
  histCloseProc();
  document.querySelectorAll('#chat .msg-assistant .md').forEach(renderRich);
  scrollDown(true);   // force back to bottom after session switch / refresh rebuild
}

/* ── sidebar session list ── */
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

/* ── event stream ── */
function handleEvent(e) {
  if (e.seq != null) {
    if (e.type === 'session_reset') lastSeq = e.seq;       // baseline marker: continue only from here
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
    refreshState();   // water level changed after session switch; recalibrate the ring immediately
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
    // plan/todo slot: renders as a checklist when future event streams carry plans; degrades to dim text otherwise
    for (const it of (e.items || e.steps || [])) {
      const st = it.status || it.state || '';
      const mark = st === 'done' || st === 'completed' ? '✓' : (st === 'doing' || st === 'in_progress' ? '…' : '○');
      procLine(mark + ' ' + (it.text || it.title || it.content || ''));
    }
  } else if (e.type === 'run_start') {
    finalizeAssistant();
    closeProc();
    thinkBlock = null;   // new round: thought block starts fresh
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
    // per-round summary footer; zero steps (stopped before any response) renders nothing
    if (e.usage && (e.usage.steps === undefined || Number(e.usage.steps) > 0)) attachUsage(e.usage);
    if (runTimer) { clearInterval(runTimer); runTimer = null; }
    refreshState();
    loadSessions();   // after the first round persists: the current session turns from empty session to real entry, its preview appears in the list
  }
}
function connectEvents() {
  const es = new EventSource('/api/events?since=' + lastSeq);
  es.onmessage = m => handleEvent(JSON.parse(m.data));
  es.onerror = () => { es.close(); setTimeout(connectEvents, 1500); };
}

/* ── state ── */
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
  sendBtn.title = runActive ? 'Guide' : 'Send';
  input.placeholder = runActive ? PH_GUIDE : PH_IDLE;
  updateActionButtons();
  if (!runActive && !runTimer) statusEl.textContent = '';
  // loose coupling: page reload lands mid-run → restore the Running timer from the server timestamp
  if (runActive && s.run_ts && !runTimer) {
    const t0 = s.run_ts * 1000;
    statusEl.textContent = 'Running… ' + Math.floor((Date.now() - t0) / 1000) + 's';
    runTimer = setInterval(() => { statusEl.textContent = 'Running… ' + Math.floor((Date.now() - t0) / 1000) + 's'; }, 1000);
  }
  // sidebar highlight follows the backend's real active session (the server-restart auto-reattach scenario)
  if (s.session_file && s.session_file !== activeSession) {
    activeSession = s.session_file;
    loadSessions();
  }
  // ctx ring: persistent water-level gauge; tooltip = three-scope readings (live/round/session), signature line no longer carries tokens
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

/* ── upload: paste / drag-drop ── */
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

/* ── send / stop ── */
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
  // Enter sends, Shift+Enter newline, Ctrl/Cmd+Enter preserved (muscle-memory compatibility);
  // isComposing guard: Enter while picking candidates in a CJK input method confirms the candidate, must not send
  input.onkeydown = e => {
    if (e.key !== 'Enter' || e.shiftKey) return;
    if (e.isComposing || e.keyCode === 229) return;
    e.preventDefault();
    send();
  };
function autogrow() { input.style.height = 'auto'; input.style.height = Math.min(input.scrollHeight, 180) + 'px'; }
input.addEventListener('input', () => { autogrow(); updateActionButtons(); });

/* ── topbar: sidebar collapse / new session / theme ── */
document.getElementById('toggleside').onclick = () => {
  app.classList.toggle('side-collapsed');
  localStorage.setItem('tiny-agent-side', app.classList.contains('side-collapsed') ? '1' : '');
};
/* ── New chat directory picker: a session is permanently bound to its root at birth, chosen here.
      frequent directories are deduplicated from historical sessions' meta.root (most recent first); free input validated server-side. ── */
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
  for (const s of lastSessionItems) {   // the list is already time-descending, so dedup naturally yields most-recent-first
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
  if (!ncpanel.classList.contains('open')) await loadSessions();   // keep the root list fresh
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
    """Entry point for `python agent.py --web` or `python web.py`: single local user, designated project."""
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
    # capability injection consistent with CLI (multimodal/web search); without this step the tool layer behaves unconfigured
    import tools
    tools.configure(
        multimodal=agent.MULTIMODAL,
        web=agent.WEB_ENABLED,
        tavily_key=agent.TAVILY_API_KEY,
    )
    tools.set_ctx_budget(agent.CTX_BUDGET)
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
