"""PTY end-to-end: agent.py subprocess in a real terminal + fake OpenAI SSE upstream.

Covers B5 acceptance: argv first round, two fake rounds, second-round request snapshot, conversation still works after Ctrl+C.
Slow/environment-sensitive; failure output keeps terminal content for diagnosis.
"""
import json
import os
import re
import select
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import agent as agent_mod

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _sse_chunk(content=None, finish=None):
    delta = {}
    if content is not None:
        delta["content"] = content
    obj = {"choices": [{"delta": delta, "finish_reason": finish}]}
    return f"data: {json.dumps(obj)}\n\n"


class _FakeUpstream:
    """Minimal OpenAI streaming-compatible service: returns preset replies in order, records a snapshot of each request.

    replies elements: (text, delay seconds after body). The delay gives Ctrl+C a window mid-round.
    """

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []  # messages snapshot per request (frozen on receipt, never changes)

    def handler_cls(self):
        upstream = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                upstream.requests.append(body.get("messages", []))
                item = upstream.replies.pop(0) if upstream.replies else ("(empty)", 0)
                reply, delay = item
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()

                def send(data: bytes):
                    try:
                        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass

                send(_sse_chunk(reply).encode())
                if delay:
                    time.sleep(delay)
                send((_sse_chunk(finish="stop") + "data: [DONE]\n\n").encode())
                send(b"")
                try:
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass

        return H

    def serve(self):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), self.handler_cls())
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv


class _PtySession:
    def __init__(self, argv, env, cwd):
        # pty.fork (rather than openpty+Popen): the child becomes a session leader with the slave
        # as controlling terminal and its own foreground process group — otherwise in cooked mode Ctrl+C (\x03→SIGINT)
        # would be sent to a "nonexistent foreground group" and vanish, making the test environment diverge from real terminals.
        import pty
        self.pid, self.master = pty.fork()
        if self.pid == 0:  # child
            try:
                os.chdir(cwd)
                os.execvpe(argv[0], argv, env)
            except Exception:
                os._exit(127)
        import fcntl, struct, termios
        fcntl.ioctl(self.master, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 120, 0, 0))
        # faithful terminal: prompt_toolkit sends CPR queries (\x1b[6n) around rendering; unanswered,
        # its exit cleanup drags on for cpr_timeout (~0.5s) with the terminal back in raw mode, and Ctrl+C
        # landing in this window vanishes. pyte tracks the cursor and answers promptly, simulating a real terminal.
        try:
            import pyte
            self._screen = pyte.Screen(120, 40)
            self._stream = pyte.ByteStream(self._screen)
        except ImportError:
            self._screen = None
        self.buf = ""
        self.pos = 0  # consumption position for read_until

    def _answer_dsr(self, data: bytes) -> None:
        """Answer DSR queries in the output stream (ESC[6n → ESC[row;colR), simulating a real terminal."""
        if b"\x1b[6n" not in data:
            return
        if self._screen is not None:
            row, col = self._screen.cursor.y + 1, self._screen.cursor.x + 1
        else:  # without pyte: degraded answering, still ends prompt_toolkit's CPR wait promptly
            row, col = 1, 1
        os.write(self.master, f"\x1b[{row};{col}R".encode())

    def alive(self) -> bool:
        try:
            return os.waitpid(self.pid, os.WNOHANG)[0] == 0
        except ChildProcessError:
            return False

    def read_until(self, pattern: str, timeout: float = 15) -> str:
        # search only the unconsumed region, advancing the consumption position on hit — otherwise a stale "you>" would
        # misalign all later synchronization (writing before the turn ends becomes cooked-mode typeahead echo).
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            idx = self.buf.find(pattern, self.pos)
            if idx != -1:
                self.pos = idx + len(pattern)
                return self.buf
            r, _w, _x = select.select([self.master], [], [], 0.2)
            if r:
                try:
                    data = os.read(self.master, 65536)
                except OSError:
                    break
                if not data:
                    break
                if self._screen is not None:
                    self._stream.feed(data)
                self._answer_dsr(data)
                self.buf += data.decode(errors="replace")
            if not self.alive() and not r:
                break
        raise AssertionError(f"timeout waiting for {pattern!r}; output so far:\n{self.buf[-3000:]}")

    def write(self, text: str):
        os.write(self.master, text.encode())

    def close(self):
        import signal
        try:
            os.kill(self.pid, signal.SIGTERM)
            for _ in range(30):
                if not self.alive():
                    break
                time.sleep(0.1)
            if self.alive():
                os.kill(self.pid, signal.SIGKILL)
                os.waitpid(self.pid, 0)
        except Exception:
            pass
        try:
            os.close(self.master)
        except OSError:
            pass


@pytest.mark.skipif(not os.path.exists("/dev/ptmx"), reason="needs PTY")
def test_pty_two_rounds_and_ctrl_c(tmp_path):
    upstream = _FakeUpstream([("REPLY-ONE", 0), ("REPLY-TWO", 0), ("REPLY-THREE", 5), ("REPLY-FOUR", 0)])
    srv = upstream.serve()
    port = srv.server_address[1]
    env = dict(os.environ)
    env["TINY_AGENT_BASE_URL"] = f"http://127.0.0.1:{port}/v1"
    env["TINY_AGENT_MODEL"] = "fake"
    env["TERM"] = "xterm"
    sess = _PtySession(["python3", os.path.join(REPO, "agent.py"), "第一轮任务"], env, str(tmp_path))
    try:
        # argv first-round task: reply one arrives
        sess.read_until("REPLY-ONE", timeout=20)
        assert len(upstream.requests) == 1
        first_snapshot = upstream.requests[0]
        assert any("第一轮任务" in json.dumps(m, ensure_ascii=False) for m in first_snapshot)

        # second round: input from REPL, reply two; the second request should contain the complete first-round history
        sess.read_until("you>", timeout=10)
        sess.write("第二轮问题\n")
        sess.read_until("REPLY-TWO", timeout=15)
        assert len(upstream.requests) == 2
        second = upstream.requests[1]
        roles = [m.get("role") for m in second]
        assert roles.count("user") >= 2  # both first and second rounds present
        assert any("REPLY-ONE" in json.dumps(m, ensure_ascii=False) for m in second)

        # Ctrl+C lands mid-round (third-round response has a 5s delay window): interrupts the current round,
        # the session survives, the fourth round still completes normally
        sess.read_until("you>", timeout=10)
        sess.write("第三轮\n")
        time.sleep(1.0)  # third-round request sent, waiting on the slow response
        sess.write("\x03")  # Ctrl+C interrupts the current round
        time.sleep(1.0)
        sess.write("第四轮\n")
        sess.read_until("REPLY-FOUR", timeout=15)
        assert len(upstream.requests) >= 3  # the fourth round really issued a new request
    finally:
        sess.close()
        srv.shutdown()
