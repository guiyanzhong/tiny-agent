"""PTY 端到端:真终端里跑 agent.py 子进程 + 假 OpenAI SSE 上游。

覆盖 B5 验收:argv 首轮、两轮假流、第二轮请求快照、Ctrl+C 后仍能对话。
慢/环境敏感,失败信息保留终端输出便于诊断。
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
    """最小 OpenAI 流式兼容服务:按序返回预设回复,记录每次请求快照。

    replies 元素:(文本, 正文后延迟秒数)。延迟让 Ctrl+C 有窗口落在回合中途。
    """

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []  # 每次请求的 messages 快照(收到即定稿,不会再变)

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
        # pty.fork(而非 openpty+Popen):子进程成为 session leader 并把 slave
        # 设为控制终端、自带前台进程组——否则 cooked 模式下 Ctrl+C(\x03→SIGINT)
        # 会发往"不存在的前台组"而凭空消失,测试环境与真实终端不一致。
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
        # 忠实终端:prompt_toolkit 会在渲染前后发 CPR 查询(\x1b[6n),无人应答时
        # 其退出清理会拖到 cpr_timeout(~0.5s),期间把终端打回 raw,Ctrl+C 就会
        # 落进这个窗口而凭空丢失。用 pyte 跟踪光标并即时应答,模拟真实终端。
        try:
            import pyte
            self._screen = pyte.Screen(120, 40)
            self._stream = pyte.ByteStream(self._screen)
        except ImportError:
            self._screen = None
        self.buf = ""
        self.pos = 0  # read_until 的消费位

    def _answer_dsr(self, data: bytes) -> None:
        """应答输出流里的 DSR 查询(ESC[6n → ESC[row;colR),模拟真实终端。"""
        if b"\x1b[6n" not in data:
            return
        if self._screen is not None:
            row, col = self._screen.cursor.y + 1, self._screen.cursor.x + 1
        else:  # 无 pyte:退化应答,仍能让 prompt_toolkit 的 CPR 等待及时结束
            row, col = 1, 1
        os.write(self.master, f"\x1b[{row};{col}R".encode())

    def alive(self) -> bool:
        try:
            return os.waitpid(self.pid, os.WNOHANG)[0] == 0
        except ChildProcessError:
            return False

    def read_until(self, pattern: str, timeout: float = 15) -> str:
        # 只在未消费区间找 pattern,命中后推进消费位——否则旧的 "you>" 会让
        # 后续同步全部错位(turn 未结束就写入,变成 cooked 模式 typeahead 回显)。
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


@pytest.mark.skipif(not os.path.exists("/dev/ptmx"), reason="需要 PTY")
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
        # argv 首轮任务:回复一到
        sess.read_until("REPLY-ONE", timeout=20)
        assert len(upstream.requests) == 1
        first_snapshot = upstream.requests[0]
        assert any("第一轮任务" in json.dumps(m, ensure_ascii=False) for m in first_snapshot)

        # 第二轮:从 REPL 输入,回复二;第二次请求应包含首轮完整历史
        sess.read_until("you>", timeout=10)
        sess.write("第二轮问题\n")
        sess.read_until("REPLY-TWO", timeout=15)
        assert len(upstream.requests) == 2
        second = upstream.requests[1]
        roles = [m.get("role") for m in second]
        assert roles.count("user") >= 2  # 第一轮 + 第二轮都在
        assert any("REPLY-ONE" in json.dumps(m, ensure_ascii=False) for m in second)

        # Ctrl+C 打在回合中途(第三轮响应有 5s 延迟窗):中断当前轮,
        # 会话不死,第四轮仍能正常完成
        sess.read_until("you>", timeout=10)
        sess.write("第三轮\n")
        time.sleep(1.0)  # 第三轮请求已发出,正在等慢响应
        sess.write("\x03")  # Ctrl+C 中断当前轮
        time.sleep(1.0)
        sess.write("第四轮\n")
        sess.read_until("REPLY-FOUR", timeout=15)
        assert len(upstream.requests) >= 3  # 第四轮真的发出了新请求
    finally:
        sess.close()
        srv.shutdown()
