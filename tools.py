"""tiny-agent 工具层:bash / read_file / write_file / edit_file + 截断逻辑。

截断哲学:本地模型 prefill 慢,tool output 每多 1K token 就是 2-10 秒等待,
所以阈值压得比云端 agent 狠得多。超限的 bash 完整输出写盘,模型可翻页读回。
"""
from __future__ import annotations

import asyncio
import base64
import html as _html_mod
import io
import itertools
import json
import os
import re
import signal
import stat
import tempfile
import time
import urllib.request

# 多模态配置,由 agent.py 调用 configure() 设置
_MULTIMODAL = False

# 客户模式状态;enable/disable_customer_mode 管理
_CUSTOMER_MODE = False
_TOOLS_SPEC_BACKUP: list | None = None
_TAVILY_API_KEY: str | None = None

# ---- 截断参数(跑完 bench_speed.py 后按实测 prefill 速度调整)----
BASH_MAX_CHARS = 8_000       # bash 输出硬预算(字符,约 2K token);提示与路径计入
READ_DEFAULT_LIMIT = 300     # read_file 默认最多返回行数
READ_MAX_LINE_CHARS = 300    # 单行超长截断
BASH_TIMEOUT = 600           # 秒（10 分钟，适配长编译/数据处理）
OVERFLOW_DIR = ".tiny-agent/outputs"
_OVERFLOW_SEQ = itertools.count()  # 并行时避免输出落盘文件名撞车


def _overflow_dir(root: str | None = None) -> str:
    return os.path.join(root, OVERFLOW_DIR) if root else OVERFLOW_DIR


def _write_overflow(kind: str, text: str, root: str | None = None) -> str:
    """完整输出落盘,返回路径(bash/web 共用)。"""
    directory = _overflow_dir(root)
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"{kind}-{int(time.time() * 1000)}-{next(_OVERFLOW_SEQ):06d}.txt")
    with open(path, "w") as f:
        f.write(text)
    return path


def cleanup_outputs(keep_days: int, directory: str = OVERFLOW_DIR) -> int:
    """删除 keep_days 天前的溢出输出文件(bash-*/web-*.txt)。keep_days<=0 不清理。"""
    if keep_days <= 0 or not os.path.isdir(directory):
        return 0
    cutoff = time.time() - keep_days * 86400
    removed = 0
    for f in os.listdir(directory):
        path = os.path.join(directory, f)
        if not os.path.isfile(path):
            continue
        try:
            if os.path.getmtime(path) < cutoff:
                os.remove(path)
                removed += 1
        except OSError:
            continue
    return removed

# 图片路径识别
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
_IMAGE_PATH_RE = re.compile(
    r'''(?:"([^"]+?)")|(?:'([^']+?)')|(\S+?\.(?:png|jpg|jpeg|gif|webp|bmp))''',
    re.IGNORECASE | re.VERBOSE,
)


def _expand(path: str) -> str:
    """展开 ~ 和环境变量,让模型传 '~/foo' 也能用。"""
    return os.path.expandvars(os.path.expanduser(path))


def _resolve(path: str, root: str | None = None) -> str:
    """展开 ~ 和环境变量;相对路径在 root 下解析(root=None = 进程 cwd,向后兼容)。

    绝对路径不受 root 限制——这是个人工具,不假装沙箱。
    """
    p = _expand(path)
    if root and not os.path.isabs(p):
        return os.path.join(root, p)
    return p


def extract_image_paths(text: str) -> list[tuple[str, str]]:
    """从用户输入中提取图片文件路径，返回 [(原始token, 展开后路径)]。"""
    found = []
    for m in _IMAGE_PATH_RE.finditer(text):
        raw = m.group(1) or m.group(2) or m.group(3)
        if m.group(3) and raw:
            raw = raw.strip("：:，,。.?!;；）)\"'")
        if not raw:
            continue
        expanded = os.path.expanduser(raw)
        if os.path.exists(expanded) and any(expanded.lower().endswith(ext) for ext in _IMAGE_EXTS):
            found.append((raw, expanded))
    return found


def image_data_url(image_path: str, max_size: int = 1536) -> str:
    """把图片文件转为 data URL，支持缩放和格式转换。"""
    path = _expand(image_path)
    ext = os.path.splitext(path)[1].lower()
    mime = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"
    try:
        from PIL import Image
        with Image.open(path) as img:
            if img.mode in ("RGBA", "P", "LA"):
                img = img.convert("RGB")
            if max(img.size) > max_size:
                img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            fmt = "JPEG" if mime == "image/jpeg" else "PNG"
            img.save(buf, format=fmt)
            b64 = base64.b64encode(buf.getvalue()).decode()
    except ImportError:
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
    return f"data:{mime};base64,{b64}"


def _view_image(image_path: str, root: str | None = None) -> str | list:
    """多模态模型看图:返回 image_url content parts,主模型直接读图。"""
    if not _MULTIMODAL:
        return "Error: view_image requires a multimodal model."
    path = _resolve(image_path, root)
    try:
        data_url = image_data_url(path)
    except Exception as e:
        return f"Error: cannot read image: {e}"
    return [
        {"type": "text", "text": f"Image file: {path}"},
        {"type": "image_url", "image_url": {"url": data_url}},
    ]


_BASE_TOOLS_SPEC = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a bash command in the working directory. Output is truncated if large; pipe through head/tail/grep to keep it small. stdin is /dev/null — commands needing interactive input fail fast instead of hanging.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "The bash command to run."},
                    "read_only": {"type": "boolean", "description": "Set true only when the command reads state and writes nothing (ls, cat, grep, git status/log/diff, test runs, etc.). Read-only calls may run in parallel."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file with line numbers. Use offset/limit to page through large files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path, relative to working directory."},
                    "offset": {"type": "integer", "description": "1-based line number to start from. Default 1."},
                    "limit": {"type": "integer", "description": f"Max lines to return. Default {READ_DEFAULT_LIMIT}."},
                    "char_offset": {"type": "integer", "description": "1-based character position to start from; use with char_limit for very long single lines. Overrides line mode."},
                    "char_limit": {"type": "integer", "description": "Max characters to return in character mode. Default 4000, max 20000."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file atomically with exact UTF-8 text. Existing file permissions are preserved; a symlink itself is replaced rather than followed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path, relative to working directory."},
                    "content": {"type": "string", "description": "Full file content."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Atomically replace an exact string in a UTF-8 text file. old_string must appear exactly once; include enough surrounding lines to make it unique. Untouched bytes and existing permissions are preserved.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path, relative to working directory."},
                    "old_string": {"type": "string", "description": "Exact text to replace (must be unique in the file)."},
                    "new_string": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'load_skill',
            'description': 'Load the full instructions for one available skill by name. Use only a skill listed in the system prompt.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'name': {'type': 'string', 'description': 'Name of a listed skill.'},
                },
                'required': ['name'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'spawn_subagent',
            'description': 'Delegate a sub-task to a fresh sub-agent. Returns the sub-agent\'s final result summary. Use for independent sub-tasks that don\'t need your full context.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'task': {'type': 'string', 'description': 'The sub-task to complete.'},
                    'context': {'type': 'string', 'description': 'Optional context/background for the sub-task.'},
                },
                'required': ['task'],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recall",
            "description": "Search and read past session ledgers (global ~/.tiny-agent/sessions) to recall how something was built before. Modes: 'list' = overview of all sessions (name, date, work dir, first ask); 'search' = case-insensitive full-text across user/assistant messages (returns session#line [role] excerpt); 'read' = digest of one session (user asks, assistant replies, tool calls as one-liners; reasoning excluded unless reasoning=true). Read-only.",
            "parameters": {
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "enum": ["list", "search", "read"], "description": "list = overview of all sessions; search = full-text query; read = digest of one session."},
                    "query": {"type": "string", "description": "search mode: substring to find (case-insensitive)."},
                    "name": {"type": "string", "description": "read mode: session file name (from list/search)."},
                    "reasoning": {"type": "boolean", "description": "read mode: include the model's reasoning summaries (default false)."},
                    "max_chars": {"type": "integer", "description": "read mode: per-message character cap (default 300)."},
                },
                "required": ["mode"],
            },
        },
    },
]

TOOLS_SPEC = _BASE_TOOLS_SPEC


def make_tools_spec(multimodal: bool, web: bool = False) -> list:
    """根据主模型能力和开关生成工具 schema。"""
    spec = list(_BASE_TOOLS_SPEC)
    if web:
        spec.append({
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search the web via Tavily. Returns a short answer plus top results with titles, URLs, snippets.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query."},
                        "search_depth": {"type": "string", "description": "basic (default) or advanced."},
                    },
                    "required": ["query"],
                },
            },
        })
        spec.append({
            "type": "function",
            "function": {
                "name": "web_fetch",
                "description": "Fetch a web page and return extracted readable text. Large pages are truncated with the full text saved to a local file (use read_file/grep for exact values like hashes and versions).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": {"type": "string", "description": "http:// or https:// URL."},
                    },
                    "required": ["url"],
                },
            },
        })
    if multimodal:
        spec.append({
            "type": "function",
            "function": {
                "name": "view_image",
                "description": "View an image file and return the image content for analysis.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "image_path": {"type": "string", "description": "Path to the image file."},
                    },
                    "required": ["image_path"],
                },
            },
        })
    return spec


def enable_customer_mode() -> None:
    """客户模式(D4):bash 移出工具面(写守卫逃生门,fail-closed);写工具保留但限 output/。

    进程级开关:--web --customer 整机交付形态下,一个进程要么是客户模式要么不是。
    """
    global _CUSTOMER_MODE, _TOOLS_SPEC_BACKUP
    if _CUSTOMER_MODE:
        return
    _CUSTOMER_MODE = True
    _TOOLS_SPEC_BACKUP = list(TOOLS_SPEC)
    TOOLS_SPEC[:] = [t for t in TOOLS_SPEC if t["function"]["name"] != "bash"]


def disable_customer_mode() -> None:
    """恢复完整工具面(测试与正常模式用)。"""
    global _CUSTOMER_MODE, _TOOLS_SPEC_BACKUP
    _CUSTOMER_MODE = False
    if _TOOLS_SPEC_BACKUP is not None:
        TOOLS_SPEC[:] = _TOOLS_SPEC_BACKUP
        _TOOLS_SPEC_BACKUP = None


def _customer_write_allowed(path: str, root: str | None) -> bool:
    """客户模式写约束:只允许 <root>/output/ 与 <root>/.tiny-agent/ 下。

    无 root(旧调用)按进程 cwd 当 root——客户模式总是伴随 --root 启动,语义一致。
    """
    base = os.path.abspath(root or os.getcwd())
    full = os.path.abspath(path)
    for sub in ("output", ".tiny-agent"):
        allowed = os.path.join(base, sub)
        if full == allowed or full.startswith(allowed + os.sep):
            return True
    return False


def configure(multimodal: bool = False,
              web: bool = False,
              tavily_key: str | None = None) -> None:
    """由 agent.py 调用，设置多模态和 web 工具配置。"""
    global TOOLS_SPEC, _MULTIMODAL, _TAVILY_API_KEY
    _MULTIMODAL = multimodal
    _TAVILY_API_KEY = tavily_key
    TOOLS_SPEC = make_tools_spec(multimodal, web)


def _budget_parts(max_chars: int, notice: str, suffix: str = "") -> tuple[int, int]:
    """在 max_chars 硬预算内分配首尾字符数;notice/suffix/换行先计入。"""
    fixed = len(notice) + len(suffix) + 4  # 拼接换行
    keep = max(max_chars - fixed, 0)
    head_len = int(keep * 0.7)
    return head_len, keep - head_len


def _truncation_notice(total_desc: str, path: str) -> str:
    return (f"... [output truncated: {total_desc}; full output saved to {path}; "
            f"page with read_file offset/limit or char_offset/char_limit] ...")


def cap_output(text: str, max_chars: int, kind: str, root: str | None = None) -> str:
    """严格字符预算的首尾截断:结果(含提示与路径)不超过 max_chars。

    首尾不重叠(单行 2 万字符不会放大成 4 万);全文落盘,可按行或字符区间取回。
    """
    if len(text) <= max_chars:
        return text
    path = _write_overflow(kind, text, root)
    notice = _truncation_notice(f"{len(text)} chars total", path)
    head_len, tail_len = _budget_parts(max_chars, notice)
    head = text[:head_len]
    tail = text[len(text) - tail_len:] if tail_len else ""
    return f"{head}\n{notice}\n{tail}"


def _cap_spilled(path: str, total_bytes: int, max_chars: int, suffix: str = "") -> str:
    """输出已流式落盘时,只读回首尾字节窗口拼装预算内结果,不把全文读回内存。"""
    notice = _truncation_notice(f"{total_bytes} bytes total", path)
    head_len, tail_len = _budget_parts(max_chars, notice, suffix)
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(head_len * 4 + 4).decode(errors="replace")[:head_len] if head_len else ""
        tail = ""
        if tail_len:
            f.seek(max(0, size - (tail_len * 4 + 4)))
            tail = f.read().decode(errors="replace")[-tail_len:]
    return f"{head}\n{notice}\n{tail}{suffix}"


class _StreamKeeper:
    """bash 输出的流式有界保留:不超过阈值全留内存;超过即开 overflow
    文件流式落盘并释放内存缓冲——峰值内存与输出体积脱钩。"""

    def __init__(self, kind: str, spill_bytes: int, root: str | None = None):
        self.kind = kind
        self.spill_bytes = spill_bytes
        self.root = root
        self.buf = bytearray()
        self.total = 0
        self.path: str | None = None
        self._file = None

    def feed(self, chunk: bytes) -> None:
        self.total += len(chunk)
        if self._file is not None:
            self._file.write(chunk)
            return
        self.buf.extend(chunk)
        if len(self.buf) > self.spill_bytes:
            directory = _overflow_dir(self.root)
            os.makedirs(directory, exist_ok=True)
            self.path = os.path.join(
                directory, f"{self.kind}-{int(time.time() * 1000)}-{next(_OVERFLOW_SEQ):06d}.txt")
            self._file = open(self.path, "wb")
            self._file.write(self.buf)
            self.buf = bytearray()

    def finish(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def memory_text(self) -> str:
        return bytes(self.buf).decode(errors="replace")


async def _collect_process_output(proc, feed) -> None:
    """持续读取合并输出,逐块喂给 feed;feed 外部可见,中途取消也能保留已读部分。"""
    assert proc.stdout is not None
    while True:
        chunk = await proc.stdout.read(65536)
        if not chunk:
            break
        feed(chunk)
    await proc.wait()


def _signal_process_tree(proc, sig) -> None:
    if os.name == "posix":
        try:
            os.killpg(proc.pid, sig)  # start_new_session 使 pgid == pid
            return
        except (ProcessLookupError, PermissionError):
            pass
    if proc.returncode is None:
        try:
            proc.send_signal(sig)
        except ProcessLookupError:
            pass


async def _stop_process_tree(proc, collect_task: asyncio.Task, grace: float = 0.5) -> None:
    """先 TERM 后 KILL,每步有界;收尾不得无限期等后代释放管道。"""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if collect_task.done():
            return
        _signal_process_tree(proc, sig)
        try:
            await asyncio.wait_for(asyncio.shield(collect_task), grace)
            return
        except asyncio.TimeoutError:
            continue
        except Exception:
            return
    if not collect_task.done():
        collect_task.cancel()
        try:
            await collect_task
        except (asyncio.CancelledError, Exception):
            pass


async def _run_shell(command: str, timeout: float, feed, cwd: str | None = None) -> tuple[int, str]:
    """asyncio subprocess:输出逐块喂 feed;超时或被 cancel 即停止进程树。

    返回 (returncode, status);status: "ok" | "timeout"。
    取消以 asyncio.CancelledError 形式向上传播;feed 已收到的部分保留。
    进程组收尾有上限,不等孙子进程自然退出。
    """
    popen_kwargs = {"start_new_session": True} if os.name == "posix" else {}
    proc = await asyncio.create_subprocess_exec(
        "bash", "-c", command,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        stdin=asyncio.subprocess.DEVNULL,  # 需要交互输入的命令直接失败,不静默挂死
        cwd=cwd or None,
        **popen_kwargs,
    )
    collect_task = asyncio.ensure_future(_collect_process_output(proc, feed))
    try:
        await asyncio.wait_for(asyncio.shield(collect_task), timeout)
        return proc.returncode, "ok"
    except asyncio.TimeoutError:
        await _stop_process_tree(proc, collect_task)
        rc = proc.returncode if proc.returncode is not None else -signal.SIGTERM
        return rc, "timeout"
    except (asyncio.CancelledError, KeyboardInterrupt):
        await _stop_process_tree(proc, collect_task)
        raise


async def run_shell_collect(command: str, timeout: float, cwd: str | None = None) -> tuple[str, int, str]:
    """收集完整输出的旧接口(`!cmd` 直沿用):返回 (合并输出, returncode, status)。"""
    chunks: list[bytes] = []
    rc, status = await _run_shell(command, timeout, chunks.append, cwd)
    return b"".join(chunks).decode(errors="replace"), rc, status


async def run_bash(command: str, cwd: str | None = None) -> str:
    """执行 bash,返回硬预算内的输出;超限部分流式落盘,内存与输出体积脱钩。

    cwd: 工作目录(项目根);None = 进程 cwd(向后兼容)。
    """
    keeper = _StreamKeeper("bash", BASH_MAX_CHARS, root=cwd)
    try:
        rc, status = await _run_shell(command, BASH_TIMEOUT, keeper.feed, cwd)
    finally:
        keeper.finish()
    suffix = ""
    if status == "timeout":
        suffix = f"\nError: command timed out after {BASH_TIMEOUT}s; process tree stopped"
    elif rc != 0:
        suffix = f"\n[exit code: {rc}]"
    if keeper.path:
        return _cap_spilled(keeper.path, keeper.total, BASH_MAX_CHARS, suffix)
    out = keeper.memory_text().rstrip() or "(no output)"
    return cap_output(out + suffix, BASH_MAX_CHARS, "bash", cwd)


def _read_file(path: str, offset: int = 1, limit: int = READ_DEFAULT_LIMIT,
               char_offset: int | None = None, char_limit: int | None = None,
               root: str | None = None) -> str:
    path = _resolve(path, root)
    if char_offset is not None or char_limit is not None:
        # 字符区间模式:长单行(单行 JSON、机器输出)按字符取任意段
        try:
            with open(path) as f:
                content = f.read()
        except OSError as e:
            return f"Error: {e}"
        co = max((char_offset or 1) - 1, 0)
        cl = max(min(char_limit if char_limit is not None else 4000, 20000), 1)
        body = content[co:co + cl]
        shown_end = co + len(body)
        total = len(content)
        header = f"[chars {co + 1}–{shown_end} of {total}]"
        hint = f"\n... [continue with char_offset={shown_end + 1}]" if shown_end < total else ""
        return f"{header}\n{body or '(empty)'}{hint}"
    try:
        with open(path) as f:
            lines = f.read().splitlines()
    except OSError as e:
        return f"Error: {e}"
    total = len(lines)
    start = max(offset - 1, 0)
    chunk = lines[start:start + limit]
    numbered = []
    for i, line in enumerate(chunk, start=start + 1):
        if len(line) > READ_MAX_LINE_CHARS:
            line = line[:READ_MAX_LINE_CHARS] + "…[truncated]"
        numbered.append(f"{i:5d}\t{line}")
    body = "\n".join(numbered) or "(empty)"
    if start + len(chunk) < total:
        body += f"\n... [file has {total} lines; continue with offset={start + len(chunk) + 1}]"
    return body


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while len(view):
        written = os.write(fd, view)
        if written <= 0:
            raise OSError("write returned 0 bytes")
        view = view[written:]


def _atomic_write_bytes(path: str, data: bytes) -> None:
    """同目录临时写入 + fsync + os.replace；失败不破坏原文件。"""
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{os.path.basename(path)}.", dir=directory)
    try:
        try:
            _write_all(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)

        mode = 0o644
        if os.path.lexists(path):
            existing = os.lstat(path)
            if stat.S_ISREG(existing.st_mode):
                mode = stat.S_IMODE(existing.st_mode)
            elif not stat.S_ISLNK(existing.st_mode):
                raise OSError(f"existing path is not a regular file or symlink: {path}")
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _atomic_write_text(path: str, content: str) -> None:
    """UTF-8 字节原样写入，不做换行转换；已有普通文件保留权限位，
    新文件固定 0644；符号链接本身被替换，不跟随目标。"""
    _atomic_write_bytes(path, content.encode("utf-8"))


def _valid_text_path(path) -> str | None:
    if not isinstance(path, str) or not path:
        return "Error: path must be a non-empty string"
    return None


def _write_file(path: str, content: str, root: str | None = None) -> str:
    if error := _valid_text_path(path):
        return error
    if not isinstance(content, str):
        return f"Error: content must be a string, got {type(content).__name__}"
    path = _resolve(path, root)
    if _CUSTOMER_MODE and not _customer_write_allowed(path, root):
        return f"Error: customer mode: originals are read-only; write under output/ instead (got {path})"
    try:
        _atomic_write_text(path, content)
    except (OSError, UnicodeError) as e:
        return f"Error: {e}"
    return f"Wrote {len(content)} chars to {path}"


def _edit_file(path: str, old_string: str, new_string: str, root: str | None = None) -> str:
    if error := _valid_text_path(path):
        return error
    for label, value in (("old_string", old_string), ("new_string", new_string)):
        if not isinstance(value, str):
            return f"Error: {label} must be a string, got {type(value).__name__}"
    if not old_string:
        return "Error: old_string must not be empty"
    path = _resolve(path, root)
    try:
        with open(path, "rb") as f:
            text = f.read().decode("utf-8")
    except (OSError, UnicodeError) as e:
        return f"Error: {e}"
    n = text.count(old_string)
    if n == 0:
        return "Error: old_string not found in file. Read the file and retry with the exact text."
    if n > 1:
        return f"Error: old_string appears {n} times; include more surrounding context to make it unique."
    if _CUSTOMER_MODE and not _customer_write_allowed(path, root):
        return f"Error: customer mode: originals are read-only; write under output/ instead (got {path})"
    try:
        _atomic_write_text(path, text.replace(old_string, new_string, 1))
    except (OSError, UnicodeError) as e:
        return f"Error: {e}"
    return f"Edited {path}"





_WEB_USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) tiny-agent/1.0"
_WEB_SEARCH_MAX_RESULTS = 5
_WEB_SNIPPET_CHARS = 400
_WEB_FETCH_MAX_CHARS = 6000


def _web_search(query: str, search_depth: str = "basic") -> str:
    """Tavily Search API。输出紧凑纯文本,适配小上下文。"""
    if not _TAVILY_API_KEY:
        return "Error: web_search enabled but TAVILY_API_KEY is not set."
    if search_depth not in ("basic", "advanced"):
        search_depth = "basic"
    payload = json.dumps({
        "api_key": _TAVILY_API_KEY,
        "query": query,
        "search_depth": search_depth,
        "max_results": _WEB_SEARCH_MAX_RESULTS,
        "include_answer": True,
    }).encode()
    req = urllib.request.Request(
        "https://api.tavily.com/search", data=payload,
        headers={"Content-Type": "application/json", "User-Agent": _WEB_USER_AGENT},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        if e.code in (429, 432):
            # 配额耗尽/限流——明确告诉模型别重试,换 web_fetch 抓搜索引擎结果页
            return (
                "Error: Tavily quota exhausted or rate limited (HTTP %d). Do NOT retry web_search. "
                "Use web_fetch on https://www.bing.com/search?q=<url-encoded-query> or "
                "https://duckduckgo.com/html/?q=<url-encoded-query> instead." % e.code
            )
        return f"Error: Tavily HTTP {e.code}"
    except Exception as e:
        return f"Error: web_search failed: {e}"
    lines = []
    if data.get("answer"):
        lines.append(f"Answer: {data['answer']}\n")
    for i, r in enumerate(data.get("results", []), 1):
        snippet = (r.get("content") or "")[:_WEB_SNIPPET_CHARS]
        lines.append(f"{i}. {r.get('title', 'Untitled')}\n   {r.get('url', '')}\n   {snippet}")
    return "\n".join(lines) or "(no results)"


_WEB_RAW_BYTES_CAP = 2_000_000  # 先读全量 body 再抽文本;截断原始 HTML 会切在半截 tag 上


def _extract_readable_text(html: str) -> tuple[str, str]:
    """剥 HTML → (title, text)。无外部依赖。"""
    for tag in ("script", "style", "nav", "footer", "header", "aside",
                "noscript", "svg", "form", "button"):
        html = re.sub(rf"<{tag}[^>]*>.*?</{tag}>", "", html, flags=re.DOTALL | re.IGNORECASE)
    html = re.sub(r"<!--.*?-->", "", html, flags=re.DOTALL)
    m = re.search(r"<title[^>]*>(.*?)</title>", html, re.IGNORECASE | re.DOTALL)
    title = _html_mod.unescape(m.group(1)).strip() if m else ""
    text = re.sub(r"<[^>]+>", " ", html)
    text = _html_mod.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    return title, text


def _web_fetch(url: str) -> str:
    """抓网页返回可读文本。仅校验 scheme;内网/本机不拦(curl 反正能绕,这里是个人工具)。

    先抽干净文本再截断;超限时完整文本落盘,模型可 read_file/grep 翻页,
    保证哈希/版本号这类逐字精确的值仍然可取。
    """
    if not url.lower().startswith(("http://", "https://")):
        return "Error: url must start with http:// or https://"
    req = urllib.request.Request(url, headers={"User-Agent": _WEB_USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            status = resp.status
            ctype = resp.headers.get_content_type()
            charset = resp.headers.get_content_charset() or "utf-8"
            raw_bytes = resp.read(_WEB_RAW_BYTES_CAP + 1)
            input_capped = len(raw_bytes) > _WEB_RAW_BYTES_CAP
            raw = raw_bytes[:_WEB_RAW_BYTES_CAP].decode(charset, errors="replace")
    except urllib.error.HTTPError as e:
        return f"Error: HTTP {e.code} fetching URL"
    except Exception as e:
        return f"Error: web_fetch failed: {e}"
    if "html" in ctype:
        title, text = _extract_readable_text(raw)
    else:
        title, text = "", raw.strip()  # JSON/CSV/纯文本:不剥,原样返回
    if not text:
        return f"Title: {title}\nURL: {url} (HTTP {status})\n(no readable text extracted)"
    if len(text) > _WEB_FETCH_MAX_CHARS:
        path = _write_overflow("web", text)
        text = (text[:_WEB_FETCH_MAX_CHARS]
                + f"\n\n... [{len(text)} chars total; full text saved to {path}, "
                  f"use read_file with offset/limit or bash grep for exact values] ...")
    cap_note = ("\n\n[note: input bytes capped at fetch limit; this is not the complete page]"
                if input_capped else "")
    return f"Title: {title}\nURL: {url} (HTTP {status})\n\n{text}{cap_note}"


# ---------- recall(全局会话记忆:检索/回看其他 session 的账本) ----------


def _sessions_home() -> str:
    home = os.environ.get("TINY_AGENT_HOME") or os.path.expanduser("~/.tiny-agent")
    return os.path.join(home, "sessions")


def _msg_text(content) -> str:
    """message.content → 纯文本(str 或 parts 列表)。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict) and p.get("type") == "text":
                parts.append(p.get("text") or "")
        return "\n".join(parts)
    return ""


def _recall(args: dict, root: str | None = None) -> str:
    """检索/回看全局会话账本。只读;仅限本机 ~/.tiny-agent/sessions。"""
    mode = args.get("mode", "search")
    sdir = _sessions_home()
    if not os.path.isdir(sdir):
        return "No sessions directory yet: " + sdir
    names = [f for f in os.listdir(sdir) if f.endswith(".jsonl")]
    names.sort(key=lambda f: os.path.getmtime(os.path.join(sdir, f)), reverse=True)

    if mode == "list":
        out = []
        for f in names:
            path = os.path.join(sdir, f)
            mtime = time.strftime("%m-%d %H:%M", time.localtime(os.path.getmtime(path)))
            root_tag = first_ask = ""
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        ev = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if ev.get("type") == "meta" and not root_tag:
                        root_tag = ev.get("root") or ""
                    m = (ev.get("message") or {}) if ev.get("type") == "message" else {}
                    if m.get("role") == "user" and not first_ask and not ev.get("injected"):
                        first_ask = _msg_text(m.get("content")).strip().replace("\n", " ")[:80]
                        break
            out.append(f"{f}  {mtime}  [{root_tag or '?'}]  {first_ask}")
        return "\n".join(out) if out else "(no sessions)"

    if mode == "search":
        query = (args.get("query") or "").strip()
        if not query:
            return "Error: mode=search requires 'query'"
        q = query.lower()
        hits, truncated = [], False
        for f in names:
            path = os.path.join(sdir, f)
            with open(path, encoding="utf-8") as fh:
                for i, line in enumerate(fh):
                    try:
                        ev = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if ev.get("type") != "message" or ev.get("injected"):
                        continue
                    m = ev.get("message") or {}
                    if m.get("role") not in ("user", "assistant"):
                        continue
                    text = _msg_text(m.get("content"))
                    pos = text.lower().find(q)
                    if pos < 0:
                        continue
                    start = max(0, pos - 60)
                    excerpt = text[start:pos + len(query) + 120].replace("\n", " ")
                    hits.append(f"{f}#{i} [{m['role']}] …{excerpt}…")
                    if len(hits) >= 20:
                        truncated = True
                        break
                if truncated:
                    break
        body = "\n".join(hits) if hits else "(no hits)"
        tail = "\n(more hits truncated — refine the query)" if truncated else ""
        return f"hits for '{query}' (cap 20):\n{body}{tail}"

    if mode == "read":
        name = args.get("name") or ""
        if not name.endswith(".jsonl") or "/" in name or "\\" in name or name.startswith("."):
            return "Error: invalid session name"
        path = os.path.join(sdir, name)
        if not os.path.isfile(path):
            return f"Error: session not found: {name}"
        per_msg = int(args.get("max_chars", 300))
        include_reasoning = bool(args.get("reasoning"))
        shown, full = [], []
        with open(path, encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if ev.get("type") != "message" or ev.get("injected"):
                    continue
                m = ev.get("message") or {}
                role = m.get("role")
                if role == "user":
                    t = _msg_text(m.get("content")).strip()
                    if not t:
                        continue
                    seg = f"[{i}] USER: {t[:per_msg]}"
                elif role == "assistant":
                    segs = []
                    for c in m.get("tool_calls") or []:
                        fn = c.get("function") or {}
                        segs.append(f"[{i}]   → {fn.get('name', '?')}({(fn.get('arguments') or '')[:120]})")
                    t = _msg_text(m.get("content")).strip()
                    if t:
                        segs.append(f"[{i}] ASSISTANT: {t[:per_msg]}")
                    if include_reasoning and m.get("reasoning_content"):
                        segs.append(f"[{i}]   (thought) {m['reasoning_content'][:per_msg]}")
                    if not segs:
                        continue
                    seg = "\n".join(segs)
                else:
                    continue
                shown.append(seg)
                full.append(seg)
        digest = "\n".join(shown) if shown else "(empty session)"
        if len(digest) > 8000:
            path_o = _write_overflow("recall", "\n".join(full), root)
            return digest[:8000] + f"\n\n[digest truncated; full transcript written to {path_o}]"
        return digest

    return f"Error: unknown mode '{mode}' (use list/search/read)"


def run_tool(name: str, args: dict, root: str | None = None) -> str | list:
    """执行工具,任何异常都转成字符串/结构化内容返回给模型(agent 循环不应因工具崩溃)。

    root: 项目根;相对路径在其中解析,None = 进程 cwd(向后兼容)。
    """
    try:
        if name == "bash":
            if _CUSTOMER_MODE:
                return "Error: customer mode: bash is disabled ( originals read-only guarantee )"
            # run_tool 是同步接口,只能在无事件循环的上下文用(agent 内走
            # _dispatch_tool 的 async 分支,直接 await run_bash)
            return asyncio.run(run_bash(args["command"], cwd=root))
        if name == "read_file":
            return _read_file(args["path"], args.get("offset", 1), args.get("limit", READ_DEFAULT_LIMIT),
                            args.get("char_offset"), args.get("char_limit"), root)
        if name == "write_file":
            return _write_file(args["path"], args["content"], root)
        if name == 'edit_file':
            return _edit_file(args['path'], args['old_string'], args['new_string'], root)
        if name == "recall":
            return _recall(args, root)
        if name == "view_image":
            return _view_image(args["image_path"], root=root)
        if name == "web_search":
            return _web_search(args["query"], args.get("search_depth", "basic"))
        if name == "web_fetch":
            return _web_fetch(args["url"])
        return f'Error: unknown tool {name!r}'
    except KeyError as e:
        return f"Error: missing required argument {e}"
    except Exception as e:  # noqa: BLE001
        return f"Error: {type(e).__name__}: {e}"
