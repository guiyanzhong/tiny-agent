"""tiny-agent tool layer: bash / read_file / write_file / edit_file + truncation logic.

Truncation philosophy: local prefill is slow — every 1K tokens of tool output is 2-10 seconds of waiting,
so thresholds are squeezed far harder than cloud agents. Oversized bash output is spilled to disk in full; the model can page it back.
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

# multimodal config, set by agent.py calling configure()
_MULTIMODAL = False

# customer mode state; managed by enable/disable_customer_mode
_CUSTOMER_MODE = False
_TOOLS_SPEC_BACKUP: list | None = None
_TAVILY_API_KEY: str | None = None

# ---- truncation parameters (tune against measured prefill speed after running a bench) ----
BASH_MAX_CHARS = 8_000       # hard budget for bash output (chars, ~2K tokens); notice and path count toward it
                             # set_ctx_budget() scales it with the context budget
READ_DEFAULT_LIMIT = 300     # default max lines returned by read_file
READ_MAX_LINE_CHARS = 300    # truncation for a single over-long line
BASH_TIMEOUT = 600           # seconds (10 min, accommodates long builds/data processing)
OVERFLOW_DIR = ".tiny-agent/outputs"
_OVERFLOW_SEQ = itertools.count()  # avoids spill filename collisions under parallelism


def _overflow_dir(root: str | None = None) -> str:
    return os.path.join(root, OVERFLOW_DIR) if root else OVERFLOW_DIR


def _write_overflow(kind: str, text: str, root: str | None = None) -> str:
    """Spill full output to disk, return the path (shared by bash/web)."""
    directory = _overflow_dir(root)
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"{kind}-{int(time.time() * 1000)}-{next(_OVERFLOW_SEQ):06d}.txt")
    with open(path, "w") as f:
        f.write(text)
    return path


def cleanup_outputs(keep_days: int, directory: str = OVERFLOW_DIR) -> int:
    """Delete overflow output files (bash-*/web-*.txt) older than keep_days days. keep_days<=0 disables cleanup."""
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

# image path recognition
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
_IMAGE_PATH_RE = re.compile(
    r'''(?:"([^"]+?)")|(?:'([^']+?)')|(\S+?\.(?:png|jpg|jpeg|gif|webp|bmp))''',
    re.IGNORECASE | re.VERBOSE,
)


def _expand(path: str) -> str:
    """Expand ~ and env vars, so '~/foo' from the model works too."""
    return os.path.expandvars(os.path.expanduser(path))


def _resolve(path: str, root: str | None = None) -> str:
    """Expand ~ and env vars; relative paths resolve under root (root=None = process cwd, backward compatible).

    Absolute paths are not confined by root — this is a personal tool, not a pretend sandbox.
    """
    p = _expand(path)
    if root and not os.path.isabs(p):
        return os.path.join(root, p)
    return p


def extract_image_paths(text: str) -> list[tuple[str, str]]:
    """Extract image file paths from user input, returning [(raw token, expanded path)]."""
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
    """Convert an image file to a data URL, with resizing and format conversion."""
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
    """Multimodal image viewing: return image_url content parts for the main model to read directly."""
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
            "description": "Run a bash command in the working directory. Output is truncated if large; pipe through head/tail/grep to keep it small. stdin is /dev/null — commands needing interactive input fail fast instead of hanging. A command that never returns on its own (a server, a watcher) blocks until the timeout and its process tree is killed: to leave one running, detach it and redirect its output (`setsid nohup <cmd> >log 2>&1 &`), then poll the log.",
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
    """Generate the tool schema according to main-model capabilities and switches."""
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
    """Customer mode (D4): bash is removed from the tool surface (write-guard escape hatch, fail-closed); write tools stay but are confined to output/.

    Process-level switch: in the --web --customer appliance delivery form, a process is either customer mode or not.
    """
    global _CUSTOMER_MODE, _TOOLS_SPEC_BACKUP
    if _CUSTOMER_MODE:
        return
    _CUSTOMER_MODE = True
    _TOOLS_SPEC_BACKUP = list(TOOLS_SPEC)
    TOOLS_SPEC[:] = [t for t in TOOLS_SPEC if t["function"]["name"] != "bash"]


def disable_customer_mode() -> None:
    """Restore the full tool surface (for tests and normal mode)."""
    global _CUSTOMER_MODE, _TOOLS_SPEC_BACKUP
    _CUSTOMER_MODE = False
    if _TOOLS_SPEC_BACKUP is not None:
        TOOLS_SPEC[:] = _TOOLS_SPEC_BACKUP
        _TOOLS_SPEC_BACKUP = None


def _customer_write_allowed(path: str, root: str | None) -> bool:
    """Customer-mode write constraint: only under <root>/output/ and <root>/.tiny-agent/.

    Without root (legacy calls), process cwd acts as root — customer mode always launches with --root anyway, so semantics agree.
    """
    base = os.path.abspath(root or os.getcwd())
    full = os.path.abspath(path)
    for sub in ("output", ".tiny-agent"):
        allowed = os.path.join(base, sub)
        if full == allowed or full.startswith(allowed + os.sep):
            return True
    return False


def set_ctx_budget(ctx_budget: int) -> None:
    """Scale the tool-output budgets with the context budget.

    A 1M-token model should not get the same 8K-char bash window as a 32K local model:
    bash output grows to ~16% of the budget in chars (8K .. 64K), the read_file default page
    grows too (300 .. 1000 lines). Keeps tool output proportional to what the model can hold.
    """
    global BASH_MAX_CHARS, READ_DEFAULT_LIMIT
    ctx = max(int(ctx_budget or 0), 8192)
    BASH_MAX_CHARS = min(max(8_000, ctx * 16 // 100), 64_000)
    READ_DEFAULT_LIMIT = min(max(300, ctx // 164), 1_000)
    for spec in TOOLS_SPEC:
        if spec["function"]["name"] == "read_file":
            spec["function"]["parameters"]["properties"]["limit"]["description"] = (
                f"Max lines to return. Default {READ_DEFAULT_LIMIT}.")


def configure(multimodal: bool = False,
              web: bool = False,
              tavily_key: str | None = None) -> None:
    """Called by agent.py to set multimodal and web tool configuration."""
    global TOOLS_SPEC, _MULTIMODAL, _TAVILY_API_KEY
    _MULTIMODAL = multimodal
    _TAVILY_API_KEY = tavily_key
    TOOLS_SPEC = make_tools_spec(multimodal, web)


def _budget_parts(max_chars: int, notice: str, suffix: str = "") -> tuple[int, int]:
    """Allocate head/tail character counts within the max_chars hard budget; notice/suffix/newlines count first."""
    fixed = len(notice) + len(suffix) + 4  # joining newlines
    keep = max(max_chars - fixed, 0)
    head_len = int(keep * 0.7)
    return head_len, keep - head_len


def _truncation_notice(total_desc: str, path: str) -> str:
    return (f"... [output truncated: {total_desc}; full output saved to {path}; "
            f"page with read_file offset/limit or char_offset/char_limit] ...")


def cap_output(text: str, max_chars: int, kind: str, root: str | None = None) -> str:
    """Head/tail truncation under a strict character budget: the result (including notice and path) never exceeds max_chars.

    Head and tail never overlap (a 20k-char single line won't inflate to 40k); full text is spilled to disk, retrievable by line or character range.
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
    """When output was spilled streaming, read back only the head/tail byte windows to assemble the in-budget result — never pull the full text back into memory."""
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
    """Streaming bounded retention of bash output: below the threshold it all stays in memory; beyond it an overflow
    file is opened for streaming spill and the memory buffer is released — peak memory is decoupled from output size."""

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
    """Continuously read merged output and feed it chunk by chunk to feed; feed is externally visible, so partial content survives mid-cancel."""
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
            os.killpg(proc.pid, sig)  # start_new_session makes pgid == pid
            return
        except (ProcessLookupError, PermissionError):
            pass
    if proc.returncode is None:
        try:
            proc.send_signal(sig)
        except ProcessLookupError:
            pass


async def _stop_process_tree(proc, collect_task: asyncio.Task, grace: float = 0.5) -> None:
    """TERM first, then KILL, each step bounded; cleanup must not wait indefinitely for descendants to release pipes."""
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
    """asyncio subprocess: output is fed to feed chunk by chunk; timeout or cancellation stops the process tree.

    Returns (returncode, status); status: "ok" | "timeout".
    Cancellation propagates upward as asyncio.CancelledError; what feed already received is retained.
    Process-group cleanup is bounded; grandchildren are not waited on for natural exit.
    """
    popen_kwargs = {"start_new_session": True} if os.name == "posix" else {}
    proc = await asyncio.create_subprocess_exec(
        "bash", "-c", command,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        stdin=asyncio.subprocess.DEVNULL,  # commands needing interactive input fail fast instead of silently hanging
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
    """Legacy interface collecting full output (used by `!cmd`): returns (merged output, returncode, status)."""
    chunks: list[bytes] = []
    rc, status = await _run_shell(command, timeout, chunks.append, cwd)
    return b"".join(chunks).decode(errors="replace"), rc, status


async def run_bash(command: str, cwd: str | None = None) -> str:
    """Run bash, return output within the hard budget; overflow streams to disk — memory decoupled from output size.

    cwd: working directory (project root); None = process cwd (backward compatible).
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
        # character-range mode: long single lines (single-line JSON, machine output) can be sliced by character position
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
    """Same-directory temp write + fsync + os.replace; failure leaves the original file intact."""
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
    """Write UTF-8 bytes as-is without newline conversion; existing regular files keep their permission bits,
    new files are fixed at 0644; a symlink itself is replaced rather than followed."""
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
    """Tavily Search API. Compact plain-text output, suited to small contexts."""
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
            # quota exhausted/rate-limited — tell the model plainly not to retry; use web_fetch on a search results page instead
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


_WEB_RAW_BYTES_CAP = 2_000_000  # read the full body before extracting text; truncated raw HTML can cut mid-tag


def _extract_readable_text(html: str) -> tuple[str, str]:
    """Strip HTML → (title, text). No external dependencies."""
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
    """Fetch a web page and return readable text. Only the scheme is validated; intranet/localhost is not blocked (curl could bypass it anyway — this is a personal tool).

    Clean text is extracted first, then truncated; on overflow the full text is spilled to disk so the model can page with read_file/grep,
    keeping character-exact values like hashes and version numbers retrievable.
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
        title, text = "", raw.strip()  # JSON/CSV/plain text: no stripping, returned as-is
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


# ---------- recall (global session memory: search/revisit other sessions' ledgers) ----------


def _sessions_home() -> str:
    home = os.environ.get("TINY_AGENT_HOME") or os.path.expanduser("~/.tiny-agent")
    return os.path.join(home, "sessions")


def _msg_text(content) -> str:
    """message.content → plain text (str or parts list)."""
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
    """Search/revisit the global session ledgers. Read-only; limited to this machine's ~/.tiny-agent/sessions."""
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
    """Execute a tool; any exception is converted to string/structured content for the model (the agent loop must not crash on tool failure).

    root: project root; relative paths resolve in it, None = process cwd (backward compatible).
    """
    try:
        if name == "bash":
            if _CUSTOMER_MODE:
                return "Error: customer mode: bash is disabled ( originals read-only guarantee )"
            # run_tool is a synchronous interface, usable only in contexts without a running event loop (inside the agent,
            # the async branch of _dispatch_tool awaits run_bash directly)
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
