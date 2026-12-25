#!/usr/bin/env python3
"""tiny-agent main loop.

Usage:
  python agent.py                    # interactive REPL
  python agent.py "fix the bug in foo.py"  # start seeded with an initial task
  python agent.py -p "fix the bug in foo.py"  # non-interactive: print the response and exit
  python agent.py --print < prompt.txt       # same, prompt read from stdin

Config priority: environment variables > ~/.tiny-agent/.env > code defaults.
It never reads .env from the working directory (the project you cd into) or the repo root, avoiding pollution.
Example variables for .env:
  TINY_AGENT_BASE_URL=http://192.168.1.10:8080/v1
  TINY_AGENT_MODEL=local
  TINY_AGENT_CTX=49152
  TINY_AGENT_API_KEY=none      # dedicated variable, avoiding conflicts with OPENAI_API_KEY

Environment variables:
  TINY_AGENT_BASE_URL   default http://localhost:8080/v1 (llama-server)
  TINY_AGENT_MODEL      default local (llama-server ignores the model name; use a real one for cloud APIs)
  TINY_AGENT_CTX        context budget (tokens), probed from llama-server /props by default, falling back to 49152
  TINY_AGENT_API_KEY    API key, default none; reads only this variable, never OPENAI_API_KEY
  TINY_AGENT_EXTRA_BODY JSON object passed verbatim as extra_body to OpenAI chat.completions, for backend-specific params like reasoning/thinking
  TINY_AGENT_SHOW_REASONING whether to display the model's reasoning, default 1
  TINY_AGENT_SESSION_AUTOSAVE whether to autosave sessions to .tiny-agent/sessions/*.jsonl, default 1
  TINY_AGENT_SESSION_KEEP_DAYS delete sessions with real conversation older than N days at startup, default 90; 0=no cleanup
  TINY_AGENT_SESSION_KEEP_EMPTY_DAYS delete empty sessions (no real user messages) older than N days at startup, default 7; 0=no cleanup
  Resume: /resume lists the latest 10; /resume N picks by number; /resume <path|filename fragment> specifies one.
        After resuming, the original jsonl file is appended to.
  TINY_AGENT_MAX_ITERS hard iteration cap per user message (backstop), default 200
  TINY_AGENT_REPEAT_LIMIT same tool+arguments repeated this many times is deemed out of control and returns control, default 3; 0=disabled

Design notes:
- messages are strictly append-only: history is never rewritten and the system prompt is fixed → llama-server's
  prefix cache only needs to prefill the increment each round.
- filling the context is expected behavior; near-full the model is warned to write NOTES.md, then a human decides whether to restart the session.
"""
from __future__ import annotations

import asyncio
import uuid
import json
import os
import re
from collections import Counter
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

from openai import APIError, AsyncOpenAI

try:
    import termios
except ImportError:  # Windows
    termios = None
try:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.completion import Completer, Completion
    from prompt_toolkit.history import FileHistory
    from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
    _PROMPT_TOOLKIT = True
except ImportError:
    _PROMPT_TOOLKIT = False

# REPL commands (starting with /); prompt_toolkit autocomplete shows the descriptions on the right
COMMANDS = ["/new", "/resume", "/paste", "/compact", "/skill", "/status", "/detect", "/help", "/exit", "/quit"]
COMMAND_HELP = {
    "/new": "Start a new session",
    "/resume": "Restore from a session log (/resume to list, /resume N, /resume <file>)",
    "/paste": "Multi-line paste mode",
    "/compact": "Snapshot current state into NOTES.md, then stop",
    "/skill": "List skills; /skill <name> loads one",
    "/status": "Show current model/ctx/message count",
    "/detect": "Re-detect llama-server model & context",
    "/help": "Show command list",
    "/exit": "Exit",
    "/quit": "Exit",
}


def completions_for(text: str) -> list[tuple[str, str, str]]:
    """Return (insert, display, meta) candidates."""
    if text.startswith("/skill "):
        prefix = "/skill "
        typed = text[len(prefix):]
        _skill_catalog()
        return [
            (prefix + name, name, f"{desc} [{src}]")
            for name, (_p, desc, src) in _AVAILABLE_SKILLS.items()
            if name.startswith(typed)
        ]
    if text.startswith("/resume "):
        prefix = "/resume "
        typed = text[len(prefix):]
        out = []
        for i, p in enumerate(SessionLogger.list_sessions(TINY_AGENT_DIR)[:10], 1):
            num = str(i)
            if num.startswith(typed):
                out.append((prefix + num, f"/resume {num}", SessionLogger.preview(p, max_len=48)))
        return out
    if not text.startswith("/"):
        return []
    return [(cmd, cmd, COMMAND_HELP.get(cmd, "")) for cmd in COMMANDS if cmd.startswith(text)]


if _PROMPT_TOOLKIT:
    class _SlashCommandCompleter(Completer):
        """Complete / commands with descriptions on the right; /resume additionally completes numbers + topics."""
        def get_completions(self, document, complete_event):
            text = document.text_before_cursor
            for insert, display, meta in completions_for(text):
                yield Completion(
                    insert,
                    start_position=-len(text),
                    display=display,
                    display_meta=meta,
                )

from prompt import make_system_prompt
import deliverables
import tools


# config priority: shell env > ~/.tiny-agent/.env > code defaults
_CONFIG: dict[str, str] = {}


def _parse_env_file(path: str) -> dict[str, str]:
    """Parse a .env file into a key/value dict (no variable expansion, no escape handling)."""
    result: dict[str, str] = {}
    if not os.path.isfile(path):
        return result
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip()
            if (value.startswith('"') and value.endswith('"')) or (
                value.startswith("'") and value.endswith("'")
            ):
                value = value[1:-1]
            if key:
                result[key] = value
    return result


def _load_all_envs() -> None:
    """Load the user-level .env without overriding shell environment variables.

    Read order: $TINY_AGENT_HOME/.env (default ~/.tiny-agent/.env — next to sessions/ and MEMORY.md),
    then the legacy ~/.config/tiny-agent/.env. Never reads .env from the working directory or the
    repo root, avoiding other projects' config.
    """
    global _CONFIG
    base = os.path.expanduser(os.environ.get("TINY_AGENT_HOME") or "~/.tiny-agent")
    legacy = os.path.join(os.path.expanduser("~"), ".config", "tiny-agent", ".env")
    for path in (os.path.join(base, ".env"), legacy):
        if os.path.isfile(path):
            _CONFIG = _parse_env_file(path)
            return
    _CONFIG = {}


def _env(key: str, default: str | None = None) -> str | None:
    """Read config: shell env > _CONFIG > default."""
    return os.environ.get(key) or _CONFIG.get(key) or default


def _explicit(key: str) -> bool:
    """Whether a key is explicitly set (non-empty) in shell or any .env."""
    return bool(os.environ.get(key) or _CONFIG.get(key))


_load_all_envs()


TINY_AGENT_HOME = os.path.expanduser(_env("TINY_AGENT_HOME", "") or "~/.tiny-agent")
TINY_AGENT_DIR = TINY_AGENT_HOME  # globalized ledger: sessions/cleanup/resume listing all live in the global home, no longer follow cwd
SESSION_AUTOSAVE = (_env("TINY_AGENT_SESSION_AUTOSAVE", "1") or "1").lower() in ("1", "true", "yes")
SESSION_KEEP_DAYS = int(_env("TINY_AGENT_SESSION_KEEP_DAYS", "90"))  # retention days for sessions with real conversation; 0=no cleanup
SESSION_KEEP_EMPTY_DAYS = int(_env("TINY_AGENT_SESSION_KEEP_EMPTY_DAYS", "7"))  # empty sessions without real user messages
OUTPUT_KEEP_DAYS = int(_env("TINY_AGENT_OUTPUT_KEEP_DAYS", "7"))  # retention days for .tiny-agent/outputs overflow files; 0=no cleanup


def _parse_content_parts(content) -> tuple[str, int, bool]:
    """Normalize a string or OpenAI parts into (text, image count, structure-recognizable)."""
    if isinstance(content, str):
        return content, 0, True
    if not isinstance(content, list):
        return "", 0, False
    texts: list[str] = []
    images = 0
    known = True
    for part in content:
        if not isinstance(part, dict):
            known = False
            continue
        kind = part.get("type")
        if kind in ("text", "input_text"):
            text = part.get("text")
            if isinstance(text, str):
                texts.append(text)
            else:
                known = False
        elif kind in ("image_url", "input_image", "image_ref") or "image_url" in part or "image_ref" in part:
            images += 1
        else:
            known = False
    return "\n".join(texts), images, known


def _content_display(content) -> str:
    """Unified display form of user content; pure images render as “images × N”."""
    text, images, _known = _parse_content_parts(content)
    text = text.strip()
    if text and images:
        return f"{text} [images × {images}]"
    if images:
        return f"images × {images}"
    return text


def _is_injected_text(text: str) -> bool:
    """Legacy-log compatibility: without the injected marker, recognize mechanical injections by their fixed prefixes."""
    return text.startswith((
        "We are resuming in a fresh session",
        COMPACT_PROMPT[:40],
        "<context-pressure>",
    ))


class SessionLogger:
    """Persist every message as JSONL lines into .tiny-agent/sessions/.

    Each line = one event: {type: "meta"/"message", ...}.
    Appended item by item — crash/Ctrl+Z/kill loses nothing; replaying means reading
    the message field of type=="message" lines in order to restore the messages list.
    """

    def __init__(self, directory: str, enabled: bool = True) -> None:
        self.path: str | None = None
        self.dir = directory
        self.enabled = enabled

    def start(self, system_prompt: str, root: str = "") -> None:
        """Create a session file and write the meta line (including working directory root) + system message."""
        if not self.enabled:
            return
        os.makedirs(os.path.join(self.dir, "sessions"), exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{time.time_ns() % 1_000_000_000:09d}"
        self.path = os.path.join(self.dir, "sessions", f"session-{stamp}.jsonl")
        meta = {
            "type": "meta",
            "ts": time.time(),
            "model": MODEL,
            "base_url": BASE_URL,
            "ctx_budget": CTX_BUDGET,
            "root": root,
        }
        self._write(meta)
        self._write({"type": "message", "message": {"role": "system", "content": system_prompt}})

    def _write(self, obj: dict) -> bool:
        """Return whether persistence actually happened; failure doesn't break the conversation, but callers should surface it to the user."""
        if not self.path:
            return True  # disabled/not started doesn't count as failure
        try:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            return True
        except OSError:
            return False  # log failure must not break the conversation

    def message(self, msg: dict, injected: bool = False) -> bool:
        ev = {"type": "message", "message": msg}
        if injected:
            ev["injected"] = True
        return self._write(ev)

    def usage(self, **fields) -> bool:
        """Record one LLM step's usage summary (type:"usage" event line, msg_index linking its assistant message).

        A standalone event line rather than stuffed into the message dict: messages are sent back to the API verbatim and must not be polluted."""
        return self._write({"type": "usage", "ts": time.time(), **fields})

    def run_usage(self, **fields) -> bool:
        """Record one round's usage summary (type:"run_usage" event line) — the footer's data source."""
        return self._write({"type": "run_usage", "ts": time.time(), **fields})

    @staticmethod
    def _scan(path: str, max_len: int = 70) -> tuple[str, str]:
        """Return (topic, real/empty/unknown). unknown is not treated as an empty session for cleanup."""
        saw_valid = False
        damaged = False
        try:
            with open(path, encoding="utf-8") as f:
                for raw in f:
                    if not raw.strip():
                        continue
                    try:
                        ev = json.loads(raw)
                    except json.JSONDecodeError:
                        damaged = True
                        continue
                    if ev.get("type") not in ("meta", "message"):
                        continue
                    saw_valid = True
                    if ev.get("type") != "message":
                        continue
                    m = ev.get("message")
                    if not isinstance(m, dict):
                        damaged = True
                        continue
                    if m.get("role") != "user":
                        continue
                    text, images, known = _parse_content_parts(m.get("content"))
                    if ev.get("injected") or _is_injected_text(text):
                        continue
                    if not known:
                        damaged = True
                        continue
                    display = _content_display(m.get("content"))
                    if display:
                        topic = " ".join(display.split())  # collapse whitespace/newlines
                        return topic[:max_len] + ("…" if len(topic) > max_len else ""), "real"
        except OSError:
            return "", "unknown"
        if damaged or not saw_valid:
            return "", "unknown"
        return "", "empty"

    @staticmethod
    def preview(path: str, max_len: int = 70) -> str:
        """Extract the session topic: the first real user message (skipping mechanical injections)."""
        topic, _state = SessionLogger._scan(path, max_len)
        return topic

    @staticmethod
    def cleanup(directory: str, keep_days: int, keep_empty_days: int,
                preserve: str | None = None) -> tuple[int, int]:
        """Tiered deletion of expired sessions: real conversations by keep_days, empty sessions by keep_empty_days.

        unknown (corrupt/unreadable/structure undetermined) is always kept, never auto-treated as empty.
        Returns (deleted count, bytes freed).
        """
        sess_dir = os.path.join(directory, "sessions")
        if keep_days <= 0 and keep_empty_days <= 0:
            return 0, 0
        if not os.path.isdir(sess_dir):
            return 0, 0
        now = time.time()
        cutoff = now - keep_days * 86400
        cutoff_empty = now - keep_empty_days * 86400
        removed = freed = 0
        for f in os.listdir(sess_dir):
            if not f.endswith(".jsonl"):
                continue
            p = os.path.join(sess_dir, f)
            if preserve and os.path.realpath(p) == os.path.realpath(preserve):
                continue
            try:
                mtime = os.path.getmtime(p)
                _topic, state = SessionLogger._scan(p)
                if state == "unknown":
                    continue
                if state == "real":
                    if keep_days <= 0:
                        continue
                    limit = cutoff
                else:
                    if keep_empty_days <= 0:
                        continue
                    limit = cutoff_empty
                if mtime < limit:
                    freed += os.path.getsize(p)
                    os.remove(p)
                    removed += 1
            except OSError:
                continue
        return removed, freed

    @staticmethod
    def list_sessions(directory: str) -> list[str]:
        """List session files by mtime descending; empty sessions excluded, unknown kept visible."""
        sess_dir = os.path.join(directory, "sessions")
        if not os.path.isdir(sess_dir):
            return []
        files = []
        for f in os.listdir(sess_dir):
            if not f.endswith(".jsonl"):
                continue
            p = os.path.join(sess_dir, f)
            if SessionLogger._scan(p)[1] != "empty":
                files.append(p)
        return sorted(files, key=lambda p: os.path.getmtime(p), reverse=True)

    @staticmethod
    def load_detailed(path: str) -> tuple[dict, list[dict], set[int]]:
        """Read a session JSONL, return (meta, messages, mechanical-injection message indices). Corrupt lines skipped."""
        meta: dict = {}
        msgs: list[dict] = []
        injected: set[int] = set()
        with open(path, encoding="utf-8") as f:
            for raw in f:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    ev = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if ev.get("type") == "meta":
                    meta = ev
                elif ev.get("type") == "message" and isinstance(ev.get("message"), dict):
                    if ev.get("injected"):
                        injected.add(len(msgs))
                    msgs.append(ev["message"])
        return meta, msgs, injected

    @staticmethod
    def load(path: str) -> tuple[dict, list[dict]]:
        meta, msgs, _injected = SessionLogger.load_detailed(path)
        return meta, msgs

    @staticmethod
    def load_usages(path: str) -> tuple[dict[int, dict], dict[int, dict]]:
        """Read usage event lines, return (per-step {msg_index: usage}, per-round {msg_index: run_usage}).

        msg_index = the associated message index recorded in the event line; missing file/corrupt lines/missing msg_index skipped."""
        steps: dict[int, dict] = {}
        runs: dict[int, dict] = {}
        try:
            f = open(path, encoding="utf-8")
        except OSError:
            return steps, runs
        with f:
            for raw in f:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    ev = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if not isinstance(ev.get("msg_index"), int):
                    continue
                if ev.get("type") == "usage":
                    steps[ev["msg_index"]] = ev
                elif ev.get("type") == "run_usage":
                    runs[ev["msg_index"]] = ev
        return steps, runs


_AGENTS_STARTER = (
    "# AGENTS.md for tiny-agent\n\n"
    "Edit this file to add project-specific instructions.\n"
    "It is loaded on startup and appended to the system prompt.\n"
)


def _load_agents_md(root: str = "") -> str:
    """Load project-level AGENTS.md (root defaults to process cwd).

    Priority: <root>/.tiny-agent/AGENTS.md > <root>/AGENTS.md > ~/.tiny-agent/AGENTS.md (global fallback)
    When none exists at project level, a starter template is created at <root>/.tiny-agent/AGENTS.md, but the template itself is not loaded, to save tokens.
    """
    base = root or os.getcwd()
    candidates = [os.path.join(base, ".tiny-agent", "AGENTS.md"), os.path.join(base, "AGENTS.md"),
                  os.path.join(TINY_AGENT_DIR, "AGENTS.md")]
    for path in candidates:
        if not os.path.isfile(path):
            continue
        try:
            with open(path, encoding="utf-8") as f:
                content = f.read()
        except OSError:
            continue
        stripped = content.strip()
        if not stripped or stripped == _AGENTS_STARTER.strip():
            continue  # empty files/starter templates don't count as conventions; keep looking — a template must not shadow a project convention added later
        return f"\n\nProject-specific instructions from {path}:\n{stripped}"
    # create the starter template only when no AGENTS.md exists anywhere (never enters the prompt; never overwrites an empty file the user left)
    if not os.path.exists(candidates[0]):
        try:
            os.makedirs(os.path.dirname(candidates[0]), exist_ok=True)
            with open(candidates[0], "w", encoding="utf-8") as f:
                f.write(_AGENTS_STARTER)
        except OSError:
            pass
    return ""


def _load_global_memory() -> str:
    """Append the user-level memory file ~/.tiny-agent/MEMORY.md to the system prompt.

    Unlike the global AGENTS.md (a fallback that a project AGENTS.md shadows), MEMORY.md is
    loaded in every session, in every project. Capped, so a growing memory cannot eat the
    context budget.
    """
    if not MEMORY_ENABLED:
        return ""
    path = os.path.join(TINY_AGENT_DIR, "MEMORY.md")
    try:
        with open(path, encoding="utf-8") as f:
            content = f.read().strip()
    except OSError:
        return ""
    if not content:
        return ""
    if len(content) > MEMORY_MAX_CHARS:
        content = content[:MEMORY_MAX_CHARS].rstrip() + (
            f"\n… [MEMORY.md truncated at {MEMORY_MAX_CHARS} chars — consolidate it]")
    return f"\n\nMemory from {path} (what you have learned about this user across projects):\n{content}"


_AVAILABLE_SKILLS: dict[str, tuple[str, str, str]] = {}


def _scan_skills_dir(root: str) -> dict[str, tuple[str, str]]:
    """Scan one skills root directory, returning {name: (path, description)} (description truncated to 240 chars).

    Only the Agent Skills format is recognized: <name>/SKILL.md with name/description frontmatter.
    Missing frontmatter, missing fields, or nonexistent directories are all skipped.
    """
    found: dict[str, str] = {}
    if not os.path.isdir(root):
        return found
    for dirname in sorted(os.listdir(root)):
        path = os.path.join(root, dirname, "SKILL.md")
        if not os.path.isfile(path):
            continue
        try:
            with open(path, encoding="utf-8") as f:
                content = f.read().strip()
        except OSError:
            continue
        meta = re.match(r"^---\s*\n(.*?)\n---\s*\n", content, re.DOTALL)
        if not meta:
            continue
        frontmatter = meta.group(1)
        name_match = re.search(r"^name:\s*(.+)$", frontmatter, re.MULTILINE)
        description_match = re.search(r"^description:\s*(.*)$", frontmatter, re.MULTILINE)
        name = name_match.group(1).strip() if name_match else ""
        description = description_match.group(1).strip() if description_match else ""
        if description in ("|", ">"):  # YAML multi-line block scalar
            lines = frontmatter[description_match.end():].splitlines()
            description = " ".join(line.strip() for line in lines if line.startswith((" ", "\t")))
        if name and description:
            found[name] = (path, description[:240])
    return found


def _skill_catalog(root: str = "") -> str:
    """Scan built-in, user, and project skills; the prompt keeps only name/description, bodies are loaded on demand via load_skill.

    On a name collision the later root wins: built-in < user < project. Project skills live in
    `<root>/.tiny-agent/skills` (root defaults to the process cwd) — the same key AGENTS.md uses.
    """
    global _AVAILABLE_SKILLS
    base = root or os.getcwd()
    roots = [
        ("built-in", os.path.join(os.path.dirname(os.path.abspath(__file__)), "skills")),
        ("user", os.path.expanduser("~/.agents/skills")),
        ("project", os.path.join(base, ".tiny-agent", "skills")),
    ]
    found: dict[str, tuple[str, str, str]] = {}
    for source, skill_root in roots:
        for name, (path, description) in _scan_skills_dir(skill_root).items():
            found[name] = (path, description, source)
    _AVAILABLE_SKILLS = found  # atomic replacement: completer iteration can race with the repl
    if not _AVAILABLE_SKILLS:
        return ""
    lines = ["\n\nAvailable skills (load only when relevant with load_skill):"]
    for name, (_path, description, source) in _AVAILABLE_SKILLS.items():
        lines.append(f"- {name}: {description} [{source}]")
    return "\n".join(lines) + "\n"


def _load_skill(name: str) -> str:
    """Read a single skill already discovered in a directory; arbitrary path reads refused."""
    found = _AVAILABLE_SKILLS.get(name)
    if not found:
        return f"Error: unknown skill {name!r}. Use only a skill listed in the system prompt."
    path, _description, source = found
    try:
        with open(path, encoding="utf-8") as f:
            content = f.read().strip()
    except OSError as e:
        return f"Error: cannot load skill {name!r}: {e}"
    return f"Loaded skill {name!r} from {source} (skill dir: {os.path.dirname(path)}):\n\n{content}"


def _system_prompt(root: str = "") -> str:
    """Generate the system prompt from current CTX_BUDGET and vision capability, appending the skill catalog and project AGENTS.md."""
    return (make_system_prompt(CTX_BUDGET, MULTIMODAL, MODEL, MEMORY_ENABLED) + _skill_catalog(root)
            + _load_agents_md(root) + _load_global_memory())


def _detect_server_props(base_url: str, timeout: float = 3.0) -> tuple[int | None, str | None]:
    """Probe llama-server's n_ctx and model name.

    Try /props first for n_ctx and model path; on failure try /v1/models.
    For non-llama-server backends (e.g. cloud APIs) /props doesn't exist and fails fast, returning (None, None).
    """
    ctx: int | None = None
    model: str | None = None
    base = base_url.rstrip("/")

    try:
        props_url = urllib.parse.urljoin(base + "/", "/props")
        req = urllib.request.Request(props_url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        dgs = data.get("default_generation_settings") or {}
        ctx = dgs.get("n_ctx") or data.get("n_ctx")
        model = (
            data.get("model_alias")
            or dgs.get("model")
            or data.get("model_path")
        )
        if model and isinstance(model, str):
            model = os.path.basename(model).removesuffix(".gguf") or model
    except Exception:
        pass

    if not model:
        try:
            models_url = urllib.parse.urljoin(base + "/", "models")
            req = urllib.request.Request(models_url, headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            first = (data.get("data") or [None])[0]
            if first:
                model = first.get("id") or first.get("model")
        except Exception:
            pass

    return ctx, model


BASE_URL = _env("TINY_AGENT_BASE_URL", "http://localhost:8080/v1")
MODEL = _env("TINY_AGENT_MODEL", "local")
CTX_BUDGET = int(_env("TINY_AGENT_CTX", "49152"))
MULTIMODAL = (_env("TINY_AGENT_MULTIMODAL", "0") or "0").strip().lower() in ("1", "true", "yes", "on")
WEB_ENABLED = (_env("TINY_AGENT_WEB", "0") or "0").strip().lower() in ("1", "true", "yes", "on")
MEMORY_ENABLED = (_env("TINY_AGENT_MEMORY", "1") or "1").strip().lower() in ("1", "true", "yes", "on")
TAVILY_API_KEY = _env("TAVILY_API_KEY")
SHOW_REASONING = (_env("TINY_AGENT_SHOW_REASONING", "1") or "1").lower() in ("1", "true", "yes")
MAX_ITERS = int(_env("TINY_AGENT_MAX_ITERS", "200"))      # hard iteration cap per user message, backstop only (against API anomalies etc.)
REPEAT_LIMIT = int(_env("TINY_AGENT_REPEAT_LIMIT", "3"))  # same tool name+arguments this many times in one round is deemed out of control; control returns
TOOL_BATCH_MAX_CHARS = int(_env("TINY_AGENT_TOOL_BATCH_MAX_CHARS", "24000"))  # hard budget (chars) for one batch of tool results; oversize results not yet in history are shortened, full text spilled
AUTO_COMPACT = (_env("TINY_AGENT_AUTO_COMPACT", "1") or "1").lower() in ("1", "true", "yes")
AUTO_COMPACT_MAX_ITER = 5  # after auto-compact triggers, the model may respond at most N more times
RESUME_MAX_CHARS = 4000   # max chars of NOTES.md auto-loaded on /new
MEMORY_MAX_CHARS = 4000   # cap for the global ~/.tiny-agent/MEMORY.md appended to every system prompt
SHELL_TIMEOUT = 600       # !cmd timeout (seconds), aligned with tools.BASH_TIMEOUT
RESUME_PRINT_N = int(_env("TINY_AGENT_RESUME_PRINT", "20"))  # echo the last N messages after /resume; 0=no echo


def _parse_extra_body(raw: str) -> dict:
    raw = (raw or "{}").strip()
    if not raw:
        return {}
    try:
        body = json.loads(raw)
    except json.JSONDecodeError as e:
        raise SystemExit(f"TINY_AGENT_EXTRA_BODY is not valid JSON: {e}")
    if not isinstance(body, dict):
        raise SystemExit("TINY_AGENT_EXTRA_BODY must be a JSON object")
    return body


EXTRA_BODY = _parse_extra_body(_env("TINY_AGENT_EXTRA_BODY", "{}"))


def _adaptive_pressure_ratio(ctx: int) -> float:
    """Choose the pressure threshold dynamically by context size.

    Large contexts reserve an ~8192-token buffer; small contexts reserve at least 35%;
    the threshold is clamped to [0.5, 0.85] — avoiding premature warnings at 50K and sudden blowups on small contexts.
    """
    if ctx <= 0:
        return 0.8
    buffer_ratio = 8192 / ctx
    ratio = 1 - min(buffer_ratio, 0.5)
    return max(0.5, min(0.80, ratio))


PRESSURE_RATIO = _adaptive_pressure_ratio(CTX_BUDGET)

SNAPSHOT_COMPLETE_MARKER = "SNAPSHOT_COMPLETE"

COMPACT_PROMPT = (
    "The context is nearly full. Provide a comprehensive state snapshot in your response. "
    "Do not call any tools; I will save your response to NOTES.md automatically. "
    "Start with a short handoff: goal, current step, unresolved user corrections, next step, "
    "and evidence paths; then add detailed appendix sections. "
    "Include: (1) overall task and current status, "
    "(2) key facts and exact numbers with source file paths, "
    "(3) decisions already made, "
    "(4) files created or modified, "
    "(5) remaining work and concrete next steps. "
    "Be detailed, not terse. A fresh session must be able to continue from this summary "
    "without re-reading all prior files. "
    f"End with the exact final line {SNAPSHOT_COMPLETE_MARKER}."
)

COMPACT_RETRY_PROMPT = (
    "Your snapshot was empty, truncated, or missing its completion marker. "
    "Provide the complete state snapshot as plain text now, starting with the short handoff "
    f"and ending with the exact final line {SNAPSHOT_COMPLETE_MARKER}."
)


def _snapshot_finish_problem(content: str, finish_reason: str | None) -> str | None:
    """Validate snapshot publishability; when finish_reason is missing but the stream ended cleanly, the completion marker is accepted."""
    if finish_reason == "length":
        return "output truncated (finish_reason=length)"
    if not content.strip():
        return "empty reply"
    if not content.rstrip().endswith(SNAPSHOT_COMPLETE_MARKER):
        return f"missing completion marker {SNAPSHOT_COMPLETE_MARKER}"
    return None


def _trim_notes_for_resume(notes: str, max_chars: int) -> str:
    """When squeezing long notes into the resume budget, keep the head handoff and the tail next-steps, explicitly eliding the middle."""
    if len(notes) <= max_chars:
        return notes
    marker = "\n…[NOTES.md middle omitted]…\n"
    if max_chars <= len(marker) + 2:
        return notes[:max_chars]
    head_len = (max_chars - len(marker)) * 3 // 4
    tail_len = max_chars - len(marker) - head_len
    return notes[:head_len] + marker + notes[-tail_len:]

CONTEXT_PRESSURE_MSG = (
    "<context-pressure>Context is nearly full. "
    "If the current step is quick, finish it first, then run /compact to summarize the state into NOTES.md and start a fresh session.</context-pressure>"
)

# status bar dynamic data
_STATUS: dict = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "messages": 0,
                 "total_rounds": 0, "total_calls": 0, "total_prompt": 0, "total_completion": 0, "total_cached": 0}


def _adopt_run_usage(status: dict, usage: dict) -> None:
    """Accumulate round-level usage into the given status dict (shared by Session.status and the module-level _STATUS)."""
    status["total_rounds"] = status.get("total_rounds", 0) + 1
    status["total_calls"] = status.get("total_calls", 0) + int(usage.get("steps") or 0)
    status["total_prompt"] = status.get("total_prompt", 0) + int(usage.get("prompt") or 0)
    status["total_completion"] = status.get("total_completion", 0) + int(usage.get("completion") or 0)
    status["total_cached"] = status.get("total_cached", 0) + int(usage.get("cached") or 0)


def _bottom_toolbar() -> str:
    """prompt_toolkit bottom toolbar: model / ctx / usage / message count."""
    pt = _STATUS.get("prompt_tokens", 0)
    ct = _STATUS.get("completion_tokens", 0)
    cached = _STATUS.get("cached_tokens", 0)
    nmsg = _STATUS.get("messages", 0)
    used = pt / CTX_BUDGET if CTX_BUDGET else 0
    cache_pct = cached / pt if pt else 0
    return f" {MODEL} | ctx={CTX_BUDGET} | used={pt}/{CTX_BUDGET} ({used:.0%}) | cache={cache_pct:.0%} | out={ct} | msgs={nmsg} "


_ANSI_STYLES = {
    "dim": "2", "warn": "33", "err": "31",
    "tool": "36", "user": "33", "agent": "32", "ok": "32",
}


class IO:
    """Input/output abstraction. Default implementation = line-mode terminal (print/stdout).

    - write/delta: synchronous output methods (repl_loop and UI share one loop, called directly, no thread bridge)
    - read_input/read_paste: async, blocking on user input
    - current_turn: the asyncio.Task of the currently interruptible task in repl_loop (turn or !cmd);
      interrupt() cancels it — Ctrl+C interrupting a turn is implemented this way
    - take_steers: drain user steering messages queued during a run (always empty in line mode; implemented by WebIO in web mode)
    """


    def __init__(self) -> None:
        self.current_turn: asyncio.Task | None = None
        self._steers: list = []  # steering queued during runs; always empty in line mode (no add_steer caller); web rewrites it as session-owned via WebIO

    def write(self, text: str = "", style: str = "") -> None:
        code = _ANSI_STYLES.get(style)
        print(f"\033[{code}m{text}\033[0m" if code else text)

    def delta(self, text: str, kind: str = "content") -> None:
        if kind == "reasoning":
            sys.stdout.write(f"\033[2m{text}\033[0m")
        else:
            sys.stdout.write(text)
        sys.stdout.flush()

    def delta_end(self) -> None:
        """A streaming message ended (no-op in line mode, reserved for future frontends)."""

    def settle_delta(self, route: str = "stdout") -> None:
        """A streamed assistant message settled — route its text now: "stdout" = this was the
        turn's final answer; "stderr" = intermediate narration (tool rounds follow, or partial
        text from a failed/truncated/interrupted stream); "drop" = internal text (the compact
        snapshot lands in NOTES.md, never user output). Line mode streams straight through, so
        nothing is buffered and this is a no-op; only buffering frontends (PrintIO) implement it."""

    def shows_reasoning(self) -> bool:
        return SHOW_REASONING

    async def read_input(self) -> str:
        raise NotImplementedError

    async def read_paste(self) -> str:
        return _read_paste_lines()

    def take_steers(self) -> list[str]:
        steers, self._steers = self._steers, []
        return steers

    def pending_steers(self) -> int:
        return len(self._steers)

    def add_steer(self, text: str) -> None:
        self._steers.append(text)

    def set_running(self, flag: bool) -> None:
        """Turn start/end (no-op in line mode, reserved for future frontends)."""

    def interrupt(self) -> None:
        """Cancel the current interruptible task (Ctrl+C; in line mode the loop driver layer does the same)."""
        t = self.current_turn
        if t is not None and not t.done():
            t.cancel()

    def shutdown(self) -> None:
        """Teardown on exit (no persistent resources in line mode; reserved for future frontends)."""


class TerminalIO(IO):
    """Line-mode IO: prompt_toolkit prompt when idle (with bottom_toolbar), bare input as fallback.

    Route C: **no** resident prompt while a turn runs — streaming output writes straight to stdout,
    no patch_stdout, no buffering, no UI redraws: realtime half-lines, zero flicker, native
    scrollback/select-copy/ANSI colors all preserved. The cost: no input during a turn — "steering" =
    Ctrl+C interrupting the current round (run_turn backfills interrupted pseudo-results for unfinished tool_calls,
    _run_shell kills the whole bash process group, output already produced is retained), then continue as a normal message;
    queued steering during runs is only available in web mode (WebIO.take_steers).
    """

    def __init__(self, prompt_fn=None, prompt_afn=None) -> None:
        super().__init__()
        self._prompt = prompt_fn        # bare input() fallback
        self._prompt_async = prompt_afn  # prompt_toolkit
        # the idle prompt is raw-mode-managed by prompt_toolkit; but after prompt_async ends the terminal
        # **stays in raw** (ISIG=off) — during a turn Ctrl+C is just dead bytes nobody reads,
        # never becoming SIGINT. set_running(True) returns the terminal to cooked mode so the signal
        # chain works (Ctrl+C → SIGINT → drive() cancels the current round).
        self._cooked = None
        if termios is not None and sys.stdin.isatty():
            try:
                self._cooked = termios.tcgetattr(0)
            except Exception:
                self._cooked = None

    def set_running(self, flag: bool) -> None:
        if flag and self._cooked is not None:
            try:
                termios.tcsetattr(0, termios.TCSADRAIN, self._cooked)
            except Exception:
                pass

    async def read_input(self) -> str:
        """Called only when idle: blocks for one input line. Ctrl+C / Ctrl+D = exit."""
        if self._prompt_async is not None:
            try:
                return await self._prompt_async("you> ")
            except KeyboardInterrupt:
                raise EOFError  # Ctrl+C at prompt = exit (preserving original semantics)
        try:
            return self._prompt("you> ")  # blocks the loop; nothing else on the loop while idle
        except KeyboardInterrupt:
            raise EOFError

    def shutdown(self) -> None:
        """Exit teardown (line mode has no persistent resources; reserved for future frontends)."""


class PrintIO(IO):
    """Non-interactive `-p` output: stdout carries only the turn's final answer.

    Assistant text is buffered per streamed message and routed when it settles (settle_delta):
    the final answer → stdout; intermediate narration (rounds followed by tool calls, partial
    text from failed/truncated/interrupted streams) → stderr, so a human watcher still sees
    progress while scripts get a clean stdout; compact snapshot text → dropped (internal state,
    persisted to NOTES.md, never script output). Operational `write()` chatter is dropped;
    warnings/errors go to stderr. Reasoning is never rendered in print mode.
    """

    def __init__(self) -> None:
        super().__init__()
        self._pending: list[str] = []  # content deltas buffered until the message settles

    def write(self, text: str = "", style: str = "") -> None:
        if style in ("err", "warn") and text:
            print(text, file=sys.stderr)

    def delta(self, text: str, kind: str = "content") -> None:
        if kind == "reasoning":
            return
        self._pending.append(text)

    def settle_delta(self, route: str = "stdout") -> None:
        text = "".join(self._pending)
        self._pending.clear()
        if not text or route == "drop":
            return
        stream = sys.stdout if route == "stdout" else sys.stderr
        stream.write(text)
        stream.flush()

    def shutdown(self) -> None:
        """Teardown backstop: text still pending means the turn died in an unhandled window —
        keep it visible on stderr rather than silently losing output already produced."""
        if self._pending:
            sys.stderr.write("".join(self._pending))
            sys.stderr.flush()
            self._pending.clear()

    def shows_reasoning(self) -> bool:
        return False


def _fixed_history_view(messages: list, io: IO) -> list:
    """Return the send-view with broken arguments repaired; returns input unchanged when fine (zero-copy).

    llama-server parses every assistant tool_call's arguments in the request to feed the chat
    template; when generation is truncated (giant write_file args hitting the output cap), half JSON
    stays in history and makes **every** subsequent request die the same 500 at the same column —
    regardless of whether the current request carries tools. Repair only in the send-view: the original log
    and in-memory history objects stay as-is, so audit can see the truncation that really happened.
    """
    def _replacement(args):
        """Return None if arguments are valid; otherwise the repaired string."""
        if isinstance(args, str):
            try:
                json.loads(args)
                return None
            except json.JSONDecodeError:
                return "{}"
        if args is None:
            return "{}"
        return json.dumps(args, ensure_ascii=False)  # the server occasionally returns an already-parsed object

    # image_ref → image_url data URL: logs/memory hold stable references, expanded from disk only at send time;
    # missing attachments degrade to a visible text marker instead of crashing the whole request
    def _expand_images(m):
        c = m.get("content")
        if not isinstance(c, list) or not any(isinstance(p, dict) and p.get("type") == "image_ref" for p in c):
            return m, False
        parts = []
        changed = False
        for p in c:
            if not (isinstance(p, dict) and p.get("type") == "image_ref"):
                parts.append(p)
                continue
            changed = True
            ref = p.get("image_ref") or {}
            stored = ref.get("path", "")
            try:
                url = tools.image_data_url(stored)
                parts.append({"type": "image_url", "image_url": {"url": url}})
            except (OSError, ValueError) as e:
                parts.append({"type": "text",
                              "text": f"[attachment missing: {stored} ({e}); image content unavailable — confirm with the user first]"})
        return {**m, "content": parts}, changed

    expanded = False
    view_messages = []
    for m in messages:
        nm, ch = _expand_images(m)
        expanded = expanded or ch
        view_messages.append(nm)
    if expanded:
        messages = view_messages

    broken: set[int] = set()
    for i, m in enumerate(messages):
        for tc in m.get("tool_calls") or []:
            if _replacement((tc.get("function") or {}).get("arguments")) is not None:
                broken.add(i)
                break
    if not broken:
        return messages
    view = list(messages)
    fixed = 0
    for i in sorted(broken):
        m = dict(view[i])
        new_tcs = []
        for tc in m.get("tool_calls") or []:
            fn = dict(tc.get("function") or {})
            repl = _replacement(fn.get("arguments"))
            if repl is not None:
                fn["arguments"] = repl
                fixed += 1
            new_tcs.append({**tc, "function": fn})
        m["tool_calls"] = new_tcs
        view[i] = m
    io.write(f"  [send view: repaired broken arguments in {fixed} historical tool_call(s); original log unchanged]", "warn")
    return view


def _is_openrouter_endpoint() -> bool:
    host = urllib.parse.urlparse(BASE_URL).hostname or ""
    return host == "openrouter.ai" or host.endswith(".openrouter.ai")


def _normalize_reasoning_details(details: list) -> list:
    normalized = []
    for detail in details:
        if isinstance(detail, dict):
            normalized.append(detail)
        elif callable(getattr(detail, "model_dump", None)):
            normalized.append(detail.model_dump(exclude_unset=True))
        elif callable(getattr(detail, "dict", None)):
            normalized.append(detail.dict(exclude_unset=True))
        elif hasattr(detail, "__dict__"):
            normalized.append(vars(detail))
        else:
            normalized.append(detail)
    return normalized


async def stream_step(client: AsyncOpenAI, messages: list, io: IO, with_tools: bool = True, model: str | None = None,
                      emit=None) -> tuple[dict, dict | None, str | None]:
    """Run one streaming LLM step, return (assistant message dict, usage dict, finish_reason; usage=None on API error).

    usage dict: {prompt, completion, cached, reasoning}, missing fields are 0.
    with_tools=False sends no tools (for compact snapshots): the model can only reply plain text,
    and the server won't try to parse tool-call JSON — giant write_file args truncation means 500.
    Cancellation is injected as CancelledError at await points via task.cancel(); partial streamed messages are not persisted.
    """
    try:
        stream = await client.chat.completions.create(
            model=model or MODEL,
            messages=_fixed_history_view(messages, io),
            stream=True,
            stream_options={"include_usage": True},
            extra_body=EXTRA_BODY,
            **({"tools": tools.TOOLS_SPEC} if with_tools else {}),
        )
        content = ""
        reasoning = ""
        reasoning_fields: set[str] = set()
        reasoning_details: list = []
        printed_content_after_reasoning = False
        tool_calls: dict[int, dict] = {}  # index → {id, name, arguments}
        usage: dict = {"prompt": 0, "completion": 0, "cached": 0, "reasoning": 0}
        finish_reason: str | None = None
        try:
            async for chunk in stream:
                if chunk.usage:
                    u = chunk.usage
                    usage["prompt"] = u.prompt_tokens or 0
                    usage["completion"] = u.completion_tokens or 0
                    ptd = getattr(u, "prompt_tokens_details", None)
                    if ptd is not None:
                        usage["cached"] = getattr(ptd, "cached_tokens", 0) or 0
                    ctd = getattr(u, "completion_tokens_details", None)
                    if ctd is not None:
                        usage["reasoning"] = getattr(ctd, "reasoning_tokens", 0) or 0
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                reason = getattr(choice, "finish_reason", None)
                if reason:
                    finish_reason = reason
                delta = choice.delta
                if delta is None:
                    continue
                # reasoning content: field names differ across backends. Official Chinese APIs use reasoning_content,
                # OpenRouter uses reasoning or reasoning_details.
                # the official openai SDK drops unknown fields, so extract from the raw chunk object as fallback.
                extra = getattr(delta, "model_extra", None) or {}
                rc = None
                reasoning_field = None
                for field in ("reasoning_content", "reasoning"):
                    rc = getattr(delta, field, None) or extra.get(field)
                    if rc:
                        reasoning_field = field
                        break
                # last fallback: OpenRouter's reasoning_details[] (some providers only give structured blocks)
                rd = extra.get("reasoning_details") or getattr(delta, "reasoning_details", None) or []
                if isinstance(rd, list):
                    rd = _normalize_reasoning_details(rd)
                    reasoning_details.extend(rd)
                    if not rc:
                        rc = "".join(
                            detail.get("text", "") if detail.get("type") == "reasoning.text"
                            else detail.get("summary", "") if detail.get("type") == "reasoning.summary"
                            else ""
                            for detail in rd if isinstance(detail, dict)
                        ) or None
                if rc:
                    reasoning += rc
                    if reasoning_field:
                        reasoning_fields.add(reasoning_field)
                    if emit:
                        emit("reasoning_delta", text=rc)
                    if io.shows_reasoning():
                        io.delta(rc, "reasoning")
                if delta.content:
                    if reasoning and io.shows_reasoning() and not printed_content_after_reasoning:
                        io.delta("\n")  # newline separating reasoning from body text (only once)
                        printed_content_after_reasoning = True
                    content += delta.content
                    if emit:
                        emit("text_delta", text=delta.content)
                    io.delta(delta.content)
                for tc in delta.tool_calls or []:
                    slot = tool_calls.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
                    if tc.id:
                        slot["id"] = tc.id
                    if tc.function:
                        if tc.function.name:
                            slot["name"] = tc.function.name
                        if tc.function.arguments:
                            slot["arguments"] += tc.function.arguments
            if content:
                io.delta("\n")
        except (asyncio.CancelledError, KeyboardInterrupt):
            try:
                await stream.close()
            except Exception:
                pass
            raise
    except APIError as e:
        err = f"{type(e).__name__}: {e}"
        if len(err) > 300:
            err = err[:300] + "…"
        io.write(f"  [LLM error: {err}]", "err")
        return {"role": "assistant", "content": f"Error: {err}"}, None, None
    finally:
        io.delta_end()

    msg: dict = {"role": "assistant", "content": content or None}
    if reasoning_details and _is_openrouter_endpoint():
        msg["reasoning_details"] = reasoning_details
    elif reasoning:
        if "reasoning_content" in reasoning_fields:
            msg["reasoning_content"] = reasoning
        elif "reasoning" in reasoning_fields or _is_openrouter_endpoint():
            msg["reasoning"] = reasoning
        elif reasoning_details:
            msg["reasoning_details"] = reasoning_details
    elif reasoning_details:
        msg["reasoning_details"] = reasoning_details
    if tool_calls:
        msg["tool_calls"] = [
            {
                "id": tc["id"] or f"call_{i}",
                "type": "function",
                "function": {"name": tc["name"], "arguments": tc["arguments"]},
            }
            for i, tc in sorted(tool_calls.items())
        ]
    return msg, usage, finish_reason



class _DepthFallbackNS:
    subagent_depth = 0


_DepthFallback = _DepthFallbackNS()


class Session:
    """All persistent state of one project session: root / model config / message history / log / status statistics.

    CLI single-session use has exactly one instance; hosts (tests, Web UI) may hold several in parallel,
    each with an independent root — tool-call relative paths and overflow directories belong to their own project.
    """

    def __init__(self, root: str | None = None, model: str | None = None,
                 ctx_budget: int | None = None, logger: "SessionLogger | None" = None):
        self.root = os.path.abspath(root or os.getcwd())
        self.model = model if model is not None else MODEL
        self.ctx_budget = ctx_budget if ctx_budget is not None else CTX_BUDGET
        self.messages: list = []
        self.logger = logger
        self.status: dict = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "messages": 0,
                             "total_rounds": 0, "total_calls": 0, "total_prompt": 0, "total_completion": 0, "total_cached": 0}
        self.last_run: dict | None = None  # snapshot of the last round's run_usage (for UI live readings)
        self._steers: list = []  # steering queued during runs; owned by the session (anti cross-session resurrection), injected at boundaries, backstopped into the ledger at teardown
        self.subagent_depth = 0
        self.subscribers: list = []  # event subscribers (host/Web UI); the core only emits structured events
        self.run: "Run | None" = None  # currently active Run

    def adopt_run_usage(self, usage: dict) -> None:
        """Persist round-level usage: last_run feeds UI live readings, total_* are session totals.

        load/resume scenarios are recomputed from file by restore_usage_from_file, not accumulated round by round here."""
        self.last_run = dict(usage)
        _adopt_run_usage(self.status, usage)

    def restore_usage_from_file(self, path: str) -> None:
        """Restore usage state from the session file after load: round-level totals (total_*) + last-step snapshot (prompt/cached_tokens).

        The last-step snapshot is the data source for the ring water level and Last LLM Call; it must be restored from file after restart/session switch,
        otherwise it shows 0; zeroed before accumulating, safe to call repeatedly; missing file/corrupt lines silently skipped (statistics never block restoration)."""
        try:
            steps, runs = SessionLogger.load_usages(path)
        except (OSError, ValueError):
            return
        for k in ("total_rounds", "total_calls", "total_prompt", "total_completion", "total_cached"):
            self.status[k] = 0
        for u in runs.values():
            self.adopt_run_usage(u)
        if steps:
            last = steps[max(steps)]
            self.status["prompt_tokens"] = int(last.get("prompt") or 0)
            self.status["completion_tokens"] = int(last.get("completion") or 0)
            self.status["cached_tokens"] = int(last.get("cached") or 0)
        self.status["messages"] = len(self.messages)

    def add_steer(self, text: str) -> None:
        self._steers.append(text)

    def pending_steers(self) -> int:
        return len(self._steers)

    def take_steers(self) -> list:
        steers, self._steers = self._steers, []
        return steers


class Run:
    """Transient state of one run (run_turn): cancellation, repeat counts, pressure flags.

    Attached to the session for interruption/query; at most one active Run per root at a time.
    """

    def __init__(self, session: Session):
        self.session = session
        self.repeat_counts: Counter = Counter()
        self.pressure_warned = False
        self.cancelled = False
        self.run_id = uuid.uuid4().hex[:12]
        self.seq = 0
        self._ended = False
        # round-level usage summary: footer semantics = the accumulation of all LLM steps this round (
        # each step resends the context, so "in" is the cumulative billing measure); ctx takes the last step = current context water level
        self.t0 = time.time()
        self.steps = 0
        self.sum_prompt = self.sum_completion = self.sum_cached = self.sum_reasoning = 0
        self.last_prompt = 0
        self.estimated_any = False
        self.model = session.model

    def usage_snapshot(self) -> dict:
        return {
            "model": self.model, "steps": self.steps,
            "prompt": self.sum_prompt, "completion": self.sum_completion,
            "cached": self.sum_cached, "reasoning": self.sum_reasoning,
            "ctx": self.last_prompt, "ctx_budget": self.session.ctx_budget,
            "estimated": self.estimated_any,
            "dur": round(time.time() - self.t0, 1),
            "msg_index": len(self.session.messages) - 1,
        }

    def emit(self, type: str, **data) -> dict:
        """Emit a structured event: run_id/seq envelope + typed payload.

        Subscribers are host code; one crashing must not break the run, but errors must stay visible —
        swallowing exceptions makes the Web UI silently lose events, which is harder to debug than a crash.
        """
        self.seq += 1
        evt = {
            "type": type,
            "run_id": self.run_id,
            "seq": self.seq,
            "ts": time.time(),
            **data,
        }
        for sub in self.session.subscribers:
            sub(evt)
        return evt

    def finish(self, status: str, **data) -> None:
        """Single terminal state: one run emits exactly one run_end; repeat calls are no-ops.

        run_end carries the round-level usage summary and persists it — the frontend footer directly shows the round total."""
        if self._ended:
            return
        self._ended = True
        data.setdefault("usage", self.usage_snapshot())
        self.emit("run_end", status=status, **data)
        if self.session.logger:
            self.session.logger.run_usage(**self.usage_snapshot())
        self.session.adopt_run_usage(self.usage_snapshot())


_ACTIVE_RUNS: dict[str, int] = {}  # root → active run count (single event loop, no lock needed)

_PARALLEL_READ_TOOLS = frozenset({"read_file", "view_image", "web_search", "web_fetch"})

# bash write-operation blocklist: a hit forces serial execution. Better to over-judge writes than misjudge reads.
_BASH_MUTATING_RE = re.compile(
    r"\b(rm|mv|cp|mkdir|rmdir|touch|ln|chmod|chown|truncate|dd|tee|shred|patch)\b"
    r"|\bsed\b[^;|]*\s-i\b"
    r"|\b(git|svn|hg)\s+(add|commit|push|pull|merge|rebase|reset|restore|checkout|clean|apply|stash|am|cherry-pick|revert|init|clone|rm|mv)\b"
    r"|\b(apt|apt-get|dpkg|pip|pip3|uv\s+(pip|add|sync|remove)|npm|pnpm|yarn|bun|cargo\s+install|make|docker|kubectl|systemctl|service|sudo|su|wget|curl|sqlite3|psql|mysql)\b"
)


def _bash_may_write(command: str) -> bool:
    """Conservatively judge whether a bash command may have write side effects; when unsure return True."""
    # strip common "harmless" redirections first; any remaining > / >> counts as writing
    cleaned = re.sub(r"\d*>&\d|\d?>>?\s*/dev/null|&>\s*/dev/null", "", command)
    if re.search(r">>?", cleaned):
        return True
    return bool(_BASH_MUTATING_RE.search(cleaned))


def _tool_call_parallel_safe(name: str, args: dict) -> bool:
    """Whether a tool call may run in parallel with other read-only calls."""
    if name in _PARALLEL_READ_TOOLS:
        return True
    if name == "bash":
        return bool(args.get("read_only")) and not _bash_may_write(str(args.get("command", "")))
    return False


_JSON_TYPE_MAP = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "object": dict,
    "array": list,
}


def _validate_tool_args(name: str, args) -> str | None:
    """Validate tool arguments before summarizing/counting/dispatching; returns error text or None.

    Valid JSON doesn't mean valid arguments: [] throws AttributeError at summarization, {}
    throws KeyError at bash/load_skill's args[...] — and neither produces a tool receipt,
    breaking the protocol. Unknown tools are not intercepted here; run_tool reports unknown tool.
    """
    if not isinstance(args, dict):
        return f"Error: tool arguments must be a JSON object, got {type(args).__name__}."
    spec = next((t for t in tools.TOOLS_SPEC if t["function"]["name"] == name), None)
    if spec is None:
        return None
    params = spec["function"].get("parameters") or {}
    for req in params.get("required") or []:
        if req not in args:
            return f"Error: missing required argument {req!r}."
    props = params.get("properties") or {}
    for key, value in args.items():
        decl = props.get(key) or {}
        jtype = decl.get("type")
        py = _JSON_TYPE_MAP.get(jtype) if isinstance(jtype, str) else None
        if py is not None and not isinstance(value, py):
            return f"Error: argument {key!r} must be {jtype}, got {type(value).__name__}."
        # bool is an int subclass: declaring integer/number but receiving True/False is also a type error
        if jtype in ("integer", "number") and isinstance(value, bool):
            return f"Error: argument {key!r} must be {jtype}, got bool."
    return None


def _repair_missing_receipts(messages: list) -> int:
    """Backfill missing tool receipts (inserted in place), returning how many were added.

    When the process dies before receipts (kill/power loss/crash), the log has an assistant with tool_calls
    but no corresponding tool messages. On restoration they're marked "result unknown, verify first" — no automatic replay
    of write operations, and the model may not assume success. Only the in-memory view is repaired: the original log stays as-is,
    deterministically rebuilt on every load.
    """
    answered = {m.get("tool_call_id") for m in messages if m.get("role") == "tool"}
    repaired = 0
    i = 0
    while i < len(messages):
        m = messages[i]
        tcs = m.get("tool_calls") or []
        if m.get("role") != "assistant" or not tcs:
            i += 1
            continue
        j = i + 1
        while j < len(messages) and messages[j].get("role") == "tool":
            j += 1
        missing = [tc.get("id") for tc in tcs if tc.get("id") and tc.get("id") not in answered]
        for k, tc_id in enumerate(missing):
            messages.insert(j + k, {
                "role": "tool",
                "tool_call_id": tc_id,
                "content": (
                    "Error: result unknown — the process exited before this tool call was "
                    "acknowledged. Verify side effects first (whether the file/command took effect); "
                    "do not assume success, and do not blindly replay write operations."
                ),
            })
        repaired += len(missing)
        i = j + len(missing)
    return repaired


def _tool_summary(name: str, args: dict) -> str:
    """One-line readable summary of a tool call — pick the most identifying primary argument, don't dump the whole args
    (write_file content is often several KB; after JSON truncation even the path is invisible)."""
    if not isinstance(args, dict):
        return "<invalid arguments>"
    primary: str | None = None
    if name == "bash":
        primary = str(args.get("command", ""))
    elif name in ("read_file", "write_file", "edit_file"):
        p = str(args.get("path", ""))
        if name == "write_file" and isinstance(args.get("content"), str):
            p += f" ({len(args['content'])} chars)"
        elif name == "read_file":
            off, lim = args.get("offset"), args.get("limit")
            if off or lim:
                p += f" (offset={off or 1}, limit={lim or 'default'})"
        primary = p
    elif name == "web_search":
        primary = str(args.get("query", ""))
    elif name == "web_fetch":
        primary = str(args.get("url", ""))
    elif name == "view_image":
        primary = str(args.get("image_path", ""))
    elif name == "load_skill":
        primary = str(args.get("name", ""))
    elif name == "spawn_subagent":
        primary = str(args.get("task", ""))
    if primary is None:
        full = json.dumps(args, ensure_ascii=False, sort_keys=True)
        primary = full
    primary = " ".join(primary.split())  # collapse newlines/multi-spaces in commands
    return primary if len(primary) <= 120 else primary[:120] + "…"


async def _dispatch_tool(client: AsyncOpenAI, name: str, args: dict, io: IO | None = None,
                          session: "Session | None" = None) -> str | list:
    """Execute a single tool call; agent-layer-specific tools are intercepted here.

    Blocking tools (files/network/images) go to the default executor off the loop;
    bash uses a real async subprocess, killed on cancellation.
    session provides the project root: relative paths resolve in it; without session, falls back to process cwd.
    """
    root = session.root if session else None
    if name == "load_skill":
        return _load_skill(args["name"])
    if name == "spawn_subagent":
        return await _spawn_subagent(client, args["task"], args.get("context", ""), io or IO(), session)
    if name == "bash":
        return await tools.run_bash(args["command"], cwd=root)
    return await asyncio.to_thread(tools.run_tool, name, args, root)


def _estimate_tokens(messages: list) -> int:
    """Roughly estimate request tokens (fallback when no usage): Chinese-heavy text at ~3 chars/token.

    Only for pressure judgment and status display, not precise billing; images use a fixed rough estimate.
    """
    total = 0
    for m in messages:
        total += 4
        c = m.get("content")
        if isinstance(c, str):
            total += len(c) // 3 + 1
        elif isinstance(c, list):
            for p in c:
                if not isinstance(p, dict):
                    continue
                if p.get("type") == "text":
                    total += len(p.get("text", "")) // 3 + 1
                elif p.get("type") in ("image_url", "image_ref"):
                    total += 1100  # rough visual token estimate
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            total += (len(fn.get("name") or "") + len(fn.get("arguments") or "")) // 3 + 6
    return total


def _result_size(r) -> int:
    if isinstance(r, str):
        return len(r)
    if isinstance(r, list):
        return sum(len(p.get("text", "")) for p in r if isinstance(p, dict) and p.get("type") == "text")
    return 0


def _enforce_batch_budget(results: list, io: IO) -> list:
    """Hard budget for a whole batch of tool results: on overflow, iteratively shorten the longest results not yet in history.

    Shortening spills full text via cap_output so originals are retrievable; existing history prefixes untouched.
    Multimodal results (image data URLs) don't participate in shortening.
    """
    total = sum(_result_size(r) for r in results)
    if total <= TOOL_BATCH_MAX_CHARS or len(results) == 0:
        return results
    out = list(results)
    floor = 500
    shrunk = 0
    while sum(_result_size(r) for r in out) > TOOL_BATCH_MAX_CHARS:
        idx = max(range(len(out)), key=lambda i: _result_size(out[i]))
        if not isinstance(out[idx], str) or _result_size(out[idx]) <= floor:
            break
        target = max(_result_size(out[idx]) // 2, floor)
        out[idx] = tools.cap_output(out[idx], target, "tool")
        shrunk += 1
    if shrunk:
        io.write(f"  [batch results exceed {TOOL_BATCH_MAX_CHARS}-char budget: shrunk {shrunk}, full text saved to overflow files]", "dim")
    return out


async def _run_tool_calls(client: AsyncOpenAI, tcs: list, tool_repeat_counts: Counter, append_result, io: IO | None = None,
                          session: "Session | None" = None) -> str:
    """Execute one round of tool calls.

    When all are parallelizable (naturally read-only tools, or bash read_only=true passing the blocklist), use
    asyncio.gather; results are still appended in original tool_calls order;
    any write operation or JSON parse failure makes the whole batch serial.

    On cancellation (CancelledError/Ctrl+C), every unfinished tool_call_id gets an
    "interrupted" result — otherwise the assistant message carries tool_calls without
    corresponding tool messages, breaking the protocol. Returns "ok" | "runaway" | "interrupted".
    """
    io = io or IO()
    runaway = False
    interrupted = False
    parsed: list[tuple[str, str, dict | None, str | None]] = []  # id, name, args, predetermined error
    results: list = []
    try:
        for tc in tcs:
            name = tc["function"]["name"]
            try:
                args = json.loads(tc["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                parsed.append((tc["id"], name, None,
                               "Error: tool arguments were not valid JSON. Retry with valid JSON."))
                continue
            err = _validate_tool_args(name, args)
            if err is not None:
                io.write(f"  → {name} [invalid arguments: {err}]", "tool")
                parsed.append((tc["id"], name, None, err))
                continue
            full = json.dumps(args, ensure_ascii=False, sort_keys=True)
            io.write(f"  → {name} {_tool_summary(name, args)}", "tool")
            key = name + "\x00" + full
            tool_repeat_counts[key] += 1
            if REPEAT_LIMIT > 0 and tool_repeat_counts[key] >= REPEAT_LIMIT:
                # repeats are intercepted before execution: write operations must not side-effect first and stop later
                runaway = True
                parsed.append((tc["id"], name, None,
                               f"Error: blocked — identical {name} call repeated "
                               f"{tool_repeat_counts[key]} times in this turn; not executed."))
                continue
            parsed.append((tc["id"], name, args, None))

        if len(parsed) > 1 and all(a is not None and e is None and _tool_call_parallel_safe(n, a) for _, n, a, e in parsed):
            io.write(f"  [{len(parsed)} read-only calls running in parallel]", "dim")
            tasks = [asyncio.ensure_future(_guarded(_run_one(client, n, a, io, session, tc_id))) for tc_id, n, a, _e in parsed]
            try:
                results = list(await asyncio.gather(*tasks))
            except (asyncio.CancelledError, KeyboardInterrupt):
                for t in tasks:
                    t.cancel()
                # wait for subtask teardown (subprocess kill+reap); completed ones keep real results
                await asyncio.gather(*tasks, return_exceptions=True)
                results = [
                    t.result() if t.done() and not t.cancelled() and t.exception() is None
                    else "Error: interrupted by user."
                    for t in tasks
                ]
                raise
        else:
            for tc_id, n, a, err in parsed:
                results.append(err if err is not None else await _run_one(client, n, a, io, session, tc_id))
    except (asyncio.CancelledError, KeyboardInterrupt):
        interrupted = True
    # backfill: interruption mid-parse (parsed didn't cover all tcs) or mid-execution (insufficient results)
    for tc in tcs[len(parsed):]:
        parsed.append((tc["id"], tc["function"]["name"], None, None))
    while len(results) < len(parsed):
        results.append("Error: interrupted by user.")
    results = _enforce_batch_budget(results, io)
    for (tc_id, _n, _a, _e), result in zip(parsed, results):
        append_result({"role": "tool", "tool_call_id": tc_id, "content": result})
    return "interrupted" if interrupted else ("runaway" if runaway else "ok")


_DELIVERING_TOOLS = {"write_file": "path", "edit_file": "path"}


async def _run_one(client: AsyncOpenAI, name: str, args: dict, io: IO,
                   session: "Session | None" = None, tool_call_id: str | None = None) -> str | list:
    """Crash isolation for a single tool call: any non-cancellation exception becomes an Error receipt.

    Valid JSON/valid arguments don't mean no crash (missing dependency, OSError, library-internal assert);
    one call crashing must not take down the whole batch's receipts — otherwise successful writes have no proof,
    and restoration can't tell "written" from "not written".

    With an active Run, tool_start/tool_end events are emitted; successful write-type tools append file_delivered.
    """
    run = session.run if session else None

    def emit(type_, **data):
        if run:
            run.emit(type_, tool_call_id=tool_call_id, name=name, **data)

    emit("tool_start")
    root_early = session.root if session else None
    bash_before = deliverables.snapshot_mtimes(root_early) if name == "bash" and root_early else None
    try:
        result = await _dispatch_tool(client, name, args, io, session)
    except (asyncio.CancelledError, KeyboardInterrupt):
        emit("tool_end", error="interrupted")
        raise
    except Exception as e:  # noqa: BLE001
        result = f"Error: tool crashed: {type(e).__name__}: {e}"
    is_error = isinstance(result, str) and result.startswith("Error")
    emit("tool_end", error=is_error or None,
         result_preview=(result[:200] if isinstance(result, str) else "[structured content]"))
    root = session.root if session else None
    if not is_error and isinstance(result, str) and root and name in _DELIVERING_TOOLS:
        path = args.get(_DELIVERING_TOOLS[name])
        if path:
            _register_deliverable(root, path, name, run, io)
    if not is_error and name == "bash" and root_early and bash_before is not None:
        # artifacts generated by scripts have no write receipt: before/after snapshot diff brackets files created/modified within this command's window
        for entry in deliverables.register_scan(root_early, bash_before, run.run_id if run else None):
            if run:
                run.emit("file_delivered", path=entry["original_path"], tool="bash",
                         ref=entry["ref"], version=entry["version"])
    return result


def _register_deliverable(root: str, path: str, tool: str, run: "Run | None", io: IO) -> None:
    """Register the write tool's artifact and emit file_delivered; registration failure is visible but doesn't affect the tool result."""
    try:
        entry = deliverables.register(root, tools._resolve(path, root), source=tool,
                                      run_id=run.run_id if run else None)
    except OSError as e:
        io.write(f"  [deliverable registration failed: {path}: {e}]", "warn")
        return
    if run:
        run.emit("file_delivered", path=entry["original_path"], tool=tool,
                 ref=entry["ref"], version=entry["version"])


async def _spawn_subagent(client: AsyncOpenAI, task: str, context: str = "", io: IO | None = None,
                          session: "Session | None" = None) -> str:
    """Run a sub-task with a fresh context, return the result."""
    depth_owner = session if session is not None else _DepthFallback
    if depth_owner.subagent_depth >= 1:
        return "Error: sub-agent cannot spawn another sub-agent."
    io = io or IO()
    depth_owner.subagent_depth += 1
    try:
        sub_sys = (
            "You are a sub-agent for a larger task. Complete the assigned sub-task "
            "and return a concise summary of results. Do not ask questions. "
            "Use tools to gather information, then provide the final result."
        )
        sub_msgs = [{"role": "system", "content": sub_sys}]
        if context:
            sub_msgs.append({"role": "user", "content": f"Context:\n{context}"})
        sub_msgs.append({"role": "user", "content": task})

        repeat_counts: Counter = Counter()
        for _ in range(30):
            msg, _usage, _finish_reason = await stream_step(client, sub_msgs, io)
            io.settle_delta("stderr")  # sub-agent text is process material for the main agent, never the user's answer (stdout stays final-answer-only in print mode)
            sub_msgs.append(msg)
            if not msg.get("tool_calls"):
                return msg.get("content") or "(no content)"
            status = await _run_tool_calls(client, msg["tool_calls"], repeat_counts, sub_msgs.append, io, session)
            if status == "interrupted":
                raise asyncio.CancelledError  # propagates to the main agent's _run_tool_calls, stopping the whole turn
            if status == "runaway":
                return "(sub-agent stopped: repeated identical tool calls)"
        return "(sub-agent reached iteration limit)"
    finally:
        depth_owner.subagent_depth -= 1


def _store_attachment(path: str, root: str) -> str:
    """Copy user-referenced images into <root>/.tiny-agent/attachments/ (content-addressed, deduplicated).

    Returns the stored absolute path. History stays restorable after the original file is moved/deleted;
    content addressing → repeated references to the same image cost one copy.
    """
    import hashlib
    import shutil
    with open(path, "rb") as f:
        data = f.read()
    sha = hashlib.sha256(data).hexdigest()[:16]
    directory = os.path.join(root, ".tiny-agent", "attachments")
    os.makedirs(directory, exist_ok=True)
    dest = os.path.join(directory, f"{sha}-{os.path.basename(path)}")
    if not os.path.isfile(dest):
        tmp = dest + ".tmp"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, dest)
    return dest


def _build_user_message(user_input: str, root: str | None = None) -> dict:
    """Parse image paths in user input, processing into multimodal messages or text descriptions per configuration.

    With root given (multimodal): images are copied into attachments, messages hold stable image_ref references —
    logs/memory carry no big base64; the send-view reconstitutes data URLs in _fixed_history_view.
    With root None: legacy behavior, inlining data URLs directly (compatible with session-less calls).
    """
    image_paths = tools.extract_image_paths(user_input)
    if not image_paths:
        return {"role": "user", "content": user_input}

    if MULTIMODAL:
        content = [{"type": "text", "text": user_input}]
        for _raw, path in image_paths:
            if root:
                try:
                    stored = _store_attachment(path, root)
                except OSError:
                    # unreadable files aren't stored; fall back to the inline path so image_data_url reports the same error
                    stored = None
                if stored:
                    mime = tools.image_mime(stored) if hasattr(tools, "image_mime") else "image/png"
                    content.append({
                        "type": "image_ref",
                        "image_ref": {"path": stored, "mime": mime, "source": path},
                    })
                    continue
            content.append({
                "type": "image_url",
                "image_url": {"url": tools.image_data_url(path)}
            })
        return {"role": "user", "content": content}

    return {"role": "user", "content": user_input}


async def run_turn(client: AsyncOpenAI, messages: list | None, user_input: str, logger: "SessionLogger | None" = None, io: IO | None = None, compact: bool = False,
                   session: Session | None = None) -> str:
    """Handle one user message: loop LLM → tools until the model stops calling tools.

    Returns the terminal status ("completed" | "interrupted" | "error" | "runaway" | "max_iters");
    "rejected" = refused outright because another run is active for the root, before any Run
    exists (so nothing is recorded). The returned value matches what run.finish() records, except
    the outer-cancellation path, which re-raises CancelledError (the finally block still records
    "interrupted"). Callers that only drive the REPL may ignore it.

    compact=True (/compact or context-pressure triggered): this round is a state snapshot — requested once
    without tools, the reply text lands directly in NOTES.md and ends; the model gets no chance to emit giant
    tool-call JSON (truncation would 500 the server-side parse).

    session provides state ownership: root (tool relative paths), model/budget, message history, status statistics.
    Without it, a temporary session wraps the passed messages (legacy-call compatibility; statistics land on
    the module-level _STATUS — behavior unchanged in the CLI single-session scenario).

    At most one active run per root at a time; concurrent conflicts are refused outright, never queued.

    Cancellation = task.cancel() (Ctrl+C → io.interrupt);
    steering queued mid-run from io.take_steers() is injected as normal user messages at each iteration boundary
    (line-mode IO always empty; only web-mode WebIO provides mid-run steering).
    """
    io = io or IO()
    if session is None:
        session = Session(root=getattr(logger, "project_root", None) or os.getcwd())
        if messages is not None:
            session.messages = messages
        session.status = _STATUS  # compatibility: CLI/legacy calls use module-level statistics
        session.logger = logger
    else:
        messages = session.messages
    logger = session.logger
    if messages is None:
        messages = session.messages
    if _ACTIVE_RUNS.get(session.root, 0) > 0:
        io.write(f"  [rejected: a run is already active for {session.root}; only one run per project at a time]", "warn")
        return "rejected"
    _ACTIVE_RUNS[session.root] = _ACTIVE_RUNS.get(session.root, 0) + 1
    run = Run(session)
    session.run = run
    run.emit("run_start", input_preview=user_input[:200], compact=compact)
    io.set_running(True)
    log_warned = False
    terminal = "completed"

    def append(msg: dict, injected: bool = False) -> None:
        nonlocal log_warned
        messages.append(msg)
        if logger and not logger.message(msg, injected=injected) and not log_warned:
            log_warned = True
            io.write("  [log write failed: this turn's messages were not persisted and cannot be recovered after exit]", "warn")

    tool_repeat_counts: Counter = Counter()
    pressure_warned = False
    compacting = compact  # while True: requests carry no tools, reply text goes straight to NOTES.md
    compact_tries = 0

    try:
        append(await asyncio.to_thread(_build_user_message, user_input, session.root), injected=compact)
        for _ in range(MAX_ITERS):
            if compacting:
                compact_tries += 1
                if compact_tries > AUTO_COMPACT_MAX_ITER:
                    io.write("  [compact retries exhausted; NOTES.md not written]", "warn")
                    terminal = "error"
                    return terminal

            # inject queued mid-run steering at iteration boundaries; not during compact teardown, to avoid scrambling the state snapshot
            if not compacting:
                for steer in io.take_steers():
                    append(await asyncio.to_thread(_build_user_message, steer, session.root))
                    # a big pasted steering message expands to hundreds of lines; echo keeps only head and tail, no screen flood
                    steer_lines = steer.split("\n")
                    if len(steer_lines) > 8:
                        steer_shown = "\n".join(steer_lines[:6]) + f"\n   … ({len(steer_lines)} lines)"
                    else:
                        steer_shown = steer
                    io.write(f"  ↑ [steer injected] {steer_shown}", "dim")

            pre_request_len = len(messages)
            step_t0 = time.time()
            try:
                msg, usage, finish_reason = await stream_step(client, messages, io, with_tools=not compacting,
                                                              model=session.model, emit=run.emit)
            except (asyncio.CancelledError, KeyboardInterrupt):
                terminal = "interrupted"
                io.settle_delta("stderr")  # partial text from the interrupted stream stays visible
                io.write("  [interrupted, control returned]", "warn")
                return terminal
            if usage is None:
                # API error (already printed by stream_step): pseudo Error messages don't enter the session,
                # _STATUS keeps its last value so the status bar doesn't flash 0%; during compact, retry
                io.settle_delta("drop" if compacting else "stderr")
                if compacting:
                    append({"role": "user", "content": f"The previous request failed. {COMPACT_RETRY_PROMPT}"}, injected=True)
                    continue
                terminal = "error"
                return terminal
            append(msg)
            prompt_tokens = usage["prompt"]
            completion_tokens = usage["completion"]
            estimated = False
            if prompt_tokens <= 0:
                # server doesn't return usage: use estimation for pressure judgment rather than showing 0 and pretending idle
                prompt_tokens = _estimate_tokens(messages)
                estimated = True
            session.status["prompt_tokens"] = prompt_tokens
            session.status["completion_tokens"] = completion_tokens
            session.status["cached_tokens"] = usage["cached"]
            session.status["messages"] = len(messages)

            run.emit("progress", prompt=prompt_tokens, completion=completion_tokens,
                     cached=usage["cached"], ctx_budget=session.ctx_budget, messages=len(messages))
            used = prompt_tokens / session.ctx_budget if session.ctx_budget else 0
            uncached = max(prompt_tokens - usage["cached"], 0)
            est_note = " est" if estimated else ""
            io.write(
                f"  [{time.strftime('%H:%M:%S')} ctx: {prompt_tokens}/{session.ctx_budget} = {used:.0%}{est_note}"
                f" | in {prompt_tokens} (cached {usage['cached']} + new {uncached})"
                f" | out {completion_tokens} (reasoning {usage['reasoning']} + text {completion_tokens - usage['reasoning']})]",
                "dim",
            )
            # structured usage: per-step detail persisted (collapse block/file archive); round-level summary emitted at run_end
            step_dur = round(time.time() - step_t0, 1)
            step_usage = {
                "model": session.model, "prompt": prompt_tokens,
                "completion": completion_tokens, "cached": usage["cached"],
                "reasoning": usage["reasoning"], "estimated": estimated,
                "dur": step_dur, "msg_index": len(messages) - 1,
                "ctx_budget": session.ctx_budget,
            }
            run.steps += 1
            run.sum_prompt += prompt_tokens
            run.sum_completion += completion_tokens
            run.sum_cached += usage["cached"]
            run.sum_reasoning += usage["reasoning"]
            run.last_prompt = prompt_tokens
            if estimated:
                run.estimated_any = True
            run.emit("usage", **step_usage)
            if session.logger:
                session.logger.usage(**step_usage)

            # compact: the summary is persisted to NOTES.md by us (this iteration's request carries no tools,
            # the model can only reply plain text); unfinished/truncated snapshots are only shown in terminal, never overwriting the previous version
            if compacting:
                io.settle_delta("drop")  # snapshot text is internal state (goes to NOTES.md), never script output
                content = msg.get("content") or ""
                problem = _snapshot_finish_problem(content, finish_reason)
                if problem is None:
                    result = await asyncio.to_thread(
                        tools.run_tool, "write_file", {"path": "NOTES.md", "content": content}, session.root)
                    if result.startswith("Wrote "):
                        io.write("  [compact done; NOTES.md written, /new will auto-restore it]", "warn")
                    else:
                        io.write(f"  [compact failed to write NOTES.md: {result}]", "warn")
                    return terminal
                if finish_reason == "length":
                    io.write(f"  [incomplete snapshot: {problem}; NOTES.md not overwritten]", "warn")
                    return terminal
                io.write(f"  [incomplete snapshot: {problem}; retrying]", "warn")
                append({"role": "user", "content": COMPACT_RETRY_PROMPT}, injected=True)
                continue

            if finish_reason == "length" and msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": "Error: model output truncated; tool call not executed.",
                    })
                io.write("  [model output truncated; tool call not executed; protocol repaired, control returned]", "warn")
                io.settle_delta("stderr")  # narration preceding the truncated tool calls stays visible
                terminal = "error"
                return terminal

            if not msg.get("tool_calls"):
                if not compacting and io.pending_steers():
                    # tail steering: control isn't returned; injected at the next boundary, the answer continues (answered on the spot, queue drained)
                    io.settle_delta("stderr")
                    continue
                io.settle_delta("stdout")  # this message is the turn's final answer
                return terminal  # the model returns control

            io.settle_delta("stderr")  # narration followed by tool calls: intermediate, scripts still see it on stderr
            try:
                status = await _run_tool_calls(client, msg["tool_calls"], tool_repeat_counts, append, io, session)
            except (asyncio.CancelledError, KeyboardInterrupt):
                # interruption point outside _run_tool_calls (extremely narrow window): backstop-fills dangling tool_call_ids
                answered = {m.get("tool_call_id") for m in messages if m.get("role") == "tool"}
                for tc in msg["tool_calls"]:
                    if tc["id"] not in answered:
                        append({"role": "tool", "tool_call_id": tc["id"], "content": "Error: interrupted by user."})
                status = "interrupted"
            if status == "interrupted":
                terminal = "interrupted"
                io.write("  [interrupted; unfinished tool calls marked interrupted, control returned]", "warn")
                return terminal
            if status == "runaway":
                terminal = "runaway"
                io.write(f"  [identical tool call (same arguments) repeated {REPEAT_LIMIT} times; suspected runaway, control returned]", "warn")
                return terminal

            # context pressure: project the next request — last prompt plus not-yet-counted
            # new results (tool output/steering); without usage, full re-estimation. Auto-compact or warn once, per settings
            if estimated:
                projected = _estimate_tokens(messages)
            else:
                projected = prompt_tokens + _estimate_tokens(messages[pre_request_len:])
            if session.ctx_budget and projected / session.ctx_budget >= PRESSURE_RATIO and not pressure_warned and not compacting:
                if AUTO_COMPACT:
                    compacting = True
                    append({"role": "user", "content": COMPACT_PROMPT}, injected=True)
                    io.write("  [context pressure: auto-compact triggered, state will be written to NOTES.md]", "warn")
                else:
                    pressure_warned = True
                    append({"role": "user", "content": CONTEXT_PRESSURE_MSG}, injected=True)
                    io.write("  [context pressure warning injected]", "warn")

        terminal = "max_iters"
        io.write("  [max iterations reached, control returned]", "warn")
    except (asyncio.CancelledError, KeyboardInterrupt):
        terminal = "interrupted"
        io.settle_delta("stderr")  # partial text from the interrupted turn stays visible
        raise
    finally:
        io.set_running(False)
        # backstop: leftover steering from the millisecond window between final queue check and teardown / interruption scenarios,
        # persisted as proper user messages (visible, folded into the next answer) — guaranteeing the queue is always empty between runs
        try:
            for steer in io.take_steers():
                append(_build_user_message(steer, session.root))
        except Exception as e:  # noqa: BLE001 — the backstop must not eat the run's terminal state in turn
            io.write(f"  [steer cleanup failed: {e}]", "warn")
        run.finish(terminal)
        session.run = None
        _ACTIVE_RUNS[session.root] = _ACTIVE_RUNS.get(session.root, 1) - 1
        if _ACTIVE_RUNS[session.root] <= 0:
            _ACTIVE_RUNS.pop(session.root, None)
    return terminal


async def _run_shell_direct(command: str, io: IO) -> None:
    """`!cmd`: run a shell command directly for the user; output does not enter model context.

    Difference from tools.run_bash: no truncation, no overflow file (those are for model paging),
    full output goes straight to the terminal. The cost: every `!` is a new process, cd doesn't persist across commands.
    """
    try:
        out, rc, status = await tools.run_shell_collect(command, SHELL_TIMEOUT)
    except (asyncio.CancelledError, KeyboardInterrupt):
        io.write("  [interrupted]", "warn")
        return
    except OSError as e:
        io.write(f"  [execution failed: {e}]", "err")
        return
    out = out.rstrip()
    if out:
        io.write("\n".join("  " + ln for ln in out.splitlines()))
    if status == "timeout":
        io.write(f"  [command timed out after {SHELL_TIMEOUT}s; process tree stopped]", "warn")
        return
    if not out:
        io.write("  (no output)")
    if rc != 0:
        io.write(f"  [exit code: {rc}]", "warn")


def _read_paste_lines() -> str:
    """Multi-line input mode, ended by an empty line."""
    lines = []
    print("  [paste mode, empty line to submit]")
    while True:
        try:
            line = input("... ")
        except (EOFError, KeyboardInterrupt):
            break
        if line == "":
            break
        lines.append(line)
    return "\n".join(lines)


def _echo_messages(msgs: list, last_n: int, io: IO, injected_indexes: set[int] | None = None) -> None:
    """Echo restored history: the last_n budget only counts "real messages" (user/agent text).

    Consecutive tool activity between two real messages (assistant tool_calls) collapses into one line
    "→ N tool calls (bash×3, read_file)"; auto-injected compact/resume/pressure
    user messages and tool results are neither displayed nor budgeted; system gets its own line outside the budget.
    """
    if last_n <= 0:
        return
    injected_indexes = injected_indexes or set()

    # 1) merge into display units: real entries + intervening noise (tool name sequences)
    items: list[tuple[str, object]] = []
    run: list[str] = []
    for index, m in enumerate(msgs):
        role = m.get("role")
        if role == "system":
            if run:
                items.append(("noise", run)); run = []
            items.append(("system", m))
        elif role == "user":
            text, _images, _known = _parse_content_parts(m.get("content"))
            if index in injected_indexes or _is_injected_text(text):
                continue  # mechanical injection: not displayed, not budgeted
            if not _content_display(m.get("content")):
                continue  # empty message: not displayed, not budgeted
            if run:
                items.append(("noise", run)); run = []
            items.append(("user", m))
        elif role == "assistant":
            c = m.get("content")
            if c and c.strip():
                if run:
                    items.append(("noise", run)); run = []
                items.append(("agent", m))
            run.extend(tc["function"]["name"] for tc in m.get("tool_calls") or [])
        # role == "tool": folded into the run, ignored
    if run:
        items.append(("noise", run))

    # 2) budget: the last last_n real entries (system excluded — it always displays)
    def is_counted(kind: str) -> bool:
        return kind in ("user", "agent")

    real_positions = [i for i, (k, _) in enumerate(items) if is_counted(k)]
    hidden = max(len(real_positions) - last_n, 0)
    start = real_positions[hidden] if hidden else 0
    if hidden:
        hidden_tools = sum(len(r) for k, r in items[:start] if k == "noise")
        note = f"{hidden} earlier messages omitted"
        if hidden_tools:
            note += f", {hidden_tools} tool calls"
        io.write(f"  …[{note}]…", "dim")

    def clip(s: str, n: int) -> str:
        s = s.strip()
        return s if len(s) <= n else s[:n] + "…"

    def fmt_names(names: list[str]) -> str:
        counts: dict[str, int] = {}
        for nm in names:
            counts[nm] = counts.get(nm, 0) + 1
        return ", ".join(nm if c == 1 else f"{nm}×{c}" for nm, c in counts.items())

    # 3) render
    for kind, payload in items[start:]:
        if kind == "system":
            io.write(f"  [system prompt: {len(payload.get('content') or '')} chars]", "dim")
        elif kind == "noise":
            names = payload
            io.write(f"  → {len(names)} tool call{'s' if len(names) > 1 else ''} ({fmt_names(names)})", "tool")
        elif kind == "user":
            io.write(f"  you> {clip(_content_display(payload.get('content')), 200)}", "user")
        elif kind == "agent":
            io.write(f"  agent> {clip(payload.get('content') or '', 300)}", "agent")


async def _guarded(coro):
    """KI guard at task boundaries: a KeyboardInterrupt thrown inside a coroutine ending at task top level
    gets re-thrown into the event loop by Task.__step (even coroutine excepts can't catch it); converting it
    to CancelledError inside the task unifies everything as "cancellation" semantics."""
    try:
        return await coro
    except KeyboardInterrupt:
        raise asyncio.CancelledError


async def _spawn_turn(coro, io: IO) -> str | None:
    """Wrap a piece of interruptible work (turn or !cmd) as a task attached to io.current_turn,
    giving Esc / Ctrl+C a precise cancellation target."""
    task = asyncio.ensure_future(_guarded(coro))
    io.current_turn = task
    try:
        return await task
    finally:
        io.current_turn = None


def _restore_session(target: str, logger: SessionLogger, io: IO) -> list[dict]:
    meta, restored, injected = SessionLogger.load_detailed(target)
    if not restored:
        raise ValueError("session file is empty or has an unrecognized format")
    # only the in-memory view is repaired; the original log stays as-is.
    repaired = _repair_missing_receipts(restored)
    if repaired:
        io.write(f"  [note: {repaired} tool call(s) were interrupted before their results were received;"
                 " marked as unknown; verify side effects before retrying]", "warn")
    logger.path = target
    # global ledger: restoration brings the session's working directory back to the run (legacy files without meta.root fall back to cwd)
    logger.project_root = (meta.get("root") or os.getcwd()) if isinstance(meta, dict) else os.getcwd()
    _STATUS.update(prompt_tokens=0, cached_tokens=0, messages=len(restored),
                   total_rounds=0, total_calls=0, total_prompt=0, total_completion=0, total_cached=0)
    try:
        steps, runs = SessionLogger.load_usages(target)
        for u in runs.values():
            _adopt_run_usage(_STATUS, u)
        if steps:
            last = steps[max(steps)]
            _STATUS.update(prompt_tokens=int(last.get("prompt") or 0),
                           completion_tokens=int(last.get("completion") or 0),
                           cached_tokens=int(last.get("cached") or 0))
    except (OSError, ValueError):
        pass  # statistics recomputation failure never blocks restoration; re-aligned on the next /resume or round
    io.write(f"  [restored {len(restored)} messages: {os.path.basename(target)}; recent messages echoed below]")
    _echo_messages(restored, RESUME_PRINT_N, io, injected_indexes=injected)
    if meta.get("model") and meta.get("model") != MODEL:
        io.write(f"  [note: session was created with model={meta['model']}, current={MODEL}; prefix cache may be invalidated]", "warn")
    return restored


async def repl_loop(client: AsyncOpenAI, messages: list, logger: SessionLogger, io: IO, sys_prompt: str) -> None:
    """REPL main loop: read input → dispatch command / run_turn.

    io.read_input blocks returning one input; EOFError/CancelledError = exit.
    """
    global CTX_BUDGET, MODEL, PRESSURE_RATIO
    while True:
        try:
            user_input = (await io.read_input()).strip()
        except (EOFError, KeyboardInterrupt, asyncio.CancelledError):
            io.write()
            break
        if not user_input:
            continue
        if user_input.startswith("!"):
            cmd = user_input[1:].strip()
            if cmd:
                try:
                    await _spawn_turn(_run_shell_direct(cmd, io), io)
                except (asyncio.CancelledError, KeyboardInterrupt):
                    pass
            continue
        if user_input in ("/exit", "/quit"):
            break
        if user_input == "/help":
            io.write("Commands:")
            for cmd in COMMANDS:
                io.write(f"  {cmd:<10} {COMMAND_HELP.get(cmd, '')}")
            io.write(f"  {'!cmd':<10} run a shell command directly (output does not enter the model context)")
            continue
        if user_input == "/skill" or user_input.startswith("/skill "):
            _skill_catalog()  # refresh newly added user skills without changing the current system prompt
            name = user_input[len("/skill"):].strip()
            if not name:
                if not _AVAILABLE_SKILLS:
                    io.write("  [no skills found]")
                else:
                    io.write("  Available skills (use /skill <name> to load):")
                    for skill_name, (_path, description, source) in _AVAILABLE_SKILLS.items():
                        io.write(f"  {skill_name:<24} {description} [{source}]")
                continue
            loaded = _load_skill(name)
            if loaded.startswith("Error:"):
                io.write(f"  [{loaded}]")
                continue
            messages.append({"role": "user", "content": f"User explicitly activated a skill.\n\n{loaded}"})
            logger.message(messages[-1], injected=True)
            _STATUS["messages"] = len(messages)
            io.write(f"  [skill loaded: {name}]")
            continue
        if user_input == "/status":
            io.write(f"  base={BASE_URL}  model={MODEL}  ctx={CTX_BUDGET}  pressure={PRESSURE_RATIO:.0%}  messages={len(messages)}")
            continue
        if user_input == "/detect":
            io.write("  [detect: re-detecting llama-server model & context]")
            _ctx, _model = _detect_server_props(BASE_URL)
            if _ctx is None and _model is None:
                io.write("  [detect failed, keeping current settings]")
            else:
                if _ctx is not None:
                    CTX_BUDGET = _ctx
                    PRESSURE_RATIO = _adaptive_pressure_ratio(_ctx)
                    tools.set_ctx_budget(CTX_BUDGET)
                if _model:
                    MODEL = _model
                io.write(f"  detect OK: model={MODEL}  ctx={CTX_BUDGET}  pressure={PRESSURE_RATIO:.0%}")
                if len(messages) > 2:
                    io.write("  [note: current session still active; /new is recommended to fit the new context]")
            continue
        if user_input == "/resume" or user_input.startswith("/resume "):
            arg = user_input[len("/resume"):].strip()
            files = SessionLogger.list_sessions(TINY_AGENT_DIR)
            if not arg:
                if not files:
                    io.write("  [no sessions to restore]")
                    continue
                io.write("  Recent sessions (newest first; enter /resume <N>):")
                for i, p in enumerate(files[:10], 1):
                    size = os.path.getsize(p)
                    mtime = time.strftime("%m-%d %H:%M", time.localtime(os.path.getmtime(p)))
                    with open(p, encoding="utf-8") as _fh:
                        n = sum(1 for _ in _fh) - 1
                    topic = SessionLogger.preview(p)
                    io.write(f"   {i:>2}. {mtime} {n:>4} msgs {size//1024:>4}K | {topic}")
                continue
            target: str | None = None
            if arg.isdigit() and 1 <= int(arg) <= 10:
                target = files[int(arg) - 1] if int(arg) <= len(files) else None
            elif os.path.isfile(arg):
                target = arg
            else:  # fuzzy match by filename
                cands = [p for p in files if arg in os.path.basename(p)]
                target = cands[0] if len(cands) == 1 else None
                if len(cands) > 1:
                    io.write("  [multiple sessions matched; use the full filename or a number]")
                    continue
            if not target:
                io.write("  [no matching session found]")
                continue
            try:
                messages = _restore_session(target, logger, io)
            except (OSError, ValueError) as e:
                io.write(f"  [failed to read: {e}]")
                continue
            continue
        if user_input == "/new":
            # prompts rebuilt only at new-session boundaries: post-/detect model/budget and newly added AGENTS.md
            # take effect here; in-flight sessions keep their prefix unchanged (preserving prefix cache)
            sys_prompt = _system_prompt(os.getcwd())
            messages = [{"role": "system", "content": sys_prompt}]
            logger.start(sys_prompt, root=os.getcwd())  # start a new session log file
            _STATUS["prompt_tokens"] = 0
            _STATUS["cached_tokens"] = 0
            _STATUS["messages"] = len(messages)
            # auto-restore state from NOTES.md, no manual read_file needed
            notes_path = "NOTES.md"
            notes_loaded = False
            if os.path.isfile(notes_path) and os.path.getsize(notes_path) > 0:
                try:
                    with open(notes_path, encoding="utf-8") as f:
                        notes = f.read().strip()
                except OSError:
                    notes = ""
                if notes:
                    notes = _trim_notes_for_resume(notes, RESUME_MAX_CHARS)
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "We are resuming in a fresh session. The previous state is summarized below. "
                                "Continue from where we left off and execute the next concrete step.\n\n"
                                f"--- {notes_path} ---\n{notes}"
                            ),
                        }
                    )
                    logger.message(messages[-1], injected=True)
                    _STATUS["messages"] = len(messages)
                    notes_loaded = True
                    io.write(f"  [auto-restored from {notes_path} ({len(notes)} chars)]")
            if notes_loaded:
                io.write("Session reset: the model no longer sees previous messages; summary restored from NOTES.md.")
            else:
                io.write("Session reset: the model no longer sees previous messages; no recoverable NOTES.md found.")
            continue
        if user_input == "/paste":
            user_input = (await io.read_paste()).strip()
            if not user_input:
                continue
        if user_input == "/compact":
            # manual compact: a tool-less snapshot iteration; reply text lands in NOTES.md then stops;
            # then the user's /new auto-restores
            io.write("  [compact: asking the model to snapshot current state into NOTES.md]")
            try:
                await _spawn_turn(run_turn(client, messages, COMPACT_PROMPT, logger, io, compact=True), io)
            except (asyncio.CancelledError, KeyboardInterrupt):
                io.write("  [compact interrupted; session kept]", "warn")
            continue
        try:
            await _spawn_turn(run_turn(client, messages, user_input, logger, io), io)
        except (asyncio.CancelledError, KeyboardInterrupt):
            io.write("  [current turn interrupted; session kept]", "warn")


def _make_terminal_io() -> TerminalIO:
    if _PROMPT_TOOLKIT and sys.stdin.isatty() and sys.stdout.isatty():
        history_file = os.path.join(".tiny-agent", "history")
        os.makedirs(os.path.dirname(history_file), exist_ok=True)
        session = PromptSession(
            history=FileHistory(history_file),
            auto_suggest=AutoSuggestFromHistory(),
            completer=_SlashCommandCompleter(),
        )
        return TerminalIO(prompt_afn=lambda msg: session.prompt_async(msg, bottom_toolbar=_bottom_toolbar))
    return TerminalIO(prompt_fn=input)


async def _line_main(client: AsyncOpenAI, messages: list, logger: SessionLogger,
                     io: IO, sys_prompt: str, initial: str) -> None:
    """Line-mode main coroutine: run the initial task from argv (if any), then enter the REPL."""
    if initial:
        try:
            await _spawn_turn(run_turn(client, messages, initial, logger, io), io)
        except (asyncio.CancelledError, KeyboardInterrupt):
            io.write("  [current turn interrupted; session kept]", "warn")
    await repl_loop(client, messages, logger, io, sys_prompt)


def _run_line_mode(client: AsyncOpenAI, messages: list, logger: SessionLogger,
                   io: IO, sys_prompt: str, initial: str) -> None:
    """Line-mode driver: self-managed event loop (not asyncio.run — its SIGINT handler throws
    KeyboardInterrupt from inside the loop, which the task side can't catch).

    Ctrl+C's two landing spots (route C: no resident prompt during turns, terminal in cooked mode):
    - mid-turn: SIGINT → raised out of run_until_complete → here cancels io.current_turn
      (interrupts only the current round, back to prompt)
    - at prompt: prompt_toolkit receives the Ctrl+C key → prompt_async raises KeyboardInterrupt
      → read_input translates to EOF → repl_loop exits
    """
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    main_task = loop.create_task(_line_main(client, messages, logger, io, sys_prompt, initial))

    def drive() -> None:
        try:
            while not main_task.done():
                try:
                    loop.run_until_complete(main_task)
                except KeyboardInterrupt:
                    t = io.current_turn
                    if t is not None and not t.done():
                        t.cancel()  # mid-turn: interrupt only the current round, back to prompt
                    elif not main_task.done():
                        main_task.cancel()  # at prompt/other: exit
                except asyncio.CancelledError:
                    break
        finally:
            io.shutdown()
            pending = [t for t in asyncio.all_tasks(loop) if t is not main_task]
            for t in pending:
                t.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.run_until_complete(client.close())
            loop.close()

    drive()


async def _print_main(client: AsyncOpenAI, messages: list, logger: SessionLogger,
                      io: PrintIO, prompt: str) -> str:
    """One non-interactive turn; returns run_turn's terminal status."""
    try:
        return await _spawn_turn(run_turn(client, messages, prompt, logger, io), io)
    except asyncio.CancelledError:
        return "interrupted"


def _print_exit_code(status: str) -> int:
    if status == "completed":
        return 0
    if status == "interrupted":
        return 130
    return 1


def _run_print_mode(client: AsyncOpenAI, messages: list, logger: SessionLogger,
                    io: PrintIO, prompt: str) -> int:
    """Driver for `-p`: one turn, then exit. Mirrors _run_line_mode's Ctrl+C handling."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    main_task = loop.create_task(_print_main(client, messages, logger, io, prompt))
    status = "error"

    def drive() -> None:
        nonlocal status
        try:
            while not main_task.done():
                try:
                    status = loop.run_until_complete(main_task)
                except KeyboardInterrupt:
                    t = io.current_turn
                    if t is not None and not t.done():
                        t.cancel()
                    elif not main_task.done():
                        main_task.cancel()
                except asyncio.CancelledError:
                    status = "interrupted"
                    break
        finally:
            # order matters: cancel/drain background tasks BEFORE shutdown, so any delta they
            # still write lands in the buffer while flushing can still see it
            pending = [t for t in asyncio.all_tasks(loop) if t is not main_task]
            for t in pending:
                t.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            io.shutdown()
            loop.run_until_complete(client.close())
            loop.close()

    drive()
    return _print_exit_code(status)


def _migrate_sessions(source_root: str) -> None:
    """One-time migration: move <source_root>/.tiny-agent/sessions/ into the global ~/.tiny-agent/sessions/.

    tar backup before moving; meta gets root=source_root backfilled; same-name files skipped (treated as migrated). Artifacts (attachments/
    outputs/deliverables) are not moved — they belong to the project."""
    import tarfile

    src_dir = os.path.join(source_root, ".tiny-agent", "sessions")
    if not os.path.isdir(src_dir):
        print(f"nothing to migrate: {src_dir} does not exist")
        return
    os.makedirs(TINY_AGENT_DIR, exist_ok=True)
    dst_dir = os.path.join(TINY_AGENT_DIR, "sessions")
    os.makedirs(dst_dir, exist_ok=True)
    backup = os.path.join(source_root, ".tiny-agent", f"sessions-backup-{time.strftime('%Y%m%d-%H%M%S')}.tar.gz")
    with tarfile.open(backup, "w:gz") as tf:
        tf.add(src_dir, arcname="sessions")
    moved = skipped = 0
    for name in sorted(os.listdir(src_dir)):
        if not name.endswith(".jsonl"):
            continue
        src = os.path.join(src_dir, name)
        dst = os.path.join(dst_dir, name)
        if os.path.exists(dst):
            skipped += 1
            continue
        with open(src, encoding="utf-8") as f:
            lines = f.readlines()
        if lines:
            try:
                meta = json.loads(lines[0])
                if meta.get("type") == "meta":
                    meta.setdefault("root", source_root)
                    lines[0] = json.dumps(meta, ensure_ascii=False) + "\n"
            except json.JSONDecodeError:
                pass
        with open(dst, "w", encoding="utf-8") as f:
            f.writelines(lines)
        os.remove(src)
        moved += 1
    sess_dir = os.path.join(source_root, ".tiny-agent", "sessions")
    try:
        os.rmdir(sess_dir)
    except OSError:
        pass
    print(f"migrated {moved} session(s) to {dst_dir} (skipped {skipped} existing); backup: {backup}")


def _parse_cli(argv: list[str]) -> dict:
    """Parse the leading option block of argv; `--` ends options, everything after it is prompt
    text; unknown flags are a usage error.

    Returns {"web", "resume", "migrate", "dir_arg", "print_mode", "args"} — args is the remaining
    prompt words. The --web pre-scan matches a standalone "--web" token anywhere before `--`, so
    `foo --web` still dispatches to web mode (pre-existing behavior).
    """
    pre: list[str] = []
    for a in argv:
        if a == "--":
            break
        pre.append(a)
    web_mode = "--web" in pre
    if web_mode and ("-p" in pre or "--print" in pre):
        raise SystemExit("usage: --web (interactive UI) and -p/--print (one-shot) are mutually exclusive")

    args = list(argv)
    resume = None
    migrate = False
    dir_arg = None
    print_mode = False
    if not web_mode:  # web dispatches in main() on the raw argv; don't re-parse its flags here
        options = True
        while args and options:
            a = args[0]
            if a == "--":
                args.pop(0)
                options = False
                break
            if a in ("-p", "--print"):
                print_mode = True
                args.pop(0)
                continue
            if not a.startswith("--"):
                break
            args.pop(0)
            if a == "--resume":
                if not args:
                    raise SystemExit("usage: tiny-agent --resume <session.jsonl>")
                resume = args.pop(0)
            elif a == "--dir":
                if not args:
                    raise SystemExit("usage: tiny-agent --dir <project-dir>")
                dir_arg = args.pop(0)
            elif a == "--migrate-sessions":
                migrate = True
            else:
                raise SystemExit(f"usage: tiny-agent [-p] [--dir <dir>] [--resume <file>] [--migrate-sessions] [prompt]; unknown flag: {a}")
    return {"web": web_mode, "resume": resume, "migrate": migrate, "dir_arg": dir_arg,
            "print_mode": print_mode, "args": args}


def main() -> None:
    global CTX_BUDGET, MODEL, PRESSURE_RATIO

    argv = sys.argv[1:]
    cli = _parse_cli(argv)
    if cli["web"]:
        # default is still CLI; --web switches to the local Web UI (single user, designated project)
        import web
        web.main([a for a in argv if a != "--web"])
        return

    resume = cli["resume"]
    migrate = cli["migrate"]
    dir_arg = cli["dir_arg"]
    print_mode = cli["print_mode"]
    args = cli["args"]
    if migrate:
        _migrate_sessions(os.getcwd())
        return
    project_root = os.path.abspath(dir_arg) if dir_arg else os.getcwd()
    if dir_arg:
        os.chdir(project_root)  # --dir: move the whole process into the project (AGENTS.md/tool relative paths align accordingly)

    initial = " ".join(args)
    print_prompt = ""
    if print_mode:
        print_prompt = initial.strip()
        if not print_prompt and not sys.stdin.isatty():
            print_prompt = sys.stdin.read().strip()
        if not print_prompt:
            raise SystemExit("usage: tiny-agent -p <prompt> (or pipe the prompt on stdin)")

    io = PrintIO() if print_mode else _make_terminal_io()

    def bwrite(text: str = "", style: str = "") -> None:
        io.write(text, style)

    # auto-probe llama-server, unless model and ctx were explicitly set via env or .env
    if not (_explicit("TINY_AGENT_CTX") and _explicit("TINY_AGENT_MODEL")):
        bwrite("  [detecting server model & context...]", "dim")
        _ctx, _model = _detect_server_props(BASE_URL)
        if _explicit("TINY_AGENT_CTX"):
            _ctx = None
        if _explicit("TINY_AGENT_MODEL"):
            _model = None
        if _ctx is not None or _model:
            if _ctx is not None:
                CTX_BUDGET = _ctx
                PRESSURE_RATIO = _adaptive_pressure_ratio(_ctx)
            if _model:
                MODEL = _model
            bwrite(f"  [detected: model={MODEL} ctx={CTX_BUDGET} pressure={PRESSURE_RATIO:.0%}]")
        else:
            bwrite(f"  [detection failed, using defaults: model={MODEL} ctx={CTX_BUDGET}]")

    removed, freed = SessionLogger.cleanup(TINY_AGENT_DIR, SESSION_KEEP_DAYS, SESSION_KEEP_EMPTY_DAYS, resume)
    if removed:
        bwrite(f"  [cleanup: removed {removed} expired session(s) (empty>{SESSION_KEEP_EMPTY_DAYS}d/normal>{SESSION_KEEP_DAYS}d), freed {freed / 1024:.0f}K]")
    removed_out = tools.cleanup_outputs(OUTPUT_KEEP_DAYS, os.path.join(project_root, '.tiny-agent', 'outputs'))
    if removed_out:
        bwrite(f"  [cleanup: removed {removed_out} output files older than {OUTPUT_KEEP_DAYS} days (.tiny-agent/outputs)]")

    tools.configure(
        multimodal=MULTIMODAL,
        web=WEB_ENABLED,
        tavily_key=TAVILY_API_KEY,
    )
    tools.set_ctx_budget(CTX_BUDGET)
    api_key = _env("TINY_AGENT_API_KEY", "none")
    logger = SessionLogger(TINY_AGENT_DIR, SESSION_AUTOSAVE)
    if resume:
        try:
            messages = _restore_session(resume, logger, io)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"cannot restore {resume}: {exc}") from exc
        sys_prompt = messages[0].get("content", "")
    else:
        sys_prompt = _system_prompt(project_root)
        messages = [{"role": "system", "content": sys_prompt}]
        logger.start(sys_prompt, root=project_root)
    client = AsyncOpenAI(base_url=BASE_URL, api_key=api_key)
    _STATUS["messages"] = len(messages)
    bwrite(f"tiny-agent | {BASE_URL} | model={MODEL} | ctx={CTX_BUDGET} | pressure={PRESSURE_RATIO:.0%}")
    if logger.path:
        if print_mode:
            print(f"session log: {logger.path}", file=sys.stderr)  # PrintIO drops dim lines; resumability stays discoverable
        else:
            bwrite(f"session log: {logger.path}", "dim")
    bwrite("Commands: /new | /resume | /paste | /compact | /skill | /status | /detect | /help | /exit(/quit) | !cmd runs a shell command")

    if print_mode:
        raise SystemExit(_run_print_mode(client, messages, logger, io, print_prompt))
    _run_line_mode(client, messages, logger, io, sys_prompt, initial)


if __name__ == "__main__":
    main()
