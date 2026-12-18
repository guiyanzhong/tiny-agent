#!/usr/bin/env python3
"""tiny-agent 主循环。

用法:
  python agent.py                    # 交互式 REPL
  python agent.py "修复 foo.py 的 bug"  # 带初始任务启动

配置优先级: 环境变量 > ~/.config/tiny-agent/.env > 代码默认值。
不会读取运行目录(即你 cd 进去的项目目录)或仓库根目录的 .env,避免污染。
可放入 .env 的变量示例:
  TINY_AGENT_BASE_URL=http://192.168.1.10:8080/v1
  TINY_AGENT_MODEL=local
  TINY_AGENT_CTX=49152
  TINY_AGENT_API_KEY=none      # 专用,避免和 OPENAI_API_KEY 冲突

环境变量:
  TINY_AGENT_BASE_URL   默认 http://localhost:8080/v1(llama-server)
  TINY_AGENT_MODEL      默认 local(llama-server 忽略模型名;指向云端 API 时填真实模型名)
  TINY_AGENT_CTX        上下文预算(token),默认由 llama-server /props 探测,失败时回退 49152
  TINY_AGENT_API_KEY    API key,默认 none;只读这个变量,不读 OPENAI_API_KEY
  TINY_AGENT_EXTRA_BODY JSON object,原样传入 OpenAI chat.completions 的 extra_body,用于配置 reasoning/thinking 等后端特定参数
  TINY_AGENT_SHOW_REASONING 是否显示模型的思考内容(reasoning),默认 1
  TINY_AGENT_SESSION_AUTOSAVE 是否自动保存 session 到 .tiny-agent/sessions/*.jsonl,默认 1
  TINY_AGENT_SESSION_KEEP_DAYS 启动时删除 N 天前的有对话 session,默认 90;0=不清理
  TINY_AGENT_SESSION_KEEP_EMPTY_DAYS 启动时删除 N 天前的空壳 session(无真实用户消息),默认 7;0=不清理
  恢复: /resume 列出最近 10 个; /resume N 按编号; /resume <path|文件名片段> 指定。
        恢复后继续续写原 jsonl 文件。
  TINY_AGENT_MAX_ITERS 单条用户消息的迭代轮数硬上限(兜底),默认 200
  TINY_AGENT_REPEAT_LIMIT 相同 tool+arguments 重复此次数即判定失控交回控制权,默认 3;0=禁用

设计要点:
- messages 严格 append-only:不改写历史、system prompt 固定 → llama-server 的
  prefix cache 每轮只需 prefill 新增部分。
- 上下文用满是预期行为,快满时警告模型写 NOTES.md,然后人来决定重启 session。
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

# REPL 命令(以 / 开头),prompt_toolkit 自动补全会显示右侧说明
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
    """返回 (insert, display, meta) 候选。"""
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
        """补全 / 命令,右侧显示功能说明;/resume 额外补全编号+主题。"""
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


# 配置优先级:shell 环境变量 > ~/.config/tiny-agent/.env > 代码默认值
_CONFIG: dict[str, str] = {}


def _parse_env_file(path: str) -> dict[str, str]:
    """解析 .env 文件为 key/value 字典(不展开变量,不处理转义)。"""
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
    """加载 ~/.config/tiny-agent/.env,不覆盖 shell 环境变量。

    注意:不会读取用户运行目录(cwd)或仓库根目录的 .env,避免误读其它项目的配置。
    """
    global _CONFIG
    home = os.path.expanduser("~")
    _CONFIG = _parse_env_file(os.path.join(home, ".config", "tiny-agent", ".env"))


def _env(key: str, default: str | None = None) -> str | None:
    """读取配置:shell 环境变量 > _CONFIG > default。"""
    return os.environ.get(key) or _CONFIG.get(key) or default


def _explicit(key: str) -> bool:
    """某个 key 是否在 shell 或任意 .env 中被显式设置(非空)。"""
    return bool(os.environ.get(key) or _CONFIG.get(key))


_load_all_envs()


TINY_AGENT_HOME = os.path.expanduser(_env("TINY_AGENT_HOME", "") or "~/.tiny-agent")
TINY_AGENT_DIR = TINY_AGENT_HOME  # 账本全局化:sessions/清理/resume 列表都在全局家,不再随 cwd 走
SESSION_AUTOSAVE = (_env("TINY_AGENT_SESSION_AUTOSAVE", "1") or "1").lower() in ("1", "true", "yes")
SESSION_KEEP_DAYS = int(_env("TINY_AGENT_SESSION_KEEP_DAYS", "90"))  # 有对话的 session 保留天数;0=不清理
SESSION_KEEP_EMPTY_DAYS = int(_env("TINY_AGENT_SESSION_KEEP_EMPTY_DAYS", "7"))  # 无真实用户消息的空 session
OUTPUT_KEEP_DAYS = int(_env("TINY_AGENT_OUTPUT_KEEP_DAYS", "7"))  # .tiny-agent/outputs 溢出文件保留天数;0=不清理


def _parse_content_parts(content) -> tuple[str, int, bool]:
    """把字符串或 OpenAI parts 统一成 (文本, 图片数, 结构是否可识别)。"""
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
    """用户内容的统一展示形态;纯图片显示为“图片 × N”。"""
    text, images, _known = _parse_content_parts(content)
    text = text.strip()
    if text and images:
        return f"{text} [images × {images}]"
    if images:
        return f"images × {images}"
    return text


def _is_injected_text(text: str) -> bool:
    """兼容旧日志：没有 injected 标记时按机械注入的固定前缀识别。"""
    return text.startswith((
        "We are resuming in a fresh session",
        COMPACT_PROMPT[:40],
        "<context-pressure>",
    ))


class SessionLogger:
    """把每条消息以 JSONL 逐行保存到 .tiny-agent/sessions/。

    每行 = 一个事件:{type: "meta"/"message", ...}。
    逐条 append,崩溃/Ctrl+Z/kill 都不丢数据;重放 = 顺序读取
    type=="message" 行的 message 字段即可还原 messages 列表。
    """

    def __init__(self, directory: str, enabled: bool = True) -> None:
        self.path: str | None = None
        self.dir = directory
        self.enabled = enabled

    def start(self, system_prompt: str, root: str = "") -> None:
        """新建 session 文件并写入 meta 行(含工作目录 root) + system 消息。"""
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
        """返回是否真正落盘;失败不影响对话,但调用方应让用户可见。"""
        if not self.path:
            return True  # 未启用/未开始不算失败
        try:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            return True
        except OSError:
            return False  # 日志失败不应影响对话

    def message(self, msg: dict, injected: bool = False) -> bool:
        ev = {"type": "message", "message": msg}
        if injected:
            ev["injected"] = True
        return self._write(ev)

    def usage(self, **fields) -> bool:
        """记录一步 LLM 的 usage 摘要(type:"usage" 事件行,msg_index 关联其 assistant 消息)。

        独立事件行而非塞进 message dict:message 会原样回传给 API,不污染。"""
        return self._write({"type": "usage", "ts": time.time(), **fields})

    def run_usage(self, **fields) -> bool:
        """记录一轮(run)的 usage 汇总(type:"run_usage" 事件行)——footer 的数据源。"""
        return self._write({"type": "run_usage", "ts": time.time(), **fields})

    @staticmethod
    def _scan(path: str, max_len: int = 70) -> tuple[str, str]:
        """返回 (主题, real/empty/unknown)。unknown 不当作空壳清理。"""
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
                        topic = " ".join(display.split())  # 折叠空白/换行
                        return topic[:max_len] + ("…" if len(topic) > max_len else ""), "real"
        except OSError:
            return "", "unknown"
        if damaged or not saw_valid:
            return "", "unknown"
        return "", "empty"

    @staticmethod
    def preview(path: str, max_len: int = 70) -> str:
        """提取 session 主题:第一条真实用户消息(跳过机械注入)。"""
        topic, _state = SessionLogger._scan(path, max_len)
        return topic

    @staticmethod
    def cleanup(directory: str, keep_days: int, keep_empty_days: int,
                preserve: str | None = None) -> tuple[int, int]:
        """分级删除过期 session:真实对话按 keep_days,空壳按 keep_empty_days。

        unknown(损坏/不可读/结构无法判断)一律保留,不自动当空壳。
        返回 (删除数, 释放字节数)。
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
        """按修改时间倒序列出 session 文件;空壳不进列表,unknown 保留可见。"""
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
        """读取 session JSONL,返回 (meta, messages, 机械注入消息下标)。坏行跳过。"""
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
        """读取 usage 事件行,返回 (单步 {msg_index: usage}, 轮级 {msg_index: run_usage})。

        msg_index = 事件行记录的关联消息下标;文件缺失/坏行/缺 msg_index 跳过。"""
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
    """加载项目级 AGENTS.md(root 缺省=进程 cwd)。

    优先级: <root>/.tiny-agent/AGENTS.md > <root>/AGENTS.md > ~/.tiny-agent/AGENTS.md(全局兜底)
    项目级都不存在时,在 <root>/.tiny-agent/AGENTS.md 创建 starter 模板,但不加载模板本身以节省 token。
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
            continue  # 空文件/starter 模板不算约定,继续找后一级——模板不得遮蔽后加的项目约定
        return f"\n\nProject-specific instructions from {path}:\n{stripped}"
    # 没有任何 AGENTS.md 才创建 starter 模板(不进入 prompt;不覆盖用户留的空文件)
    if not os.path.exists(candidates[0]):
        try:
            os.makedirs(os.path.dirname(candidates[0]), exist_ok=True)
            with open(candidates[0], "w", encoding="utf-8") as f:
                f.write(_AGENTS_STARTER)
        except OSError:
            pass
    return ""


_AVAILABLE_SKILLS: dict[str, tuple[str, str, str]] = {}


def _scan_skills_dir(root: str) -> dict[str, tuple[str, str]]:
    """扫描一个 skills 根目录，返回 {name: (path, description)}（description 截断 240 字符）。

    只认 Agent Skills 格式：<name>/SKILL.md 且带 name/description frontmatter。
    无 frontmatter、缺字段、目录不存在均跳过。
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
        if description in ("|", ">"):  # YAML 多行块标量
            lines = frontmatter[description_match.end():].splitlines()
            description = " ".join(line.strip() for line in lines if line.startswith((" ", "\t")))
        if name and description:
            found[name] = (path, description[:240])
    return found


def _skill_catalog() -> str:
    """扫描内置 + 用户 skills；prompt 只保留 name/description，正文按需 load_skill。"""
    global _AVAILABLE_SKILLS
    roots = [
        ("built-in", os.path.join(os.path.dirname(os.path.abspath(__file__)), "skills")),
        ("user", os.path.expanduser("~/.agents/skills")),
    ]
    found: dict[str, tuple[str, str, str]] = {}
    for source, root in roots:
        for name, (path, description) in _scan_skills_dir(root).items():
            found[name] = (path, description, source)
    _AVAILABLE_SKILLS = found  # 原子替换:补全器迭代可与 repl 并发
    if not _AVAILABLE_SKILLS:
        return ""
    lines = ["\n\nAvailable skills (load only when relevant with load_skill):"]
    for name, (_path, description, source) in _AVAILABLE_SKILLS.items():
        lines.append(f"- {name}: {description} [{source}]")
    return "\n".join(lines) + "\n"


def _load_skill(name: str) -> str:
    """读取目录中已发现的单个 skill，拒绝任意路径读取。"""
    found = _AVAILABLE_SKILLS.get(name)
    if not found:
        return f"Error: unknown skill {name!r}. Use only a skill listed in the system prompt."
    path, _description, source = found
    try:
        with open(path, encoding="utf-8") as f:
            content = f.read().strip()
    except OSError as e:
        return f"Error: cannot load skill {name!r}: {e}"
    return f"Loaded skill {name!r} from {source}:\n\n{content}"


def _system_prompt(root: str = "") -> str:
    """根据当前 CTX_BUDGET 和视觉能力生成 system prompt,并追加 skill 目录和项目 AGENTS.md。"""
    return make_system_prompt(CTX_BUDGET, MULTIMODAL) + _skill_catalog() + _load_agents_md(root)


def _detect_server_props(base_url: str, timeout: float = 3.0) -> tuple[int | None, str | None]:
    """探测 llama-server 的 n_ctx 与 model 名称。

    先访问 /props 获取 n_ctx 与 model 路径,如失败再试 /v1/models。
    对非 llama-server(如云端 API)/props 不存在会快速失败并返回 (None, None)。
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
TAVILY_API_KEY = _env("TAVILY_API_KEY")
SHOW_REASONING = (_env("TINY_AGENT_SHOW_REASONING", "1") or "1").lower() in ("1", "true", "yes")
MAX_ITERS = int(_env("TINY_AGENT_MAX_ITERS", "200"))      # 单条用户消息迭代轮数硬上限,仅兜底(防 API 异常等)
REPEAT_LIMIT = int(_env("TINY_AGENT_REPEAT_LIMIT", "3"))  # 同一 tool name+arguments 在本轮出现达此次数视为失控,交回控制权
TOOL_BATCH_MAX_CHARS = int(_env("TINY_AGENT_TOOL_BATCH_MAX_CHARS", "24000"))  # 单批工具结果合计硬预算(字符);超限缩短尚未入史的大结果,全文落盘
AUTO_COMPACT = (_env("TINY_AGENT_AUTO_COMPACT", "1") or "1").lower() in ("1", "true", "yes")
AUTO_COMPACT_MAX_ITER = 5  # 自动 compact 触发后最多允许模型再响应 N 次
RESUME_MAX_CHARS = 4000   # /new 时自动加载 NOTES.md 的最大字符数
SHELL_TIMEOUT = 600       # !cmd 超时(秒),与 tools.BASH_TIMEOUT 对齐
RESUME_PRINT_N = int(_env("TINY_AGENT_RESUME_PRINT", "20"))  # /resume 后回显最近 N 条对话;0=不回显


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
    """根据上下文大小动态选择压力阈值。

    大上下文保留约 8192 token buffer;小上下文至少保留 35% buffer;
    阈值限制在 [0.5, 0.85],避免 50K 上下文过早告警,也避免小上下文突然爆掉。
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
    """校验快照可发布性;finish_reason 缺失但流干净结束时靠完成标记兼容。"""
    if finish_reason == "length":
        return "output truncated (finish_reason=length)"
    if not content.strip():
        return "empty reply"
    if not content.rstrip().endswith(SNAPSHOT_COMPLETE_MARKER):
        return f"missing completion marker {SNAPSHOT_COMPLETE_MARKER}"
    return None


def _trim_notes_for_resume(notes: str, max_chars: int) -> str:
    """长笔记压进恢复预算时保留头部交接和尾部下一步,中间明确省略。"""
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

# 状态栏动态数据
_STATUS: dict = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "messages": 0,
                 "total_rounds": 0, "total_calls": 0, "total_prompt": 0, "total_completion": 0, "total_cached": 0}


def _adopt_run_usage(status: dict, usage: dict) -> None:
    """轮级 usage 累加进指定 status 字典(Session.status 与模块级 _STATUS 共用)。"""
    status["total_rounds"] = status.get("total_rounds", 0) + 1
    status["total_calls"] = status.get("total_calls", 0) + int(usage.get("steps") or 0)
    status["total_prompt"] = status.get("total_prompt", 0) + int(usage.get("prompt") or 0)
    status["total_completion"] = status.get("total_completion", 0) + int(usage.get("completion") or 0)
    status["total_cached"] = status.get("total_cached", 0) + int(usage.get("cached") or 0)


def _bottom_toolbar() -> str:
    """prompt_toolkit 底部状态栏:model / ctx / usage / 消息数。"""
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
    """输入/输出抽象。默认实现 = 行模式终端(print/stdout)。

    - write/delta: 同步输出方法(repl_loop 与 UI 同 loop,直接调用,无线程桥)
    - read_input/read_paste: async,阻塞等用户输入
    - current_turn: repl_loop 里当前可中断任务(turn 或 !cmd)的 asyncio.Task;
      interrupt() 取消它,Ctrl+C 中断 turn 即由此实现
    - take_steers: 取走运行中排队的用户插话(行模式恒空;web 模式由 WebIO 实现)
    """


    def __init__(self) -> None:
        self.current_turn: asyncio.Task | None = None
        self._steers: list = []  # 运行中排队插话;行模式恒空(无 add_steer 调用方),web 由 WebIO 重写为归属会话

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
        """一条流式消息结束(行模式无操作,留给未来的前端)。"""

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
        """turn 开始/结束(行模式无操作,留给未来的前端)。"""

    def interrupt(self) -> None:
        """取消当前可中断任务(Ctrl+C;行模式由 loop 驱动层做同样的事)。"""
        t = self.current_turn
        if t is not None and not t.done():
            t.cancel()

    def shutdown(self) -> None:
        """退出时收尾(行模式无常驻资源;留给未来的前端)。"""


class TerminalIO(IO):
    """行模式 IO:空闲时 prompt_toolkit prompt(带 bottom_toolbar),裸 input 兜底。

    C 路线:turn 运行期间**没有**常驻 prompt——流式输出直接裸写 stdout,
    不经 patch_stdout、无缓冲、无 UI 重绘,实时半行、零闪烁,原生
    scrollback/选中拷贝/ANSI 颜色全保。代价:turn 中不收输入,"插话" =
    Ctrl+C 中断当前轮(run_turn 给未完成 tool_call 补 interrupted 伪结果,
    _run_shell 杀整个 bash 进程组,已产出输出保留),再以普通消息继续;
    运行中排队插话只在 web 模式(WebIO.take_steers)提供。
    """

    def __init__(self, prompt_fn=None, prompt_afn=None) -> None:
        super().__init__()
        self._prompt = prompt_fn        # 裸 input() 回退
        self._prompt_async = prompt_afn  # prompt_toolkit
        # 空闲 prompt 由 prompt_toolkit 管 raw 模式;但 prompt_async 结束后终端
        # **停留在 raw**(ISIG=off)——turn 期间 Ctrl+C 只是没人读的死字节,
        # 永远变不成 SIGINT。set_running(True) 时把终端还给 cooked,信号链路
        # 才通(Ctrl+C → SIGINT → drive() 取消当前轮)。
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
        """只在空闲时调用:阻塞等一条输入。Ctrl+C / Ctrl+D = 退出。"""
        if self._prompt_async is not None:
            try:
                return await self._prompt_async("you> ")
            except KeyboardInterrupt:
                raise EOFError  # 提示符处 Ctrl+C = 退出(沿用原语义)
        try:
            return self._prompt("you> ")  # 阻塞 loop;空闲时 loop 上没有别的事
        except KeyboardInterrupt:
            raise EOFError

    def shutdown(self) -> None:
        """退出收尾(行模式已无常驻资源,留待未来前端)。"""



def _fixed_history_view(messages: list, io: IO) -> list:
    """返回修正了坏 arguments 的发送视图;无问题时原样返回(零拷贝)。

    llama-server 会解析请求里每条 assistant tool_call 的 arguments 喂给 chat
    template;模型生成被截断(巨型 write_file args 撞上输出上限)后,半截 JSON
    留在历史里,会让之后**每一个**请求都以同样的 500/同一 column 死掉——
    与本次请求带不带 tools 无关。只在发送视图修正:原始日志和内存历史对象
    保持原样,审计能看到真实发生的截断。
    """
    def _replacement(args):
        """arguments 合法返回 None;否则返回修正后的字符串。"""
        if isinstance(args, str):
            try:
                json.loads(args)
                return None
            except json.JSONDecodeError:
                return "{}"
        if args is None:
            return "{}"
        return json.dumps(args, ensure_ascii=False)  # 服务端偶尔直接回已解析对象

    # image_ref → image_url data URL:日志/内存持稳定引用,发送时才读盘展开;
    # 附件丢失降级为可见文本标记,不让整个请求崩掉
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
                              "text": f"[附件缺失: {stored} ({e});图片内容不可用,先向用户核实]"})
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
    """跑一步流式 LLM,返回 (assistant 消息 dict, usage dict, finish_reason;API 错误时 usage=None)。

    usage dict: {prompt, completion, cached, reasoning},缺失字段为 0。
    with_tools=False 不传 tools(compact 快照用):模型只能回纯文本,
    服务端不会再尝试解析 tool-call JSON——巨型 write_file args 截断即 500。
    取消由 task.cancel() 在 await 点注入 CancelledError,已流出的半截消息不落库。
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
                # 推理内容:不同后端字段名不同。官方国产 API 用 reasoning_content,
                # OpenRouter 使用 reasoning 或 reasoning_details。
                # openai 官方 SDK 未知字段会被丢弃,所以同时从原始 chunk 对象兜底提取。
                extra = getattr(delta, "model_extra", None) or {}
                rc = None
                reasoning_field = None
                for field in ("reasoning_content", "reasoning"):
                    rc = getattr(delta, field, None) or extra.get(field)
                    if rc:
                        reasoning_field = field
                        break
                # 最后兜底:OpenRouter 的 reasoning_details[](个别 provider 只给结构化块)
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
                    if SHOW_REASONING:
                        io.delta(rc, "reasoning")
                if delta.content:
                    if reasoning and SHOW_REASONING and not printed_content_after_reasoning:
                        io.delta("\n")  # 思考与正文之间换行分隔(仅一次)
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
    """一个项目会话的全部持久状态:root / 模型配置 / 消息历史 / 日志 / 状态统计。

    CLI 单会话时只有一个实例;宿主(测试、Web UI)可并行持有多个,
    各自 root 独立,工具调用的相对路径、overflow 目录都归属各自项目。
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
        self.last_run: dict | None = None  # 最后一轮 run_usage 快照(UI 现场读数用)
        self._steers: list = []  # 运行中排队插话;归属会话(防跨会话诈尸),边界注入,收尾兜底落账
        self.subagent_depth = 0
        self.subscribers: list = []  # 事件订阅者(宿主/Web UI);core 只发结构化事件
        self.run: "Run | None" = None  # 当前活跃 Run

    def adopt_run_usage(self, usage: dict) -> None:
        """轮级 usage 落账:last_run 供 UI 现场读数,total_* 为会话累计。

        load/resume 场景由 restore_usage_from_file 从文件重算,不走这里逐轮累加。"""
        self.last_run = dict(usage)
        _adopt_run_usage(self.status, usage)

    def restore_usage_from_file(self, path: str) -> None:
        """load 后从 session 文件恢复 usage 现场:轮级累计(total_*)+ 末步快照(prompt/cached_tokens)。

        末步快照是圆环水位与 Last LLM Call 的数据源,重启/换会话后必须从文件还原,
        否则显示 0;先归零再累加,可重复调用;文件缺失/坏行静默跳过(统计不阻塞恢复)。"""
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
    """一轮运行(run_turn)的瞬时状态:取消、重复计数、压力标记。

    挂到 session 上供中断/查询;同一 root 同一时刻只允许一个活跃 Run。
    """

    def __init__(self, session: Session):
        self.session = session
        self.repeat_counts: Counter = Counter()
        self.pressure_warned = False
        self.cancelled = False
        self.run_id = uuid.uuid4().hex[:12]
        self.seq = 0
        self._ended = False
        # 轮级 usage 汇总:footer 语义 = 本轮全部 LLM 步的累计(
        # 每步重发上下文,in 为累计计费口径);ctx 取最后一步=当前上下文水位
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
        """发结构化事件:run_id/seq 信封 + 类型化负载。

        订阅者是宿主代码;其一崩溃不影响运行,但错误必须可见——
        吞掉异常会让 Web UI 静默丢事件,比崩溃更难排查。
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
        """唯一终态:一轮运行只发一个 run_end,重复调用是 no-op。

        run_end 附带轮级 usage 汇总并落盘——前端 footer 直接显示本轮合计。"""
        if self._ended:
            return
        self._ended = True
        data.setdefault("usage", self.usage_snapshot())
        self.emit("run_end", status=status, **data)
        if self.session.logger:
            self.session.logger.run_usage(**self.usage_snapshot())
        self.session.adopt_run_usage(self.usage_snapshot())


_ACTIVE_RUNS: dict[str, int] = {}  # root → 活跃 run 数(单事件循环,无需锁)

_PARALLEL_READ_TOOLS = frozenset({"read_file", "view_image", "web_search", "web_fetch"})

# bash 写操作黑名单：命中即退回串行。宁多判写，不误判读。
_BASH_MUTATING_RE = re.compile(
    r"\b(rm|mv|cp|mkdir|rmdir|touch|ln|chmod|chown|truncate|dd|tee|shred|patch)\b"
    r"|\bsed\b[^;|]*\s-i\b"
    r"|\b(git|svn|hg)\s+(add|commit|push|pull|merge|rebase|reset|restore|checkout|clean|apply|stash|am|cherry-pick|revert|init|clone|rm|mv)\b"
    r"|\b(apt|apt-get|dpkg|pip|pip3|uv\s+(pip|add|sync|remove)|npm|pnpm|yarn|bun|cargo\s+install|make|docker|kubectl|systemctl|service|sudo|su|wget|curl|sqlite3|psql|mysql)\b"
)


def _bash_may_write(command: str) -> bool:
    """保守判断 bash 命令是否可能有写副作用；不确定返回 True。"""
    # 先剥掉常见的"无害"重定向，剩下的 > / >> 一律视为写
    cleaned = re.sub(r"\d*>&\d|\d?>>?\s*/dev/null|&>\s*/dev/null", "", command)
    if re.search(r">>?", cleaned):
        return True
    return bool(_BASH_MUTATING_RE.search(cleaned))


def _tool_call_parallel_safe(name: str, args: dict) -> bool:
    """工具调用是否可与其他只读调用并行执行。"""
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
    """摘要/计数/调度之前校验工具参数;返回错误文本或 None。

    合法 JSON 不等于合法参数:[] 会在摘要阶段抛 AttributeError,{}
    会在 bash/load_skill 的 args[...] 处抛 KeyError——两者都没有 tool 回执,
    协议就此破掉。未知工具不在此拦截,交给 run_tool 报 unknown tool。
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
        # bool 是 int 子类:声明 integer/number 却收到 True/False 也是类型错
        if jtype in ("integer", "number") and isinstance(value, bool):
            return f"Error: argument {key!r} must be {jtype}, got bool."
    return None


def _repair_missing_receipts(messages: list) -> int:
    """补齐缺失的 tool 回执(就地插入),返回补了几条。

    进程在回执前退出(kill/断电/崩溃)时,日志里 assistant 带着 tool_calls
    却没有对应 tool 消息。恢复时标记「结果未知,先核实」——不自动重放
    写操作,也不让模型假设成功。只修内存视图:原始日志保持原样,
    每次加载确定性重建。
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
                    "acknowledged. 结果未知:先核实副作用(文件/命令是否已生效),"
                    "不要假设成功,也不要盲目重放写操作。"
                ),
            })
        repaired += len(missing)
        i = j + len(missing)
    return repaired


def _tool_summary(name: str, args: dict) -> str:
    """工具调用的一行可读摘要——挑有辨识度的主参数,不 dump 整个 args
    (write_file 的 content 动辄几 KB,JSON 截断后连 path 都看不见)。"""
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
    primary = " ".join(primary.split())  # 命令里的换行/多空格压平
    return primary if len(primary) <= 120 else primary[:120] + "…"


async def _dispatch_tool(client: AsyncOpenAI, name: str, args: dict, io: IO | None = None,
                          session: "Session | None" = None) -> str | list:
    """执行单个工具调用;agent 层专属工具在此拦截。

    阻塞型工具(文件/网络/图片/PDF)丢进默认 executor 不占 loop;
    bash 走真 async subprocess,取消即 kill。
    session 提供项目根:相对路径在其中解析;无 session 时退回进程 cwd。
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
    """粗略估算请求的 token 量(无 usage 时的兜底):中文偏重按 ~3 字符/token。

    只用于压力判断和状态显示,不做精确计费;图片按固定粗估。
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
                    total += 1100  # 视觉 token 粗估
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
    """整批工具结果的硬预算:超限时迭代缩短尚未入史的最长结果。

    缩短通过 cap_output 全文落盘,原文可取回;已有历史前缀不动。
    多模态结果(图片 data URL)不参与缩短。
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
    """执行一轮 tool calls。

    全部可并行(天然只读工具,或 bash read_only=true 且过黑名单)时用
    asyncio.gather 并行,结果仍按原始 tool_calls 顺序 append;
    任一含写操作或 JSON 解析失败则整批退回串行。

    取消(CancelledError/Ctrl+C)时给每个未完成的 tool_call_id 补
    "interrupted" 结果——否则 assistant 消息带着 tool_calls 却没有
    对应 tool 消息,协议非法。返回 "ok" | "runaway" | "interrupted"。
    """
    io = io or IO()
    runaway = False
    interrupted = False
    parsed: list[tuple[str, str, dict | None, str | None]] = []  # id, name, args, 预先确定的错误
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
                # 重复在执行前拦截:写操作不能先副作用再喊停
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
                # 等子任务收尾(子进程 kill+reap),已完成的保留真实结果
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
    # 补齐:中断在解析中(parsed 未覆盖全部 tcs)或执行中(results 不足)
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
    """单个工具调用的崩溃隔离:任何非取消异常都转为 Error 回执。

    合法 JSON/合法参数不等于不会崩(依赖缺失、OSError、库内部断言);
    单个调用崩了不能带走整批回执——否则已成功的写操作没有凭证,
    恢复时无法区分「写了」和「没写」。

    有活跃 Run 时发 tool_start/tool_end 事件;写类工具成功追加 file_delivered。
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
        # 脚本生成的产物没有 write 回执:前后快照 diff 圈定本命令窗口内的新建/修改文件
        for entry in deliverables.register_scan(root_early, bash_before, run.run_id if run else None):
            if run:
                run.emit("file_delivered", path=entry["original_path"], tool="bash",
                         ref=entry["ref"], version=entry["version"])
    return result


def _register_deliverable(root: str, path: str, tool: str, run: "Run | None", io: IO) -> None:
    """登记写工具的产物并发 file_delivered;登记失败可见但不影响工具结果。"""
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
            sub_msgs.append(msg)
            if not msg.get("tool_calls"):
                return msg.get("content") or "(no content)"
            status = await _run_tool_calls(client, msg["tool_calls"], repeat_counts, sub_msgs.append, io, session)
            if status == "interrupted":
                raise asyncio.CancelledError  # 穿透到主 agent 的 _run_tool_calls,停整个 turn
            if status == "runaway":
                return "(sub-agent stopped: repeated identical tool calls)"
        return "(sub-agent reached iteration limit)"
    finally:
        depth_owner.subagent_depth -= 1


def _store_attachment(path: str, root: str) -> str:
    """把用户引用的图片复制进 <root>/.tiny-agent/attachments/(内容寻址,去重)。

    返回存储后的绝对路径。原文件移动/删除后历史仍可还原;
    内容寻址 → 同一图片重复引用只占一份空间。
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
    """解析用户输入中的图片路径，按配置处理为多模态消息或文本描述。

    root 给定(多模态):图片复制进 attachments,消息持 image_ref 稳定引用——
    日志/内存不带大段 base64,发送视图在 _fixed_history_view 还原为 data URL。
    root 为 None:保持旧行为,直接内联 data URL(兼容无 session 的调用)。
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
                    # 读不了就不存,退回内联路径让 image_data_url 报出同样的错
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
                   session: Session | None = None) -> None:
    """处理一条用户消息:循环执行 LLM → 工具,直到模型不再调工具。

    compact=True(/compact 或上下文压力触发):本轮是状态快照——不带 tools
    请求一次,把回复文本直接落盘 NOTES.md 后结束,模型没有机会吐巨型
    tool-call JSON(截断会让服务端解析 500)。

    session 提供状态归属:root(工具相对路径)、模型/预算、消息历史、状态统计。
    不传则构造临时 session 包住传入的 messages(兼容旧调用;状态统计落在
    模块级 _STATUS 上,CLI 单会话场景行为不变)。

    同一 root 同一时刻只允许一轮活跃 run;并发冲突直接拒绝,不排队。

    取消 = task.cancel()(Ctrl+C → io.interrupt);
    io.take_steers() 的运行中插话在每次迭代边界注入为普通 user 消息
    (行模式 IO 恒空;只有 web 模式 WebIO 提供运行中插话)。
    """
    io = io or IO()
    if session is None:
        session = Session(root=getattr(logger, "project_root", None) or os.getcwd())
        if messages is not None:
            session.messages = messages
        session.status = _STATUS  # 兼容:CLI/旧调用走模块级状态统计
        session.logger = logger
    else:
        messages = session.messages
    logger = session.logger
    if messages is None:
        messages = session.messages
    if _ACTIVE_RUNS.get(session.root, 0) > 0:
        io.write(f"  [rejected: a run is already active for {session.root}; only one run per project at a time]", "warn")
        return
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
    compacting = compact  # True 期间:请求不带 tools,回复文本直接写 NOTES.md
    compact_tries = 0

    try:
        append(await asyncio.to_thread(_build_user_message, user_input, session.root), injected=compact)
        for _ in range(MAX_ITERS):
            if compacting:
                compact_tries += 1
                if compact_tries > AUTO_COMPACT_MAX_ITER:
                    io.write("  [compact retries exhausted; NOTES.md not written]", "warn")
                    return

            # 迭代边界注入运行中排队的插话;compact 收尾阶段不注入,免得打乱状态快照
            if not compacting:
                for steer in io.take_steers():
                    append(await asyncio.to_thread(_build_user_message, steer, session.root))
                    # 大段粘贴的插话展开后有几百行,回显只留头尾,不刷屏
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
                io.write("  [interrupted, control returned]", "warn")
                return
            if usage is None:
                # API 错误(stream_step 已打印):伪 Error 消息不进 session,
                # _STATUS 保留上次值,状态栏不闪 0%;compact 中则重试
                if compacting:
                    append({"role": "user", "content": f"The previous request failed. {COMPACT_RETRY_PROMPT}"}, injected=True)
                    continue
                terminal = "error"
                return
            append(msg)
            prompt_tokens = usage["prompt"]
            completion_tokens = usage["completion"]
            estimated = False
            if prompt_tokens <= 0:
                # 服务器不回 usage:用估算做压力判断,不显示 0 假装空闲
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
            # 结构化 usage:单步明细落盘(折叠块/文件留档);轮级汇总在 run_end 发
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

            # compact: 摘要由我们落盘 NOTES.md(本迭代请求不带 tools,
            # 模型只能回纯文本);未完成/截断的快照只展示在终端,不覆盖上一版
            if compacting:
                content = msg.get("content") or ""
                problem = _snapshot_finish_problem(content, finish_reason)
                if problem is None:
                    result = await asyncio.to_thread(
                        tools.run_tool, "write_file", {"path": "NOTES.md", "content": content}, session.root)
                    if result.startswith("Wrote "):
                        io.write("  [compact done; NOTES.md written, /new will auto-restore it]", "warn")
                    else:
                        io.write(f"  [compact failed to write NOTES.md: {result}]", "warn")
                    return
                if finish_reason == "length":
                    io.write(f"  [incomplete snapshot: {problem}; NOTES.md not overwritten]", "warn")
                    return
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
                return

            if not msg.get("tool_calls"):
                if not compacting and io.pending_steers():
                    # 尾巴插话:不交回控制权,下一边界注入后继续回答(当场答完,队列清空)
                    continue
                return  # 模型交回控制权

            try:
                status = await _run_tool_calls(client, msg["tool_calls"], tool_repeat_counts, append, io, session)
            except (asyncio.CancelledError, KeyboardInterrupt):
                # 中断点在 _run_tool_calls 之外(极窄窗口),兜底补齐悬空的 tool_call_id
                answered = {m.get("tool_call_id") for m in messages if m.get("role") == "tool"}
                for tc in msg["tool_calls"]:
                    if tc["id"] not in answered:
                        append({"role": "tool", "tool_call_id": tc["id"], "content": "Error: interrupted by user."})
                status = "interrupted"
            if status == "interrupted":
                terminal = "interrupted"
                io.write("  [interrupted; unfinished tool calls marked interrupted, control returned]", "warn")
                return
            if status == "runaway":
                terminal = "runaway"
                io.write(f"  [identical tool call (same arguments) repeated {REPEAT_LIMIT} times; suspected runaway, control returned]", "warn")
                return

            # 上下文压力:投影下一次请求——上次 prompt 加上尚未计入的
            # 新结果(工具输出/插话);无 usage 时全量重估。根据设置自动 compact 或只警告一次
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
        raise
    finally:
        io.set_running(False)
        # 兜底:最后队列检查与结束之间的毫秒级窗口/中断场景的剩余插话,
        # 落账为正式 user 消息(可见、并入下次回答)——保证两次运行之间队列恒空
        try:
            for steer in io.take_steers():
                append(_build_user_message(steer, session.root))
        except Exception as e:  # noqa: BLE001 —— 兜底不能反过来吃掉 run 终态
            io.write(f"  [steer cleanup failed: {e}]", "warn")
        run.finish(terminal)
        session.run = None
        _ACTIVE_RUNS[session.root] = _ACTIVE_RUNS.get(session.root, 1) - 1
        if _ACTIVE_RUNS[session.root] <= 0:
            _ACTIVE_RUNS.pop(session.root, None)


async def _run_shell_direct(command: str, io: IO) -> None:
    """`!cmd`:直接给用户跑 shell,输出不进模型上下文。

    和 tools.run_bash 的区别:不截断、不写 overflow 文件(那是给模型翻页用的),
    完整输出直接打到终端。代价是每条 `!` 都是新进程,cd 不跨命令保留。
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
    """多行输入模式,以空行结束。"""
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
    """回显恢复的历史:last_n 预算只数"真实消息"(user/agent 文本)。

    两条真实消息之间的连续工具活动(assistant tool_calls)折叠成一行
    "→ N tool calls (bash×3, read_file)";自动注入的 compact/resume/pressure
    用户消息与 tool 结果不单独显示、不占预算;system 单独一行不占预算。
    """
    if last_n <= 0:
        return
    injected_indexes = injected_indexes or set()

    # 1) 归并为展示单元:real 条目 + 中间的 noise(工具名序列)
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
                continue  # 机械注入,不显示不占预算
            if not _content_display(m.get("content")):
                continue  # 空消息,不显示不占预算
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
        # role == "tool":折叠进 run,忽略
    if run:
        items.append(("noise", run))

    # 2) 预算:最后 last_n 条真实条目(system 除外,它总是显示)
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

    # 3) 渲染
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
    """task 边界的 KI 守卫:协程内抛出的 KeyboardInterrupt 若在 task 顶层结束,
    Task.__step 会把它重新抛进 event loop(协程 except 也接不住);在 task 内层
    先转成 CancelledError,统一为"取消"语义。"""
    try:
        return await coro
    except KeyboardInterrupt:
        raise asyncio.CancelledError


async def _spawn_turn(coro, io: IO) -> None:
    """把一段可中断工作(turn 或 !cmd)包成 task 挂到 io.current_turn,
    让 Esc / Ctrl+C 有精确的取消目标。"""
    task = asyncio.ensure_future(_guarded(coro))
    io.current_turn = task
    try:
        await task
    finally:
        io.current_turn = None


def _restore_session(target: str, logger: SessionLogger, io: IO) -> list[dict]:
    meta, restored, injected = SessionLogger.load_detailed(target)
    if not restored:
        raise ValueError("session file is empty or has an unrecognized format")
    # 只修内存视图,原始日志保持原样。
    repaired = _repair_missing_receipts(restored)
    if repaired:
        io.write(f"  [note: {repaired} tool call(s) were interrupted before their results were received;"
                 " marked as unknown; verify side effects before retrying]", "warn")
    logger.path = target
    # 全局账本:恢复时把会话的工作目录带回给 run(旧文件无 meta.root 则回退 cwd)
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
        pass  # 统计重算失败不阻塞恢复,下次 /resume 或新轮次再对齐
    io.write(f"  [restored {len(restored)} messages: {os.path.basename(target)}; recent messages echoed below]")
    _echo_messages(restored, RESUME_PRINT_N, io, injected_indexes=injected)
    if meta.get("model") and meta.get("model") != MODEL:
        io.write(f"  [note: session was created with model={meta['model']}, current={MODEL}; prefix cache may be invalidated]", "warn")
    return restored


async def repl_loop(client: AsyncOpenAI, messages: list, logger: SessionLogger, io: IO, sys_prompt: str) -> None:
    """REPL 主循环:读输入 → 分发命令 / run_turn。

    io.read_input 阻塞返回一条输入;EOFError/CancelledError = 退出。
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
            _skill_catalog()  # 刷新用户刚新增的 skills，但不改当前 system prompt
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
            else:  # 按文件名模糊匹配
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
            # 仅在新会话边界重建提示:/detect 后的模型/预算、新增的 AGENTS.md
            # 在此生效;进行中的会话前缀保持不变(保住 prefix cache)
            sys_prompt = _system_prompt(os.getcwd())
            messages = [{"role": "system", "content": sys_prompt}]
            logger.start(sys_prompt, root=os.getcwd())  # 开新 session 日志文件
            _STATUS["prompt_tokens"] = 0
            _STATUS["cached_tokens"] = 0
            _STATUS["messages"] = len(messages)
            # 自动从 NOTES.md 恢复状态,无需手工 read_file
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
            # 手动 compact:不带 tools 的快照迭代,回复文本落盘 NOTES.md 后停止;
            # 然后用户 /new 重开会自动恢复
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
    """行模式主协程:先跑 argv 里的初始任务(若有),再进 REPL。"""
    if initial:
        try:
            await _spawn_turn(run_turn(client, messages, initial, logger, io), io)
        except (asyncio.CancelledError, KeyboardInterrupt):
            io.write("  [current turn interrupted; session kept]", "warn")
    await repl_loop(client, messages, logger, io, sys_prompt)


def _run_line_mode(client: AsyncOpenAI, messages: list, logger: SessionLogger,
                   io: IO, sys_prompt: str, initial: str) -> None:
    """行模式驱动:自管 event loop(不走 asyncio.run,它的 SIGINT handler 会把
    KeyboardInterrupt 从 loop 内部抛出来,任务侧接不住)。

    Ctrl+C 的两种落点(C 路线:turn 中无常驻 prompt,终端处于 cooked 模式):
    - turn 运行中:SIGINT → run_until_complete 抛出 → 这里取消 io.current_turn
      (只中断当前轮,回提示符)
    - 提示符处:prompt_toolkit 收到 Ctrl+C 键 → prompt_async 抛 KeyboardInterrupt
      → read_input 译为 EOF → repl_loop 退出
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
                        t.cancel()  # turn 中:只中断当前轮,回提示符
                    elif not main_task.done():
                        main_task.cancel()  # 提示符处/其他:退出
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


def _migrate_sessions(source_root: str) -> None:
    """一次性迁移:把 <source_root>/.tiny-agent/sessions/ 搬进全局 ~/.tiny-agent/sessions/。

    搬前 tar 备份;meta 补 root=source_root;同名文件跳过(视为已迁移)。工件(attachments/
    outputs/deliverables)不搬——它们属于项目。"""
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


def main() -> None:
    global CTX_BUDGET, MODEL, PRESSURE_RATIO

    if "--web" in sys.argv:
        # 默认仍是 CLI;--web 切到本机 Web UI(单用户、指定项目)
        import web
        web.main([a for a in sys.argv[1:] if a != "--web"])
        return

    args = sys.argv[1:]
    resume = None
    migrate = False
    dir_arg = None
    while args and args[0].startswith("--"):
        a = args.pop(0)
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
            raise SystemExit(f"usage: tiny-agent [--dir <dir>] [--resume <file>] [--migrate-sessions]; unknown flag: {a}")
    if migrate:
        _migrate_sessions(os.getcwd())
        return
    project_root = os.path.abspath(dir_arg) if dir_arg else os.getcwd()
    if dir_arg:
        os.chdir(project_root)  # --dir:进程整体搬进项目(AGENTS.md/工具相对路径随之对齐)
    io = _make_terminal_io()

    def bwrite(text: str = "", style: str = "") -> None:
        io.write(text, style)

    # 自动探测 llama-server,除非环境变量或 .env 已显式指定 model 和 ctx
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
        bwrite(f"session log: {logger.path}", "dim")
    bwrite("Commands: /new | /resume | /paste | /compact | /skill | /status | /detect | /help | /exit(/quit) | !cmd runs a shell command")

    initial = " ".join(args)
    _run_line_mode(client, messages, logger, io, sys_prompt, initial)


if __name__ == "__main__":
    main()
