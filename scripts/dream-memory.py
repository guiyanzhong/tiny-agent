#!/usr/bin/env python3
"""dream-memory — consolidate the global memory file (dreaming), with a QA gate.

Flow:
  1. skip when MEMORY.md is unchanged since the last dream (sha256 stamp) or too short;
  2. back it up (MEMORY.md.bak-<timestamp>, the last 10 are kept);
  3. one one-shot `tiny-agent -p` session rewrites it into MEMORY.md.new;
  4. deterministic checks: line format, line bounds, source tags preserved, no new sources;
  5. a SECOND, different model reviews old vs new and must answer `VERDICT: PASS`;
  6. only then `os.replace(MEMORY.md.new -> MEMORY.md)`; otherwise .new is discarded.

Schedule it with cron — scheduling is cron's job (the script no-ops when nothing changed,
so a daily run costs nothing and catches the first day the machine is on):

    0 12 * * *   PATH=$HOME/.local/bin:/usr/bin:/bin $HOME/projects/tiny-agent/scripts/dream-memory.py >> $HOME/.tiny-agent/dream.log 2>&1

Environment:
    TINY_AGENT_HOME    default ~/.tiny-agent
    TA_DREAM_AGENT     default `tiny-agent` (the command; `-p <prompt>` is appended)
    TA_DREAM_MODEL     model for the dream call     (default ZHIPU/GLM-5.4)
    TA_DREAM_QA_MODEL  model for the QA call        (default qwen4-max)
    TA_DREAM_FORCE=1   run even when unchanged or under MIN_LINES
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MEMORY_MAX_LINES = 40
MIN_LINES = 8            # fewer lines than this: nothing worth consolidating yet
MAX_LINE_CHARS = 600
TIMEOUT = 600
DEFAULT_DREAM_MODEL = "ZHIPU/GLM-5.4"
DEFAULT_QA_MODEL = "qwen4-max"

DREAM_PROMPT = """Consolidate the global memory file at {old} into a new file at {new}.

Read {old}. Do NOT modify it. Write the consolidated version to {new}.

The file holds one-line facts, each tagged like `[source: ...; added: ...]`:
- merge duplicate or overlapping entries into one line (keep all their source tags);
- drop entries that are stale or contradicted by a newer one;
- keep one line per fact, in the form: - <fact> [source: <source>; added: <date>]
- add no new facts — invent nothing;
- keep the file under {max_lines} lines; if it is longer, drop the least important entries.
Do not modify any other file. Finish by printing the final file content."""

QA_PROMPT = """You are auditing a rewrite of a memory file. Compare OLD and NEW below.

OLD:
---
{old_text}
---

NEW:
---
{new_text}
---

The rewrite was allowed to merge duplicate entries and to drop stale or contradictory ones.
It was NOT allowed to invent a fact, drop a still-valid fact, lose a source tag, or change
a fact's meaning.

Reply with exactly one first line — `VERDICT: PASS` or `VERDICT: REJECT` — then up to five
lines of reasons. REJECT if anything was invented, silently dropped, or a tag was lost."""


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sources(text: str) -> set[str]:
    """The source ids referenced by `[source: ...; added: ...]` tags (comma/semicolon separated)."""
    out: set[str] = set()
    for m in re.finditer(r"\[source:\s*([^\]]+?)(?:;\s*added:|\])", text):
        for part in re.split(r"[;,]", m.group(1)):
            part = part.strip()
            if part:
                out.add(part)
    return out


def _validate(new_text: str, old_text: str) -> list[str]:
    """Deterministic checks on the rewritten memory. Returns a list of problems (empty = ok)."""
    problems: list[str] = []
    lines = [l for l in new_text.splitlines() if l.strip()]
    old_lines = [l for l in old_text.splitlines() if l.strip()]
    if not lines:
        return ["empty"]
    if len(lines) > MEMORY_MAX_LINES:
        problems.append(f"too many lines: {len(lines)} > {MEMORY_MAX_LINES}")
    if len(lines) * 2 < len(old_lines):
        problems.append(f"lost more than half the lines: {len(old_lines)} -> {len(lines)}")
    for i, line in enumerate(lines, 1):
        if not line.lstrip().startswith("- "):
            problems.append(f"line {i} does not start with '- '")
        if "[source:" not in line or "; added:" not in line:
            problems.append(f"line {i} lost its [source: ...; added: ...] tag")
        if len(line) > MAX_LINE_CHARS:
            problems.append(f"line {i} is {len(line)} chars (> {MAX_LINE_CHARS})")
    old_src, new_src = _sources(old_text), _sources(new_text)
    missing = sorted(old_src - new_src)
    invented = sorted(new_src - old_src)
    if missing:
        problems.append(f"source tags lost: {missing}")
    if invented:
        problems.append(f"source tags invented: {invented}")
    return problems


def _run_agent(prompt: str, model: str) -> tuple[int, str]:
    """One one-shot tiny-agent run with TINY_AGENT_MODEL overridden; returns (rc, stdout)."""
    cmd = os.environ.get("TA_DREAM_AGENT", "tiny-agent").split() + ["-p", prompt]
    env = {**os.environ, "TINY_AGENT_MODEL": model}
    work = Path(tempfile.mkdtemp(prefix="ta-dream-"))
    try:
        proc = subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=TIMEOUT, env=env)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, f"agent run failed: {exc}"
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return proc.returncode, proc.stdout or ""


def main() -> int:
    home = Path(os.environ.get("TINY_AGENT_HOME") or Path.home() / ".tiny-agent")
    memory = home / "MEMORY.md"
    if not memory.is_file():
        print("dream-memory: no MEMORY.md")
        return 0
    old_text = memory.read_text(encoding="utf-8")
    old_lines = [l for l in old_text.splitlines() if l.strip()]
    if not old_lines:
        print("dream-memory: empty MEMORY.md")
        return 0

    force = os.environ.get("TA_DREAM_FORCE") == "1"
    stamp_path = home / ".dream-stamp"
    if not force:
        if stamp_path.is_file() and stamp_path.read_text(encoding="utf-8").strip() == _sha(old_text):
            print("dream-memory: unchanged since the last dream — skip")
            return 0
        if len(old_lines) < MIN_LINES:
            print(f"dream-memory: only {len(old_lines)} lines (< {MIN_LINES}) — skip")
            return 0

    backup = memory.with_name(f"MEMORY.md.bak-{time.strftime('%Y%m%d-%H%M%S')}")
    shutil.copy2(memory, backup)
    for old in sorted(home.glob("MEMORY.md.bak-*"))[:-10]:  # keep the last 10 backups
        old.unlink(missing_ok=True)

    new_path = memory.with_name("MEMORY.md.new")
    new_path.unlink(missing_ok=True)
    dream_model = os.environ.get("TA_DREAM_MODEL", DEFAULT_DREAM_MODEL)
    rc, _out = _run_agent(
        DREAM_PROMPT.format(old=memory, new=new_path, max_lines=MEMORY_MAX_LINES), dream_model)
    if rc != 0 or not new_path.is_file():
        new_path.unlink(missing_ok=True)
        print(f"dream-memory: dream call failed (rc={rc}) — memory untouched")
        return 1
    new_text = new_path.read_text(encoding="utf-8")

    problems = _validate(new_text, old_text)
    if problems:
        new_path.unlink(missing_ok=True)
        print("dream-memory: deterministic checks failed — memory untouched")
        for p in problems:
            print("  -", p)
        return 1

    qa_model = os.environ.get("TA_DREAM_QA_MODEL", DEFAULT_QA_MODEL)
    rc, qa_out = _run_agent(
        QA_PROMPT.format(old_text=old_text.strip(), new_text=new_text.strip()), qa_model)
    first = (qa_out.strip().splitlines() or [""])[0].strip()
    if rc != 0 or "VERDICT: PASS" not in first.upper():
        new_path.unlink(missing_ok=True)
        print(f"dream-memory: QA did not pass (rc={rc}, first line={first!r}) — memory untouched")
        print(qa_out.strip()[:500])
        return 1

    os.replace(new_path, memory)
    stamp_path.write_text(_sha(new_text), encoding="utf-8")
    print(f"dream-memory: {len(old_lines)} -> {len(new_text.splitlines())} lines; "
          f"backup {backup.name}; QA PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
