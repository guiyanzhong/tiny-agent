#!/usr/bin/env python3
"""dream-memory — consolidate the global memory file (dreaming).

One one-shot `tiny-agent -p` session rewrites ~/.tiny-agent/MEMORY.md: merge duplicates,
drop stale or contradictory entries, keep the `[source: ...; added: ...]` tags, add nothing
new. The previous version is kept as MEMORY.md.bak-<timestamp> and restored if the run fails.

Schedule it with cron — scheduling is cron's job:

    0 4 * * *   python3 $HOME/projects/tiny-agent/scripts/dream-memory.py >> $HOME/.tiny-agent/dream.log 2>&1

Environment:
    TINY_AGENT_HOME   default ~/.tiny-agent
    TA_DREAM_AGENT    default `tiny-agent` (the command; `-p <prompt>` is appended)
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MEMORY_MAX_LINES = 40
TIMEOUT = 600

PROMPT = """Consolidate the global memory file at {path}.

It holds one-line facts, each tagged like `[source: ...; added: ...]`.

Read it, then write the consolidated version back to the same path:
- merge duplicate or overlapping entries into one line;
- drop entries that are stale or contradicted by a newer one;
- keep one line per fact, in the form: - <fact> [source: <source>; added: <date>]
- add no new facts — invent nothing;
- keep the file under {max_lines} lines; if it is longer, drop the least important entries.
Do not modify any other file. Finish by printing the final file content.
"""


def main() -> int:
    home = Path(os.environ.get("TINY_AGENT_HOME") or Path.home() / ".tiny-agent")
    memory = home / "MEMORY.md"
    if not memory.is_file() or not memory.read_text(encoding="utf-8").strip():
        print("ta-dream: no memory to consolidate")
        return 0

    before = memory.read_text(encoding="utf-8")
    backup = memory.with_name(f"MEMORY.md.bak-{time.strftime('%Y%m%d-%H%M%S')}")
    shutil.copy2(memory, backup)
    for old in sorted(home.glob("MEMORY.md.bak-*"))[:-10]:  # keep the last 10 backups
        old.unlink(missing_ok=True)

    cmd = os.environ.get("TA_DREAM_AGENT", "tiny-agent").split() + [
        "-p", PROMPT.format(path=str(memory), max_lines=MEMORY_MAX_LINES),
    ]
    work = Path(tempfile.mkdtemp(prefix="ta-dream-"))
    try:
        proc = subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=TIMEOUT)
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"ta-dream: agent run failed: {exc}")
        return 1
    finally:
        shutil.rmtree(work, ignore_errors=True)

    after = memory.read_text(encoding="utf-8") if memory.is_file() else ""
    if proc.returncode != 0 or not after.strip():
        shutil.copy2(backup, memory)  # the agent failed — put the old memory back
        print(f"ta-dream: bad result (rc={proc.returncode}); restored {backup.name}")
        return 1

    print(f"ta-dream: {len(before.splitlines())} -> {len(after.splitlines())} lines; backup {backup.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
