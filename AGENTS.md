# AGENTS.md — tiny-agent development guide

This repository is the tiny-agent core: a single-machine agent harness.
Entry points for agents working on this repo:

## The constitution (one sentence)

**tiny-agent = one process, one session, one agent loop; the ledger is persistent and
resumable; CLI is the first citizen (composable pipes, correct exit codes); web is a
single-session view of the same loop. Cross-session parallelism is the operating
system's job (multiple processes); scheduling is the system cron's job (+ one-shot).**

- Never build in-process multi-session routing, embedded schedulers, or third-party
  multiplexer integrations — that complexity belongs to the outside world, not this program.
- Session switching (web/CLI new/resume) is serial replacement: refusing to switch
  while a run is active is an iron rule; if you need parallel, start another instance.

## Discipline

- CLI/one-shot is the first citizen; web (`--web`) is only a local observation window:
  `web.py` stays single-file, embedded HTML, no frameworks, no build chain.
  One-shot `-p` has an integration contract for consuming programs/agents — stdout carries
  only the final answer; stderr is human diagnostics and must not be merged into it
  (documented in README, "One-shot mode" section). Don't break it with new stderr→stdout
  routing or stdout banners.
- `PLAN.md`/`NOTES.md` in the repo root are runtime task artifacts — never overwrite or commit them.
- Run focused tests while debugging; before handoff run `python3 -m pytest tests/ -q` and
  `git diff --check`, record actual results, mark unverified things as unverified.
- Core ships no domain tooling: no PDF/Office extraction, no OCR, no industry skills.
  If a feature needs heavy third-party libraries, it almost certainly belongs in an
  upper-layer skill repository, not here.
- Dependencies are load-bearing costs: every addition must justify itself against
  the "small models, limited hardware" mission. Licenses must be permissive
  (no AGPL/ copyleft runtime dependencies).

## Layout

- `agent.py` — agent loop, CLI REPL, session ledger, context management
- `tools.py` — tool implementations + truncation/spill logic
- `prompt.py` — system prompt generation (budget-aware)
- `web.py` — single-file web UI (starlette + embedded HTML/JS)
- `deliverables.py` — output file tracking
- `tests/` — pytest; no network access required
- `scripts/dream-memory.py` — consolidate `~/.tiny-agent/MEMORY.md` (dreaming); run from cron
- `~/.tiny-agent/MEMORY.md` — user-level memory appended to every session's system prompt (capped by `MEMORY_MAX_CHARS`); `_load_global_memory()` in agent.py. Not part of the repo.
