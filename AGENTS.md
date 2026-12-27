# AGENTS.md — tiny-agent development guide

This repository is the tiny-agent core: a single-machine agent harness (Go, CLI-only).
Entry points for agents working on this repo:

## The constitution (one sentence)

**tiny-agent = one process, one session, one agent loop; the ledger is persistent and
resumable; CLI is the first citizen (composable pipes, correct exit codes). Cross-session
parallelism is the operating system's job (multiple processes); scheduling is the system
cron's job (+ one-shot).**

- Never build in-process multi-session routing, embedded schedulers, or third-party
  multiplexer integrations — that complexity belongs to the outside world, not this program.
- Session switching (new/resume) is serial replacement: refusing to switch
  while a run is active is an iron rule; if you need parallel, start another instance.

## Discipline

- CLI/one-shot is the first citizen — there is no web UI (the Python `--web` view is gone;
  the human portal belongs to bty/tracker/chat).
  One-shot `-p` has an integration contract for consuming programs/agents — stdout carries
  only the final answer; stderr is human diagnostics and must not be merged into it
  (documented in README, "One-shot mode" section). Don't break it with new stderr→stdout
  routing or stdout banners.
- The session ledger (jsonl), `TINY_AGENT_HOME` layout and the deliverables store are the
  contract — keep them byte-compatible with `legacy-python/` (the old Python implementation
  is the behavioural reference until it is deleted).
- `PLAN.md`/`NOTES.md` in the repo root are runtime task artifacts — never overwrite or commit them.
- Run focused tests while debugging; before handoff run `go test ./...`, `go vet ./...`,
  `gofmt -l .` and `git diff --check`; record actual results, mark unverified things as unverified.
- Core ships no domain tooling: no PDF/Office extraction, no OCR, no industry skills.
  If a feature needs heavy third-party libraries, it almost certainly belongs in an
  upper-layer skill repository, not here.
- Dependencies are load-bearing costs: every addition must justify itself against
  the "small models, limited hardware" mission. Licenses must be permissive
  (no AGPL/ copyleft runtime dependencies).

## Layout

Go implementation (repo root, package `main`; flat files mirroring the Python modules):

- `agent.go` — agent loop, stream step, tool-call batching, sub-agents, budgets, IO
- `session.go` — session ledger (jsonl), Session/Run state, events, receipt repair
- `tools.go` — tool implementations + truncation/spill logic (bash/read/write/edit/recall/web/image)
- `llm.go` — OpenAI-compatible wire types + hand-rolled SSE client
- `prompt.go` — system prompt generation (budget-aware)
- `deliverables.go` — output file tracking (content-addressed snapshots)
- `repl.go` — skills / AGENTS.md / global memory loading, session restore, REPL, migration
- `config.go` — env config (shell env > ~/.tiny-agent/.env > defaults), server props probing
- `main.go` — CLI entry (flag parsing, line/print drivers)
- `util.go` — small helpers (rune-safe truncation, JSON without HTML escaping)
- `*_test.go` — `go test .` (the PTY e2e needs /dev/ptmx + creack/pty)
- `scripts/dream-memory.py` — consolidate `~/.tiny-agent/MEMORY.md` (dreaming); run from cron
- `legacy-python/` — the original Python implementation (agent.py, tools.py, tests/, web.py,
  web_assets/ …), reference only; to be deleted after dogfood.
- `~/.tiny-agent/MEMORY.md` — user-level memory appended to every session's system prompt (capped by
  `MEMORY_MAX_CHARS`); `loadGlobalMemory()` in repl.go. Not part of the repo.
