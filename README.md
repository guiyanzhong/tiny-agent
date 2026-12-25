# tiny-agent

A tiny, local-first agent harness designed for tight context budgets — friendly to small models, frugal on any model.

Most coding agents are designed around assumptions that don't hold for local models:
the model is very smart, the context is very large, prefill is fast, and cloud compute
is always available. tiny-agent is built for the opposite situation — a small model
(8B–35B) on a single consumer GPU, with a 32K–64K context window and slow prefill.
Small models are simply the hardest case of a universal condition — context is
finite and prefill is never free — so the same discipline keeps paying off on
larger models: less waiting, less cost, less context rot.
The constraints become design principles:

| Principle | Why |
|---|---|
| **Append-only conversation** | History is never rewritten, so llama.cpp's prefix cache only re-prefills the delta each turn |
| **Aggressive tool-output truncation** | At local prefill speeds every 1K tokens of tool output is seconds of waiting; overflow is spilled to disk and pageable |
| **Files as memory** | PLAN.md / NOTES.md carry state across sessions instead of relying on a huge context window |
| **One process, one session, one loop** | Parallelism is the operating system's job (run more processes); scheduling is cron's job |
| **OpenAI-compatible interface** | Works with llama.cpp, vLLM, Ollama, or any compatible endpoint — no vendor lock-in |
| **CLI-first** | Pipes, exit codes, and scripts are first-class; the web UI is just a single-session view of the same loop |

The whole harness is five small Python files with no framework and no build step.
You can read the entire thing in an afternoon — that's a feature.

## Quickstart

You need an OpenAI-compatible model server. The reference setup is
[llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-server` running a
Qwen3-class GGUF with a 32K–64K context, but any compatible endpoint works.

```bash
# 1. Start your model server (example: llama.cpp)
llama-server -m /path/to/model.gguf --port 8080 -c 49152

# 2. Install tiny-agent
git clone <this-repo>
cd tiny-agent
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt

# 3. Point it at your server (one-time)
mkdir -p ~/.tiny-agent
cat > ~/.tiny-agent/.env <<'ENVEOF'
TINY_AGENT_BASE_URL=http://127.0.0.1:8080/v1
TINY_AGENT_API_KEY=none
ENVEOF

# 4. Run it in the directory you want to work in
cd ~/some-project
python /path/to/tiny-agent/agent.py "write unit tests for utils.py"
```

A launcher script on your `$PATH` (a one-line wrapper) makes step 4 just `tiny-agent`.

## The constitution

> **tiny-agent = one process, one session, one agent loop. The ledger is persistent
> and resumable. CLI is the first citizen; web is a single-session view of the same loop.
> Cross-session parallelism belongs to the operating system (multiple processes);
> scheduling belongs to the system cron (+ one-shot tasks).**

In practice:

- **No in-process multi-session routing.** Want two agents? Start two processes.
  Want a dashboard? That's what terminal multiplexers and browser tabs are for.
- **No embedded scheduler.** `cron` + a one-shot invocation composes better than
  any in-process scheduler ever will.
- **No third-party multiplexer integration.** Compose, don't integrate.

Sessions are cheap and bound to their birth directory: every session ledger records
its working directory in its first line, and resuming the session resumes the directory.

## Usage

**Interactive REPL** — start in any project directory:

```
tiny-agent                     # interactive
tiny-agent "initial task"      # interactive, seeded with a task
tiny-agent --resume            # pick a past session to continue
tiny-agent --web               # local web UI: same loop, browser view
```

Interactive commands: `/new` `/resume` `/compact` `/paste` `/skill` `/status` `/detect` `/help` `/exit`

**One-shot mode** — for scripts and pipes: runs one turn, then exits. Stdout carries only the
turn's final answer (intermediate narration and diagnostics go to stderr; reasoning is never
rendered). The session is still logged and can be continued later with `--resume`.

*Integration contract for calling programs/agents:* consume **stdout only**, and never merge
stderr into it. Stderr is human-facing diagnostics — progress narration, warnings/errors, and
the `session log:` path. Exit codes are the machine-readable signal for failure (see below).

```
tiny-agent -p "task"           # one-shot: print the response and exit
tiny-agent --print < task.txt  # same, prompt read from stdin
```

Exit codes: `0` completed · `130` interrupted (Ctrl+C) · `1` any other terminal state
(LLM/tool error, concurrent run rejected, runaway tool loop, max iterations).

**Sessions & memory.** Every conversation is an append-only JSONL ledger in
`~/.tiny-agent/sessions/`. Long tasks are driven through files: the agent writes
PLAN.md/NOTES.md as it works, `/compact` snapshots state into NOTES.md, and a fresh
session resumes from it. The `recall` tool lets the agent search its own past sessions.

**Global memory.** `~/.tiny-agent/MEMORY.md` is appended to the system prompt in every
session, in every project (capped at `MEMORY_MAX_CHARS`, so it cannot eat the context
budget). Keep it to one-line facts — preferences, corrections, gotchas, decisions —
tagged `[source: <session>; added: <date>]`; no task state, no session summaries, no
secrets. Unlike `~/.tiny-agent/AGENTS.md` (a fallback a project AGENTS.md shadows),
MEMORY.md is always loaded.

**Dreaming.** `scripts/dream-memory.py` consolidates `MEMORY.md`: merge duplicates, drop stale
entries, keep the `[source: ...; added: ...]` tags, add nothing new. It skips when the file is
unchanged since the last dream (sha256 stamp) or shorter than 8 lines; writes to
`MEMORY.md.new`; runs deterministic checks (format, bounds, source tags); then a **second model**
reviews old vs new and must answer `VERDICT: PASS` before the new file replaces the old one —
otherwise the old one stands. Backups: `MEMORY.md.bak-<timestamp>` (last 10). Cron does the scheduling — daily is fine:
the script no-ops (0 tokens) when nothing changed, so a laptop that is not always on still
gets a run on the first day it is up. (Cron does not replay missed runs; use a systemd
timer with `Persistent=true` if you need catch-up.)

```sh
0 12 * * *   PATH=$HOME/.local/bin:/usr/bin:/bin $HOME/projects/tiny-agent/scripts/dream-memory.py >> $HOME/.tiny-agent/dream.log 2>&1
```

Models: `TA_DREAM_MODEL` (default `ZHIPU/GLM-5.4`) for the rewrite and `TA_DREAM_QA_MODEL`
(default `qwen4-max`) for the audit.

