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
mkdir -p ~/.config/tiny-agent
cat > ~/.config/tiny-agent/.env <<'ENVEOF'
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

**Dreaming.** `scripts/dream-memory.py` runs one one-shot session that rewrites MEMORY.md —
merge duplicates, drop stale entries, keep the `[source: ...; added: ...]` tags, add nothing
new. The previous version is kept as `MEMORY.md.bak-<timestamp>` and restored if the run
fails. Schedule it with cron (scheduling is cron's job):

```sh
0 4 * * *   python3 $HOME/projects/tiny-agent/scripts/dream-memory.py >> $HOME/.tiny-agent/dream.log 2>&1
```

**Project conventions.** Drop an `AGENTS.md` in your project root (or `.tiny-agent/AGENTS.md`)
and it's appended to the system prompt — project-specific rules, test commands,
terminology — so you never repeat yourself.

**Skills.** Skills are directories with a `SKILL.md` (Agent Skills format: YAML frontmatter
with `name`/`description`, body is instructions). The system prompt carries only the
one-line catalog; the agent loads full instructions on demand with `load_skill`.
Skills are discovered from `skills/` next to the installation and `~/.agents/skills/`.
The core ships no skills — they belong to your application layer.

## Configuration

Environment variables, highest priority first: shell env → `~/.config/tiny-agent/.env` → defaults.
tiny-agent deliberately does **not** read `.env` in your project directory.

| Variable | Default | Meaning |
|---|---|---|
| `TINY_AGENT_BASE_URL` | `http://localhost:8080/v1` | OpenAI-compatible endpoint |
| `TINY_AGENT_MODEL` | `local` | Model name (llama-server ignores it; cloud endpoints need a real one) |
| `TINY_AGENT_CTX` | auto-detected | Context budget in tokens (auto-probed from llama-server `/props`) |
| `TINY_AGENT_API_KEY` | `none` | API key — reads only this, never `OPENAI_API_KEY` |
| `TINY_AGENT_MULTIMODAL` | `0` | `1` if the model accepts image input |
| `TINY_AGENT_WEB` | `0` | Enable `web_search`/`web_fetch` tools |
| `TAVILY_API_KEY` | — | Required for `web_search` |
| `TINY_AGENT_SHOW_REASONING` | `1` | Render reasoning summaries in the terminal |
| `TINY_AGENT_MEMORY` | `1` | Load `~/.tiny-agent/MEMORY.md` and tell the agent to append to it; `0` for clean runs (benchmarks, customer sites) |
| `TINY_AGENT_MAX_ITERS` | `200` | Hard iteration cap per user message (backstop only) |

## Tools

`bash` · `read_file` · `write_file` · `edit_file` — the UNIX quartet, with strict
character budgets and spill-to-disk paging. Plus `view_image` (multimodal models),
`web_search`/`web_fetch` (opt-in), `load_skill`, `spawn_subagent`, and `recall`.

Read-only tool calls in one batch run in parallel; any write makes the batch serial.
Bash runs with stdin closed — interactive commands fail fast instead of hanging.

Deliberately **not** built in: PDF/Office extraction, OCR, or any domain-specific
machinery. The agent already knows how to `pip install` and write a thirty-line
script — specialized tooling belongs in skills and your application layer, not the core.

## Development

```bash
pip install -r requirements.txt
python3 -m pytest tests/ -q
```

Layout: `agent.py` (loop/CLI/sessions) · `tools.py` (tool implementations + truncation) ·
`prompt.py` (system prompt) · `web.py` (single-file web UI, embedded HTML, no framework) ·
`deliverables.py` (output file tracking) · `tests/` (pytest, no network).

## License

Apache-2.0. Vendor assets under `web_assets/` (KaTeX, mermaid) are MIT-licensed;
see `web_assets/README.md`.
