# Harness maturity proposal — what to borrow from Devin, and where it lives

**Status:** REVIEWED — see `docs/review-harness-maturity-proposal.md` (3d76c59); premises hold.
Nothing here has been implemented. Revised in §9 (Revision 2, 2026-12-25).
**Written:** 2026-12-24 (UTC).
**Code facts below are measured against `11eaf3f` (HEAD at time of writing).** Line numbers will drift.

**Purpose of this document:** it is written *for an agent to review*, not for an agent to
execute. Do not start implementing from it. Read the "Review questions" section at the end
and answer those. If the premises are wrong, say so before anything else.

---

## 1. The question this answers

Devin (Cognition) is widely treated as the most mature autonomous coding agent. If the goal
is "tiny-agent should reach Devin-class maturity as a coding agent", where does that work
belong — in this core repo, or in an upper layer (a side-project of skills + CLI tools)?

This document argues: **mostly in an upper layer.** Of the eight maturity components
identified, five belong in an upper layer, two are already done well here, one conflicts with
the constitution (should not be built), and only two require core changes — one of which is a
*gap* rather than an increment.

---

## 2. What "Devin-class maturity" decomposes into

Sources are Cognition's own docs and engineering blog, read 2026-12-24.

| Component | What Devin actually does |
|---|---|
| Session Insights | Every finished session gets an automatic report: ACU usage, user-message count, size class (XS–XL; L and XL are flagged *unhealthy*), task classification (11 categories), an issue timeline with high/medium/low impact labels, and an improved prompt for next time. |
| Dynamic Workflows | A deterministic Python script orchestrates many agent sessions: fan out, pipe structured results between stages, record every call so a run is resumable (completed work replays instantly). Contrast with "managed Devins" (an agent baby-sitting child sessions by hand). |
| Memory + Dreaming | Memory is a Git repo of Markdown (`MEMORY.md` entry point). Entries are one-line bullets tagged `- <rule> [source: <session-id>; added: <date>]`. Each session gets its own checkout; stale writes retry rather than overwrite. "Dreaming" is a once-a-day background session that consolidates overlapping notes, drops stale ones, and adds missed lessons. Memory is written by the agent; **skills are written by humans** — that boundary is explicit. |
| Playbooks / Knowledge / Skills | Reusable prompt library, org-level knowledge on-boarded per session, SKILL.md procedures per repo/org. |
| Deliverable gate + verify loop | Control is compressed to the deliverable (a PR you review) instead of an approval per step. Devin Review reorganizes large diffs logically, Autofix fixes what it flags, and it works CI/lint until checks pass — the agent closes its own loop. |
| Devin Review / Stacked PRs | Logical diff grouping (with copy/move detection), and splitting big changes into ordered, reviewable stacks that land bottom-up. |
| Model routing (Fusion) | A frontier "lead" agent plus a cheap "sidekick" agent run in parallel, each with its own persistent, cacheable context. Routing is dynamic mid-session, and model switches are placed **at compaction points** because compaction triggers a cache miss anyway — so the switch is free. Reported ~35% cheaper at frontier quality. Cognition explicitly rejected "a model calls another model as a tool" because every consultation destroys the KV cache. |
| Context continuity | "Don't Build Multi-Agents": share the *full trajectory*, not a message; conflicting implicit decisions across contexts produce garbage; prefer single-threaded agents with compression over context-splitting. |
| Environment Blueprint → Snapshot | A repo-aware blueprint describes tools/deps/commands; Devin proposes it, you approve, a build produces a snapshot, and new sessions boot from the snapshot. |

---

## 3. Where each component belongs — the classification

| Component | Layer | Why |
|---|---|---|
| Session Insights | **upper** | The ledger is append-only JSONL under `~/.tiny-agent/sessions/`. An external script can read it. Run one extra `tiny-agent -p` session per day from `cron` to synthesize. Zero core change — **and it matches the constitution: scheduling is cron's job.** |
| Dynamic Workflows | **upper** | The `-p` integration contract (stdout carries only the final answer, stderr is human diagnostics, exit code is the machine signal) is *exactly* the interface an orchestrating script needs. A Python script fanning out `tiny-agent -p` is naturally resumable if it persists per-step results itself. |
| Playbooks / Knowledge / Skills | **upper** | Skills are the extension mechanism. Core deliberately ships no domain skill. |
| Deliverable gate + verify loop | **upper** (skill + CLI) | "Done" must be machine-verifiable — a verification SKILL.md (run the tests/lint, fix until green) plus an external `gh` script. |
| Devin Review / Stacked PRs | **upper** | Pure `git` / `gh` CLI work, exposed as scripts the agent calls via `bash`. |
| Memory | **split** | The *dreaming* pass (consolidate stale notes) = an external `cron` one-shot `-p` session — constitution-compliant. The *source-tagging discipline* (`[source: session_id; added: date]`) needs `prompt.py` to state the convention; a skill alone will drift. |
| Model routing (Fusion) | **core** | Two contexts, two clients, switch at compaction — impossible from outside. |
| Context continuity | **already good here** | Append-only history (prefix-cache friendly), `/compact`, files-as-memory (PLAN.md/NOTES.md), sub-agents capped at depth 1 returning a summary. This is stricter than most commercial harnesses. |
| Environment snapshot | **do not build** | Cloud-sandbox assumption. tiny-agent is local-first; the environment *is* this machine. If isolation is ever needed, wrap it outside (git worktree, container), not in core. |

---

## 4. The most important framing point — do not build "tools"

**In tiny-agent, the first form of a new capability is a CLI script + a SKILL.md that teaches
the agent to call it — not a new first-class tool.**

`bash` is the universal interface here, exactly as the shell is in Devin's architecture. That
is not a compromise; it is the design. Only capabilities that need a structured return value,
need in-loop context, or need a permission gate are worth promoting into a real tool.

This matters because `tools.py` hardcodes every tool schema (`bash` at 151, `read_file` 166,
`write_file` 184, `edit_file` 199, `load_skill` 215, `spawn_subagent` 229, `recall` 244,
`web_search` 271, `web_fetch` 286, `view_image` 301). There is no MCP client, no plugin
directory, no hooks. So "top-level tools" is not a layer an upper project can publish to —
which is precisely why an upper project should express new capability as CLI + skill.

---

## 5. The three things core would actually need

Ordered by priority. Items 1 and 2 are small; item 3 is not.

1. **A tool extension point — this is a gap, not an increment.**
   Tool schemas live in one hardcoded list in `tools.py`. An upper project cannot contribute a
   tool without patching core, so the extension story is "fork it". Minimal options, either:
   a `tools.d/*.py` convention, or an OpenAI-compatible MCP client. Until this exists, every
   side-project tool is a CLI wrapper — workable, but it caps the ceiling.

2. **`_load_skill()` (agent.py:552) does not tell the agent where the skill lives.**
   It returns the SKILL.md body plus "from built-in" or "from user". A skill that bundles
   `scripts/` has no way to reference them except by hardcoding
   `~/.agents/skills/<name>/scripts/...` in its own body — workable for user skills, broken for
   built-in skills (their root is the install directory). Returning the skill's directory path
   would make the "skill + script" story clean.

3. **Model routing (Fusion-style lead/sidekick, switch at compaction).** The only genuinely
   large core item. Lowest priority: it only becomes the bottleneck once the upper layer is
   producing enough work to care about cost.

---

## 6. Proposed upper-layer shape

One repo (working name `tiny-agent-workbench/`), four parts, **in this order**:

1. **`skills/` — accumulate five real coding skills first.** `verification` (run tests/lint,
   fix until green — defines "done"), `code-review`, `test-coverage`, `migration`,
   `bug-repro`. Fastest path to "maturity", and the part that needs the least architecture
   discussion.
2. **`insights/` — ledger reviewer.** Read `~/.tiny-agent/sessions/*.jsonl`, compute per-session
   usage / user-message count / size class (flag L and XL as unhealthy) / task category, and
   produce "how to improve the prompt next time" + "should this become a memory line". Run it
   from `cron` once a day via a one-shot `-p` session. **Highest return in the whole list** —
   this is the "a harness is a dataset" idea made concrete, with no core change.
3. **`bin/` — new capability as CLI** (`ta-review`, `ta-prs` for stacked PRs, `ta-plan`), each
   paired with a SKILL.md that teaches when to call it.
4. **`workflows/` — orchestration as code.** Python scripts that fan out `tiny-agent -p`, persist
   each step's result, and skip completed steps on re-run.

**Explicit non-goal:** do not simulate multi-level agent orchestration inside skills. The
depth-1 sub-agent that returns a summary is a deliberate conservative choice; working around it
from a skill walks straight into the multi-agent failure mode described in §2's last row.

---

## 7. Verification — how "maturity went up" would be proven

Not by feel. The last row of §2 also carries the lesson: **verifiability is part of maturity.**
A small task set belongs in the upper-layer repo alongside the skills — 10–15 real small tasks,
each with a machine-checkable definition of done. Re-run the set whenever a capability is added
and record the score. Without that baseline, "Devin-class" is not a testable claim.

---

## 8. Review questions

Answer these; the premises matter more than the plan.

1. **Is the §3 classification right?** Specifically: is anything listed as "upper" actually
   impossible without core changes (beyond the three in §5)?
2. **Is §5.1 really a gap?** Or is "CLI + skill covers everything" the honest position, and a
   tool extension point is speculative engineering? Argue both sides; we have a standing bias
   against adding extension machinery before it is needed.
3. **Is §5.2 actually broken in practice?** Check `_load_skill` and `_skill_catalog`. Is the
   hardcoded `~/.agents/skills/<name>/` path acceptable if the upper layer only ships user
   skills (never built-in ones)?
4. **Is `spawn_subagent`'s depth-1 + summary-only contract a strength or a limit** for the
   coding-agent use case? Is there a concrete task in the §6 skill list that it would block?
5. **Is the ledger actually rich enough** to compute Session Insights-style metrics — usage,
   message counts, size class, task category? If not, what is missing (and is *adding fields
   to the ledger* a core change worth making)?
6. **What is missing from this list entirely?** Name the top thing a Devin user would notice
   within ten minutes of using tiny-agent, that this document does not mention.
7. **Constitution check.** Does anything proposed here violate "one process, one session, one
   loop; parallelism is the OS's job; scheduling is cron's job"? Be specific about which line.

---

## 9. Revision 2 (2026-12-25)

Folds in the review (`docs/review-harness-maturity-proposal.md`, 3d76c59) and the discussion
that followed. §1–§8 are kept as written — that is the text the review answered. Where this
section disagrees with them, this section wins.

### 9.1 Verdict and order of work

The review found the premises hold and the §3 classification correct; §3 stands as written.
Two of §5's three core items are real (the extension point was deferred, not dismissed).
Nothing has been implemented yet.

Order of work — the review's recommended order, with §7's task baseline restored at position 0
(the review's list had dropped it):

0. **The task set (§7)** — 10–15 real small tasks, each with a machine-checkable definition of
   done. Without it no later claim of "maturity went up" is testable.
1. **core, one line**: `_load_skill` (agent.py:552) also returns the skill's own directory.
   The path is already in hand at `_AVAILABLE_SKILLS[name][0]`; only the string is missing.
2. **upper layer**: the five coding skills, then `insights/` (highest return, zero core change).
3. **long-process**: one sentence in the `bash` tool description (background via
   `setsid`/`nohup` + log redirect + poll the log) plus a `long-process` skill. Verified: `bash`
   has no background mode — `killpg` on timeout stops the whole process tree, so a dev server
   started the naive way dies.
4. **tool extension point**: deferred — trigger revised in §9.3.
5. **Fusion**: not now.

### 9.2 A core gap the original §5 missed: there is no approval gate

Verified: `agent.py` / `tools.py` contain no approve/confirm/permission machinery — `bash`
runs unconditionally. On your own machine that is fine. The moment the agent works in an
environment holding someone else's credentials or production access, "the skill promises to be
careful" is not a control; the harness has to enforce it. This is a core item, and in
customer-facing scenarios it arrives **before** the tool extension point — so it is deferred on
the same reasoning as §9.3, not forgotten.

### 9.3 Trigger condition, revised: from a count to a scenario

The review's trigger ("≥3 CLI wrappers needing structured returns or a permission gate, or a
second consuming program appears") is a count, and a count is the wrong shape: the same number
means different things in different scenarios. Replace it with four scenario criteria — **when
a real scenario meets any one of them, build the core extension**:

1. **A gate the harness must enforce** — approval/permission cannot be a skill's promise.
2. **A structured return the harness itself consumes** — control flow depends on the result,
   rather than the result merely being handed back to the context.
3. **Distribution across many environments** — per-customer or per-project scope, packaging,
   versioning; not a pile of files in `~/.agents/skills`.
4. **A long-lived connection or persistent state** — database, API session, browser; a
   one-shot CLI call cannot express it.

Until one of those is met, CLI + skill is the honest position.

Two scenarios that bound the range (kept anonymous on purpose):

- **A domain pack for a non-programmer practitioner** — document extraction, a domain rule
  set, and templates. All of it is CLI + skill; heavy parsing libraries stay upper-layer per
  `AGENTS.md`. It does **not** trigger the core extension. What it hits first is item 1 above
  (a skill must find its own bundled scripts).
- **Forward-deployed work at a customer site** — customer credentials and production access, a
  different tool set per customer, customer-side scripts that also call the agent. This meets
  criteria 1, 3 and 4 at once. It is the strongest legitimate trigger for the core extension
  point, and it will likely hit the approval gate (§9.2) before the extension point.

### 9.4 The upper layer is organized as packs from day one

One pack = `skills/` + `bin/` + `install.sh` + a version. The domain pack and each customer's
FDE pack are then the same shape, so on-site work needs no restructuring. The convention is
cheap to set now and expensive to retrofit.

### 9.5 Corrections to the review's Q5 (kept here, not in the review itself)

The review is a dated record of what the reviewer said; it is not edited. Two corrections:

- The `run_usage` fields are `model, steps, prompt, completion, cached, reasoning, ctx,
  ctx_budget, estimated, dur, msg_index` (`usage_snapshot()`, agent.py:1232–1242). There is
  **no** message-count field and no rounds field: user-message count is the number of
  `message` events with `role == "user"`, and rounds is the number of `run_usage` events.
- **`estimated` must be respected.** On a local model, token counts are estimates; mixing
  estimated and reported usage into one metric makes it incomparable.

The review's conclusion on Q5 still stands: the ledger is rich enough, and adding fields to it
is not worth a core change.

---

## 10. Revision 3 (2026-12-25)

Later the same day, after another round of argument. Two conclusions changed; the core edits
they imply are implemented in this revision. Where this section disagrees with §9, this section
wins.

### 10.1 CLI is the extension mechanism — the tool extension point is dropped

A CLI can take a JSON argument, validate it, and return a non-zero exit code with an error
message on stderr — which is what schema validation and a failed tool call give you. So
"structured arguments" no longer argues for a first-class tool.

What is genuinely tool-only is narrow: harness-internal actions that are not executables
(asking the user, spawning a sub-agent), returning non-text content in one step, and avoiding
the shell-quoting layer. Even an approval gate does not demand a tool registry — it can live in
the bash layer as a policy matching a command's executable or prefix.

Meanwhile a CLI has properties a tool list does not: it composes with pipes, the same command
works for a human in a terminal, and it costs no prompt tokens until a skill mentions it —
which matters most on the small-context models this project is built for.

So the tool extension point leaves the list (was deferred in §9.1 item 4; now **dropped**).
Criterion 1 of §9.3 does not imply a tool registry; it implies a policy on bash. Criterion 4 (a
long-lived connection or persistent state) is the one case still pointing at something real: the
upper layer owns a local daemon with a CLI front-end — a process of its own, still not a core tool
registry.

### 10.2 Per-project scope is what criterion 3 actually triggered

`cwd` is the key, and no new flag is needed: `--dir` already chdirs, and a session's root is
recorded in the ledger and restored into the session metadata on resume (it does not chdir
or rescan). The precedent is AGENTS.md, which already
resolves `<root>/.tiny-agent/AGENTS.md` > `<root>/AGENTS.md` > global.

Skills follow that key: `<root>/.tiny-agent/skills`, with built-in < user < project on a name
collision (the later root wins), tagged `[project]` in the catalog. A project-scoped CLI is
just a file in the repository that a skill points at — no PATH change. The source tag is also
the reminder that a project skill arrives with the repository (the same prompt-injection
surface as AGENTS.md).

Known limitation, recorded with its trigger: `_AVAILABLE_SKILLS` is one module-level table. With a
root-keyed catalog, a process serving sessions from different roots — or a resume that lands in a
different directory — can read the *last* rebuilt catalog rather than its own. Thread the root
through tool dispatch (or re-scan at `load_skill`) when multi-root web sessions or cross-dir
resume become a real workflow; not before.

### 10.3 The core list after this revision

| # | Item | Status |
|---|---|---|
| 1 | `_load_skill` reports the skill's own directory | done (`10de2ee`) |
| 2 | project-level skill root (`<root>/.tiny-agent/skills`) | done (this revision) |
| 3 | `bash` tool description: how to leave a long-running process | done (this revision) |
| 4 | tool extension point | dropped (§10.1) |
| 5 | approval / permission gate | deferred — trigger: a customer-facing environment (§9.2) |
| 6 | model routing (Fusion) | not now |

Nothing else is outstanding on the core side; whatever remains of "Devin-class maturity" lives
in the upper layer (`tiny-agent-swe`, which supersedes the §6 working name `tiny-agent-workbench`).
§9.1 item 0 — the task baseline — is not a core item: it lives in `tiny-agent-swe`, built but not
yet scored.
