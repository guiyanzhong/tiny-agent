# Harness maturity proposal — what to borrow from Devin, and where it lives

**Status:** PROPOSAL, awaiting review. Nothing here has been implemented.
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
