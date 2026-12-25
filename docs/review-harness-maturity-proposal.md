# Review: harness-maturity-proposal.md

**Reviewer:** tiny-agent session, 2026-12-24.
**Reviewed against:** `c16f3b3` (HEAD; proposal facts stated against `11eaf3f` — no drift found).
**Verdict:** premises hold. Classification correct, two of three core items are real, no
constitution violations. Proceed in the order given at the end.

## Q1 — §3 classification

Correct, verified against code. Every "upper" item is achievable through the ledger
(`~/.tiny-agent/sessions/*.jsonl`), the `-p` contract (stdout = final answer only,
stderr = diagnostics, exit code = signal), and bash. One correction to its weight, not its
place: `prompt.py` is 58 lines total, so the memory source-tag convention
(`[source: session_id; added: date]`) is a 1–2 line core change — smaller than "split"
suggests. Keep it in core, but it is not a project.

## Q2 — is the tool extension point (§5.1) really a gap?

Both sides are real; verdict is **defer, with a written trigger condition**.

- For "gap": `_BASE_TOOLS_SPEC` (tools.py:147) is one hardcoded list; no MCP client, no
  plugin dir, no hooks. The upper layer cannot contribute a tool without patching core.
  Capabilities needing structured returns or permission gating cannot be expressed as
  CLI + skill.
- Against: bash is the universal interface — that is the design, not a compromise
  (proposal §4 says this itself). The mission is small models: more top-level tools means
  worse tool selection and more context spent on schemas — for 8B–35B models this is a
  real cost, not a style preference. Extension machinery (load order, name collisions,
  schema validation, a new security surface) is exactly the "extension machinery before
  it is needed" the standing bias warns about.

**Trigger condition (write it down, or "defer" decays into "never decide"):** build the
extension point when the upper layer accumulates ≥3 CLI wrappers that need structured
return values or a permission gate, or when a second consuming program appears. Until
then, CLI + skill is the honest position.

## Q3 — `_load_skill` (§5.2)

Confirmed. `_load_skill` (agent.py:552) returns the body plus `from built-in` / `from
user` only. The path is already in hand — `_AVAILABLE_SKILLS[name][0]` — it just isn't
surfaced. Hardcoding `~/.agents/skills/<name>/scripts/...` works for user skills and is
broken for built-in skills (their root is the install directory: git checkout, site-packages,
brew — each differs).

If the upper layer ships only user skills, the hardcoded path is acceptable short-term.
But the fix is cheaper than the discipline: one line in `_load_skill`, e.g.

```
return f"Loaded skill {name!r} from {source} ({path}):\n\n{content}"
```

Do this first — it unblocks the whole "skill + bundled scripts" story at near-zero risk.

## Q4 — `spawn_subagent` depth-1 + summary-only

Strength, not limit. Verified: depth check refuses recursion (agent.py:1628–1632) and the
sub-prompt demands a concise summary (1636). This is the "Don't Build Multi-Agents"
position made structural: the summary is the interface, the parent's context stays clean,
and small models degrade fastest in orchestration roles. None of the §6 skills
(verification, code-review, test-coverage, migration, bug-repro) needs depth 2. The
apparent limitation — sub-agent is a separate session with no shared in-context memory —
is covered by the actual shared memory: same working directory, file artifacts.
Do not loosen this contract.

## Q5 — is the ledger rich enough for Session Insights?

Yes, verified. Event shapes in the JSONL: `message` (role/content, `injected` flag),
`usage` (per LLM step: ts + token fields), `run_usage` (per round: prompt/completion/
cached tokens, message count, rounds, calls — see `_STATUS` at agent.py:713).

- usage metrics: yes, including cache-hit ratio
- user-message count: yes
- size class (XS–XL): yes, from token totals or ledger size
- task category: not stored — and should not be; classification is the upstream session's
  job, which is the whole point of the upper layer
- issue timeline: not stored; heuristic reconstruction from tool errors / nonzero rc /
  `timeout` status is noisy but workable

**Adding fields to the ledger is a core change not worth making.** The two absent signals
(task class, user acceptance) are not fixable by schema: one belongs upstream, the other
does not exist in a CLI workflow (user-message count is the same proxy Devin uses).

## Q6 — what the proposal misses entirely

1. **Long-running process story — the thing a Devin user hits within ten minutes.**
   Verified: bash has timeout + process-tree kill (`_run_shell`, tools.py:486–508),
   streaming spill (`_StreamKeeper`), stdin = /dev/null — and no background mode. "Start
   the dev server, curl it next turn" is impossible: the server gets killed at timeout.
   `setsid nohup ... >log 2>&1 &` works today but is undocumented and small models will
   not find it reliably. Fix is not a new tool: add one sentence to the bash tool
   description (background via `setsid`/`nohup` + log redirect + poll the log) and ship a
   `long-process` skill in the upper layer.
2. **Plan-approval gate.** Devin shows a plan before executing; tiny-agent has the
   PLAN.md convention but no checkpoint. Cheap upper-layer fix: two-phase `-p` (plan
   session exits, human approves, exec session resumes from PLAN.md).
3. **The proposal's own §6 gap: no worktree-per-task wrapper.** §3's last row correctly
   puts environment isolation outside core, but §6 `bin/` never ships it. Without it,
   two parallel one-shots on the same checkout share git state and collide. `ta-task`
   (git worktree + branch + run) belongs in bin/ before workflows/ fan-out is used in
   earnest.

## Q7 — constitution check

No violations. Specifically:

- Insights + dreaming via cron one-shot `-p`: this is "scheduling is the system cron's
  job" executed literally, not bent.
- Workflows fanning out `tiny-agent -p`: multiple OS processes = "cross-session
  parallelism is the operating system's job" executed literally. This is the compliant
  implementation, not a loophole around it.
- Fusion (lead/sidekick) inside one loop: still one process, one session, one loop. The
  constitution says nothing about model count, and "switch at compaction points" aligns
  with the append-only, cache-friendly history design rather than fighting it.
- The explicit non-goal (no multi-level orchestration inside skills) honors the depth-1
  sub-agent contract.

## Recommended order

1. `_load_skill` one-liner (core, trivial, unblocks skills + scripts).
2. Upper layer: five skills, then `insights/` (highest return, zero core change).
3. Long-process sentence + `long-process` skill.
4. Extension point: deferred, trigger condition recorded above.
5. Fusion: not now.
