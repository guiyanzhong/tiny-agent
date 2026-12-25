# Review: revision 3 (1a63c82..77d7800, 5 commits)

**Reviewer:** tiny-agent session, 2026-12-25. Reviewer ran pytest independently: **214 passed**.
**Base:** `1a63c82` (revision 2). Commits: `10de2ee` (_load_skill dir), `63df763` (project skill
root), `3c154ac` (bash long-process sentence), `db68afb` (revision 3), `77d7800` (tiny-agent-swe).
**Verdict up front:** pushable. No blockers. Two should-fixes (one 3-line code reorder, one
dangling trigger criterion in the docs) and a handful of nits, none regression-class.

## Q1 — `_skill_catalog(root)` semantics

Correct. Later-root-wins gives built-in < user < project, matching the AGENTS.md precedent
(`<root>/.tiny-agent/AGENTS.md > <root>/AGENTS.md > global`, agent.py:463–470). `base = root or
os.getcwd()` mirrors `_load_agents_md`'s existing convention exactly. `_system_prompt(root)`
passes root through (agent.py:574), and the session-root plumbing is real: `--dir` chdirs the
process (agent.py:2545), `-p` passes `project_root` (agent.py:2600), web passes `root` at
web.py:195/222/349.

**Call sites that do not pass root — one real miss:**

- **should-fix — web.py:371 builds the system prompt from cwd *before* reading the session's
  root.** In the adopt-session endpoint, `msgs = [{... agent._system_prompt()}] + list(msgs)`
  runs first; `ns.root = os.path.abspath(_meta["root"])` happens after (web.py:373). For a
  session whose root ≠ server cwd, the restored session gets a system prompt with the *wrong*
  project skill catalog — and the wrong project AGENTS.md (that half is pre-existing). Bake-in
  is silent because of append-only history. Fix is a 3-line reorder: read `_meta["root"]`
  first, then `_system_prompt(meta_root)`.
- ok — `completions_for` (agent.py:88) and repl `/skill` (agent.py:2171) call `_skill_catalog()`
  with no root. Correct as-is: both are CLI-only paths (web.py has zero "skill" references),
  and in CLI `cwd == root` by construction (agent.py:2545).
- nit — `_skill_catalog(root)` shadows the parameter: `for source, root in roots:` (agent.py:542).
  Correctness is safe (`base` is captured before the loop) but rename the loop var (`src_root`).

## Q2 — `_AVAILABLE_SKILLS` as a root-less global under `--web`

The cold-eye suspicion is right, and the project root **does** amplify it. Before 63df763 the
table was root-independent (built-in + user, identical for every session in the process), so
cross-session staleness was impossible. Now the table is keyed by root but stores no key:

- A web process serving sessions with different roots rebuilds the table on every
  `_system_prompt(root)` / session swap. Session A's model calling `load_skill` (agent.py:1431)
  consults whatever the *last* rebuild left — possibly another root's catalog. Failure modes:
  "unknown skill" (safe) or loading a same-named skill from the wrong project (wrong
  instructions into context — the unfriendly one).
- Second manifestation: CLI resume of a session created under a different directory does not
  chdir and does not rescan (`_restore_session` records `meta.root` into the logger only,
  agent.py:2119); the table is lazily rebuilt from *current* cwd on first use.

**Verdict: fix half now, record half.** Fix now: the web.py:371 reorder above (tiny, removes the
silent bake-in). Record with a trigger: threading root through tool dispatch (or re-scanning the
session's root at `load_skill`) touches the tool-execution boundary — do it when multi-root web
sessions or cross-dir resume become a real workflow, not before. This mirrors the repo's own
"record the trigger, don't pre-build machinery" style.

## Q3 — the long-process sentence (3c154ac)

Accurate. Verified against the implementation: bash is spawned with `start_new_session=True`
(tools.py:496) so pgid == pid; timeout kill is `os.killpg(proc.pid)` (tools.py:438–447). A
`setsid nohup <cmd> >log 2>&1 &` grandchild lands in a *new* session, outside bash's group; and
since `&` makes bash exit rc=0 immediately, the natural-exit path returns without any kill at
all. It survives both ways. Wording ("blocks until the timeout and its process tree is killed")
matches `BASH_TIMEOUT = 600` (tools.py:34) and the bounded-cleanup docstring.

Cost: the added sentence is ~240 chars ≈ ~60 tokens, sent in `TOOLS_SPEC` on every request.
With the append-only, prefix-cached history the marginal prefill is ~zero per turn; permanent
context cost is ~0.12% of the default 49K budget. One avoided 600s-timeout learning round pays
for thousands of calls. **Worth it.** Optional trim to ~30 tokens exists, but the current
sentence explains *why*, which is what makes small models actually comply — keep.

- nit — portability: `setsid` is not shipped on macOS (coreutils is Linux). On macOS plain
  `nohup … &` survives the common case (bash exits immediately) though not a later timeout
  killpg. One parenthetical would cover it; acceptable to skip.

## Q4 — do the two new tests have teeth?

Yes, both. `test_skill_catalog_project_root` calls `_skill_catalog(project)` with an argument —
revert the signature and it dies with `TypeError`. `test_skill_catalog_defaults_to_cwd` asserts
a skill that only exists under `<cwd>/.tiny-agent/skills` — revert and the scan covers only
built-in + user, so the assertion fails. The docstring's claim about the autouse chdir fixture
checks out (tests/test_agent_helpers.py:14–16 `monkeypatch.chdir(tmp_path)`).

- nit — the tests scan the *real* `~/.agents/skills` (conftest isolates `TINY_AGENT_DIR` only),
  so catalog contents are machine-dependent. Assertions are non-exclusive (presence, not
  equality), so they pass everywhere — but a machine whose user skills shadow the fixture
  names would surprise someone someday. Pre-existing pattern; note only.

## Q5 — `_load_skill` output format

Fine. Existing assertions are substring-based ("Loaded skill 'audit'", tests:204; "Loaded skill
'proj-skill' from project", tests:216) and pass unchanged — the suffix is additive. No other
dependents: web.py and prompt.py never parse the string. Small-model friendliness is actually
better than the review's sketch (`from {source} ({path})`): the explicit `skill dir:` label
names the semantics instead of making the model infer them from a bare path. No change needed.

## Q6 — §10.1: dropped, not deferred

The argument holds for three of the four §9.3 criteria: criterion 2 (structured return) is
covered by JSON-arg CLI + exit code + stderr; criterion 1 (gate) is reassigned to a bash-layer
policy, consistent with §9.2's approval gate (§10.3 row 5, still deferred); criterion 3 is
satisfied by per-project scope (§10.2). §10 declares precedence over §9 explicitly, so this is
a refinement, not a hidden contradiction.

- **should-fix — criterion 4 is left dangling.** §9.3 promised "when a real scenario meets any
  one of them, build the core extension", and criterion 4 (long-lived connection / persistent
  state) pointed at exactly the thing §10.1 now drops. §10.1 rebuts criteria 1/2/3 and is
  silent on 4. One sentence fixes it: criterion 4 → a local daemon owned by the upper layer
  with a CLI front-end; still no core tool registry. Without it, the trigger doc — the repo's
  governance mechanism — has a criterion that can never be honored as written.

## Q7 — §10.3 status table vs code

Matches. Items 1/2/3 map to `10de2ee` / `63df763` / `3c154ac`, all verified above; 4 dropped;
5 deferred per §9.2; 6 not now.

- nit — the table silently omits §9.1 item 0 (the task baseline). Defensible — the table is
  "the core list" and the baseline lives in the upper layer — but the closing line ("whatever
  remains … lives in the upper layer") is the only trace. One clause stating the baseline is
  *not started* would keep the order-of-work honest (§9.1 put it at position 0 for a reason).

## Q8 — other conflicts / factual errors

- **should-fix — §10.2 "restored on resume" overstates.** What resume restores is the *record*
  (`meta.root` → logger, agent.py:2119); it does not chdir, and nothing rebuilds the skill
  catalog from the restored root (see Q2, second manifestation). Suggested wording: "recorded
  in the ledger and restored into the session metadata on resume".
- nit — the upper layer now has two names in the doc: §6 "working name `tiny-agent-workbench/`"
  (frozen §1–§8, deliberately untouched per revision-2 policy) and `tiny-agent-swe` (§10.3).
  Consistent with the freeze convention, but one clause in §10.3 ("supersedes the §6 working
  name") would spare a reader the double-take.
- `tiny-agent-swe` appears exactly once (77d7800's own edit); nothing stale references it
  elsewhere.

## Verdict

**Push.** No blockers; CLI single-root — the primary mode — is correct in all five commits.
File the follow-ups: (1) web.py:371 reorder, (2) §10.1 criterion-4 sentence, (3) §10.2 wording
clause; nits are optional. The web.py:371 fix could land before push if preferred — it is
3 lines — but nothing in these commits regresses current behavior.
