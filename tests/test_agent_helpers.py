"""agent.py pure-function tests: parallel classification, bash blocklist, pressure thresholds, skill scanning, SessionLogger."""
import asyncio
import json
import os
import time
from collections import Counter

import pytest

import agent
import tools


@pytest.fixture(autouse=True)
def _tmp_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


# ---------- bash write-operation blocklist ----------

@pytest.mark.parametrize("command,may_write", [
    ("ls -la", False),
    ("git status && git log --oneline -5", False),
    ("pytest tests -q 2>/dev/null | tail", False),
    ("grep -rn foo . | head", False),
    ("cat a.txt 2>&1 | wc -l", False),
    ("cat out.txt > copy.txt", True),          # redirection write
    ("echo hi >> log.txt", True),
    ("rm -rf tmp/", True),
    ("sed -i s/a/b/ f.txt", True),
    ("sed -n '1,5p' f.txt", False),            # sed without -i is a read
    ("git add .", True),
    ("git diff HEAD~1", False),
    ("pip install x", True),
    ("docker ps", True),                       # conservative: docker subcommands are complex, always serial
    ("mkdir -p out", True),
    ("python3 -c 'print(1+1)'", False),        # read_only promises are the model's responsibility; the blocklist is only a backstop
])
def test_bash_may_write(command, may_write):
    assert agent._bash_may_write(command) == may_write


# ---------- parallel-safety classification ----------

@pytest.mark.parametrize("name,args,want", [
    ("bash", {"command": "ls", "read_only": True}, True),
    ("bash", {"command": "rm x", "read_only": True}, False),
    ("bash", {"command": "ls"}, False),
    ("read_file", {"path": "a"}, True),
    ("view_image", {"image_path": "a.png"}, True),
    ("web_search", {"query": "q"}, True),
    ("web_fetch", {"url": "https://x"}, True),
    ("write_file", {"path": "a", "content": "x"}, False),
    ("edit_file", {"path": "a", "old_string": "x", "new_string": "y"}, False),
    ("spawn_subagent", {"task": "t"}, False),
    ("load_skill", {"name": "s"}, False),
])
def test_tool_call_parallel_safe(name, args, want):
    assert agent._tool_call_parallel_safe(name, args) == want


# ---------- _run_tool_calls batching ----------


def _tc(call_id, name, arguments):
    return {"id": call_id, "function": {"name": name, "arguments": json.dumps(arguments)}}


def test_run_tool_calls_parallel_order_and_speed(tmp_path):
    (tmp_path / "a.txt").write_text("aaa")
    (tmp_path / "b.txt").write_text("bbb")
    tcs = [_tc("c0", "read_file", {"path": "a.txt"}),
           _tc("c1", "read_file", {"path": "b.txt"}),
           _tc("c2", "bash", {"command": "sleep 0.5; echo z", "read_only": True})]
    results = []
    t0 = time.time()
    status = asyncio.run(agent._run_tool_calls(None, tcs, Counter(), results.append))
    dt = time.time() - t0
    assert status == "ok"
    assert [r["tool_call_id"] for r in results] == ["c0", "c1", "c2"]
    assert "aaa" in results[0]["content"] and "bbb" in results[1]["content"]
    assert results[2]["content"].strip() == "z"
    assert dt < 1.5  # serial can't be shorter than the sleep; this mainly verifies order and structure


def test_run_tool_calls_bad_json_falls_back_serial():
    tcs = [{"id": "bad", "function": {"name": "read_file", "arguments": "{oops"}},
            _tc("ok", "read_file", {"path": "x.txt"})]
    results = []
    asyncio.run(agent._run_tool_calls(None, tcs, Counter(), results.append))
    assert "not valid JSON" in results[0]["content"]
    assert results[1]["content"].startswith("Error:")  # serial path, file doesn't exist


def test_run_tool_calls_mixed_batch_serial():
    tcs = [_tc("r", "read_file", {"path": "x.txt"}),
           _tc("w", "write_file", {"path": "x.txt", "content": "v"})]
    results = []
    asyncio.run(agent._run_tool_calls(None, tcs, Counter(), results.append))
    assert results[1]["content"].startswith("Wrote")
    assert open("x.txt").read() == "v"


def test_run_tool_calls_runaway(monkeypatch):
    monkeypatch.setattr(agent, "REPEAT_LIMIT", 2)
    tcs = [_tc("a", "bash", {"command": "ls"}), _tc("b", "bash", {"command": "ls"})]
    assert asyncio.run(agent._run_tool_calls(None, tcs, Counter(), [].append)) == "runaway"


def test_run_tool_calls_interrupt_keeps_protocol(tmp_path, monkeypatch):
    """Ctrl+C mid-flight interruption: every tool_call_id still gets a tool message, none dangling."""
    (tmp_path / "a.txt").write_text("aaa")
    state = {"n": 0}

    async def fake_dispatch(c, n, a, io=None, session=None):
        state["n"] += 1
        if state["n"] == 2:
            raise KeyboardInterrupt
        return f"result-{state['n']}"

    monkeypatch.setattr(agent, "_dispatch_tool", fake_dispatch)
    tcs = [_tc("c0", "read_file", {"path": "a.txt"}),
           _tc("c1", "read_file", {"path": "b.txt"}),
           _tc("c2", "write_file", {"path": "c.txt", "content": "x"})]
    results = []
    status = asyncio.run(agent._run_tool_calls(None, tcs, Counter(), results.append))
    assert status == "interrupted"
    assert [r["tool_call_id"] for r in results] == ["c0", "c1", "c2"]
    assert results[0]["content"] == "result-1"
    assert "interrupted" in results[1]["content"]
    assert "interrupted" in results[2]["content"]


def test_run_tool_calls_interrupt_during_parse(monkeypatch):
    """Interruption landing in the parse phase must also backfill every tc."""
    async def raising_dispatch(c, n, a, io=None, session=None):
        raise KeyboardInterrupt

    monkeypatch.setattr(agent, "_dispatch_tool", raising_dispatch)
    tcs = [_tc("c0", "read_file", {"path": "a"}), _tc("c1", "read_file", {"path": "b"})]
    results = []
    status = asyncio.run(agent._run_tool_calls(None, tcs, Counter(), results.append))
    assert status == "interrupted"
    assert [r["tool_call_id"] for r in results] == ["c0", "c1"]


# ---------- pressure thresholds / extra_body ----------


def test_adaptive_pressure_ratio():
    assert agent._adaptive_pressure_ratio(8192) == pytest.approx(0.5)
    assert agent._adaptive_pressure_ratio(49152) == pytest.approx(0.8, abs=0.01)
    assert agent._adaptive_pressure_ratio(1000000) == pytest.approx(0.8)
    assert agent._adaptive_pressure_ratio(0) == 0.8


def test_parse_extra_body():
    assert agent._parse_extra_body('{"a": 1}') == {"a": 1}
    assert agent._parse_extra_body("") == {}
    with pytest.raises(SystemExit):
        agent._parse_extra_body("{bad")
    with pytest.raises(SystemExit):
        agent._parse_extra_body("[1,2]")


# ---------- skills ----------


def _mk_skill(root, name, desc, extra_frontmatter=""):
    d = os.path.join(root, name)
    os.makedirs(d)
    with open(os.path.join(d, "SKILL.md"), "w") as f:
        f.write(f"---\nname: {name}\ndescription: {desc}\n{extra_frontmatter}---\n\n# body\n")


def test_scan_skills_dir(tmp_path):
    root = str(tmp_path / "skills")
    _mk_skill(root, "a-skill", "does A")
    _mk_skill(root, "b-skill", "|\n  multi-line\n  description text")
    os.makedirs(os.path.join(root, "no-frontmatter"))
    open(os.path.join(root, "no-frontmatter", "SKILL.md"), "w").write("# no frontmatter\n")
    os.makedirs(os.path.join(root, "empty-dir"))  # no SKILL.md
    found = agent._scan_skills_dir(root)
    assert found["a-skill"][1] == "does A"
    assert "multi-line" in found["b-skill"][1]
    assert "no-frontmatter" not in found
    assert agent._scan_skills_dir(str(tmp_path / "missing")) == {}


def test_scan_skills_dir_description_truncated(tmp_path):
    root = str(tmp_path / "skills")
    _mk_skill(root, "long", "x" * 500)
    assert len(agent._scan_skills_dir(root)["long"][1]) == 240


def test_load_skill(tmp_path):
    root = str(tmp_path / "skills")
    _mk_skill(root, "audit", "audit desc")
    agent._AVAILABLE_SKILLS.clear()
    for name, (path, desc) in agent._scan_skills_dir(root).items():
        agent._AVAILABLE_SKILLS[name] = (path, desc, "test")
    assert "Error: unknown skill" in agent._load_skill("nope")
    out = agent._load_skill("audit")
    assert "Loaded skill 'audit'" in out and "# body" in out
    assert f"skill dir: {tmp_path / 'skills' / 'audit'}" in out


def test_skill_catalog_project_root(tmp_path):
    """Skills under <root>/.tiny-agent/skills are discovered and labelled [project]."""
    project = str(tmp_path / "proj")
    _mk_skill(os.path.join(project, ".tiny-agent", "skills"), "proj-skill", "project scoped skill")
    text = agent._skill_catalog(project)
    assert "proj-skill" in text
    assert "[project]" in text
    assert agent._AVAILABLE_SKILLS["proj-skill"][2] == "project"
    assert "Loaded skill 'proj-skill' from project" in agent._load_skill("proj-skill")


def test_skill_catalog_defaults_to_cwd(tmp_path):
    """With no root argument the project root is the process cwd (the autouse fixture chdirs into tmp_path)."""
    _mk_skill(str(tmp_path / ".tiny-agent" / "skills"), "cwd-skill", "cwd scoped skill")
    assert "cwd-skill" in agent._skill_catalog()


# ---------- SessionLogger ----------


def test_session_logger_roundtrip(tmp_path):
    log = agent.SessionLogger(str(tmp_path))
    log.start("sys prompt")
    log.message({"role": "user", "content": "真实问题"})
    assistant = {
        "role": "assistant",
        "content": "回答",
        "reasoning": "思考",
        "reasoning_details": [{"type": "reasoning.text", "text": "思考", "signature": "sig"}],
    }
    log.message(assistant)
    meta, msgs = agent.SessionLogger.load(log.path)
    assert meta["model"] == agent.MODEL
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    assert msgs[-1] == assistant
    assert agent.SessionLogger.preview(log.path) == "真实问题"


def test_session_logger_multimodal_preview_and_load(tmp_path):
    log = agent.SessionLogger(str(tmp_path))
    log.start("sys prompt")
    image_only = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]
    mixed = [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,BB"}},
        {"type": "text", "text": "看图核对"},
    ]
    log.message({"role": "user", "content": image_only})
    meta, msgs = agent.SessionLogger.load(log.path)
    assert msgs[-1]["content"] == image_only
    assert agent.SessionLogger.preview(log.path) == "images × 1"
    assert agent.SessionLogger.list_sessions(str(tmp_path)) == [log.path]

    log2 = agent.SessionLogger(str(tmp_path / "other"))
    log2.start("sys prompt")
    log2.message({"role": "user", "content": mixed})
    assert agent.SessionLogger.preview(log2.path) == "看图核对 [images × 1]"


def test_multimodal_session_survives_empty_cleanup(tmp_path):
    directory = str(tmp_path)
    log = agent.SessionLogger(directory)
    log.start("sys")
    log.message({"role": "user", "content": [
        {"type": "text", "text": ""},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
    ]})
    old = time.time() - 8 * 86400
    os.utime(log.path, (old, old))
    removed, _ = agent.SessionLogger.cleanup(directory, keep_days=30, keep_empty_days=7)
    assert removed == 0
    assert os.path.isfile(log.path)


def test_corrupt_session_is_unknown_not_empty_cleanup(tmp_path):
    sess_dir = tmp_path / "sessions"
    sess_dir.mkdir()
    bad = sess_dir / "session-bad.jsonl"
    bad.write_text('{"type":"meta","ts":1}\n{not-json\n', encoding="utf-8")
    old = time.time() - 8 * 86400
    os.utime(bad, (old, old))
    removed, _ = agent.SessionLogger.cleanup(str(tmp_path), keep_days=30, keep_empty_days=7)
    assert removed == 0
    assert bad.exists()
    assert agent.SessionLogger.list_sessions(str(tmp_path)) == [str(bad)]


def test_injected_user_message_does_not_count_as_real_input(tmp_path):
    log = agent.SessionLogger(str(tmp_path))
    log.start("sys")
    log.message({"role": "user", "content": "Continue from summary"}, injected=True)
    assert agent.SessionLogger.preview(log.path) == ""
    assert agent.SessionLogger.list_sessions(str(tmp_path)) == []
    meta, msgs, injected = agent.SessionLogger.load_detailed(log.path)
    assert injected == {1}
    assert msgs[1]["content"] == "Continue from summary"


def test_echo_messages_multimodal_and_injected(capsys):
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [
            {"type": "text", "text": "先图后文"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,BB"}},
        ]},
        {"role": "user", "content": "We are resuming in a fresh session. The previous state is summarized below."},
        {"role": "assistant", "content": "回答"},
    ]
    agent._echo_messages(msgs, 10, agent.IO(), injected_indexes=set())
    out = capsys.readouterr().out
    assert "先图后文 [images × 2]" in out
    assert "We are resuming" not in out
    assert "agent> 回答" in out


def test_session_cleanup(tmp_path):
    dir_a = str(tmp_path / "a")
    dir_b = str(tmp_path / "b")
    log = agent.SessionLogger(dir_a)
    log.start("sys")
    log.message({"role": "user", "content": "有内容"})
    # manually create an empty session (no real user message → empty preview)
    empty = agent.SessionLogger(dir_b)
    empty.start("sys")
    # move the empty session into the directory of the session with content; cleanup scans one directory
    import shutil
    shutil.move(empty.path, os.path.join(dir_a, "sessions", os.path.basename(empty.path)))
    # age both files
    moved_empty = os.path.join(dir_a, "sessions", os.path.basename(empty.path))
    for p in (log.path, moved_empty):
        os.utime(p, (time.time() - 100 * 86400, time.time() - 100 * 86400))
    # content-ful session kept within 120 days (100 < 120), the empty one deleted beyond 7 days (100 > 7)
    removed, _freed = agent.SessionLogger.cleanup(dir_a, keep_days=120, keep_empty_days=7)
    assert removed == 1
    assert os.path.isfile(log.path)
    assert not os.path.isfile(moved_empty)


def test_session_logger_disabled(tmp_path):
    log = agent.SessionLogger(str(tmp_path), enabled=False)
    log.start("sys")
    assert log.path is None


# ---------- B6 config: template shadowing and /new prompt rebuild ----------


def test_agents_md_starter_does_not_shadow_root():
    """The auto-generated starter template in .tiny-agent must not shadow a root AGENTS.md added later."""
    os.makedirs(".tiny-agent", exist_ok=True)
    with open(".tiny-agent/AGENTS.md", "w") as f:
        f.write(agent._AGENTS_STARTER)
    with open("AGENTS.md", "w") as f:
        f.write("项目约定:先跑测试再提交")
    out = agent._load_agents_md()
    assert "项目约定" in out
    assert "AGENTS.md" in out


def test_agents_md_real_user_content_shadows_root():
    """When .tiny-agent/AGENTS.md has real content it shadows the root file by priority."""
    os.makedirs(".tiny-agent", exist_ok=True)
    with open(".tiny-agent/AGENTS.md", "w") as f:
        f.write("覆盖级约定")
    with open("AGENTS.md", "w") as f:
        f.write("根级约定")
    out = agent._load_agents_md()
    assert "覆盖级约定" in out
    assert "根级约定" not in out


def test_agents_md_only_starter_not_loaded():
    """With only the starter template, nothing enters the prompt (saves tokens)."""
    os.makedirs(".tiny-agent", exist_ok=True)
    with open(".tiny-agent/AGENTS.md", "w") as f:
        f.write(agent._AGENTS_STARTER)
    assert agent._load_agents_md() == ""


# ---------- global memory ----------

def test_global_memory_is_appended_to_system_prompt():
    os.makedirs(agent.TINY_AGENT_DIR, exist_ok=True)
    with open(os.path.join(agent.TINY_AGENT_DIR, "MEMORY.md"), "w") as f:
        f.write("- prefers pytest over unittest [source: s1; added: 2026-12-25]\n")
    out = agent._system_prompt()
    assert "prefers pytest over unittest" in out
    assert "MEMORY.md" in out


def test_global_memory_is_capped():
    os.makedirs(agent.TINY_AGENT_DIR, exist_ok=True)
    with open(os.path.join(agent.TINY_AGENT_DIR, "MEMORY.md"), "w") as f:
        f.write("x" * (agent.MEMORY_MAX_CHARS * 2))
    out = agent._load_global_memory()
    assert "truncated" in out
    assert len(out) < agent.MEMORY_MAX_CHARS * 2


def test_global_memory_absent_is_empty():
    assert agent._load_global_memory() == ""


def test_global_memory_can_be_disabled(monkeypatch):
    os.makedirs(agent.TINY_AGENT_DIR, exist_ok=True)
    with open(os.path.join(agent.TINY_AGENT_DIR, "MEMORY.md"), "w") as f:
        f.write("- secret preference [source: s1; added: 2026-12-25]\n")
    monkeypatch.setattr(agent, "MEMORY_ENABLED", False)
    assert agent._load_global_memory() == ""
    prompt = agent._system_prompt()
    assert "secret preference" not in prompt
    assert "MEMORY.md" not in prompt
