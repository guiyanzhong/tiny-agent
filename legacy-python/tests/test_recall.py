"""recall tool: global session memory (list/search/read, three modes)."""

import os

import agent
import tools


def _mk_session(root: str, ask: str, reply: str) -> str:
    """Create a real persisted session, return its filename."""
    logger = agent.SessionLogger(agent.TINY_AGENT_DIR, enabled=True)
    logger.start("sys", root=root)
    logger.message({"role": "user", "content": ask})
    logger.message({"role": "assistant", "content": reply})
    return os.path.basename(logger.path)


def test_recall_lists_sessions_with_root_and_first_ask(tmp_path):
    name = _mk_session(str(tmp_path / "projA"), "how did we fix the footer bug", "we made it per-round")
    _mk_session(str(tmp_path / "projB"), "cooking: 青椒炒鸡蛋怎么做", "少油中火")
    out = tools.run_tool("recall", {"mode": "list"})
    assert name in out
    assert "projA" in out and "how did we fix the footer bug" in out
    assert "projB" in out and "青椒炒鸡蛋" in out


def test_recall_search_finds_text_with_session_ref(tmp_path):
    name = _mk_session(str(tmp_path / "projA"), "how did we fix the footer bug", "we made it per-round")
    _mk_session(str(tmp_path / "projB"), "unrelated", "nothing here")
    out = tools.run_tool("recall", {"mode": "search", "query": "FOOTER BUG"})
    assert name in out
    assert "[user]" in out and "footer bug" in out.lower()


def test_recall_read_digest_excludes_other_sessions(tmp_path):
    name_a = _mk_session(str(tmp_path / "projA"), "how did we fix the footer bug", "we made it per-round")
    _mk_session(str(tmp_path / "projB"), "cooking question", "少油中火")
    out = tools.run_tool("recall", {"mode": "read", "name": name_a})
    assert "USER: how did we fix the footer bug" in out
    assert "ASSISTANT: we made it per-round" in out
    assert "青椒炒鸡蛋" not in out  # read-only on the specified session


def test_recall_read_digest_includes_tool_calls_when_present(tmp_path):
    import json

    logger = agent.SessionLogger(agent.TINY_AGENT_DIR, enabled=True)
    logger.start("sys", root=str(tmp_path / "projA"))
    logger.message({"role": "user", "content": "write it"})
    logger.message({"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function",
         "function": {"name": "write_file", "arguments": '{"path": "a.txt", "content": "AAA"}'}}]})
    name = os.path.basename(logger.path)
    out = tools.run_tool("recall", {"mode": "read", "name": name})
    assert "→ write_file(" in out and "a.txt" in out


def test_recall_read_rejects_traversal(tmp_path):
    _mk_session(str(tmp_path / "projA"), "ask", "reply")
    out = tools.run_tool("recall", {"mode": "read", "name": "../escape.jsonl"})
    assert out.startswith("Error: invalid session name")


def test_recall_read_big_session_overflows(tmp_path):
    logger = agent.SessionLogger(agent.TINY_AGENT_DIR, enabled=True)
    logger.start("sys", root=str(tmp_path / "projA"))
    big = "x" * 300
    for _ in range(40):
        logger.message({"role": "user", "content": big})
        logger.message({"role": "assistant", "content": big})
    name = os.path.basename(logger.path)
    out = tools.run_tool("recall", {"mode": "read", "name": name}, root=str(tmp_path / "projA"))
    assert "digest truncated" in out and "full transcript written to" in out
