import pytest

import agent


@pytest.fixture(autouse=True)
def _isolate_global_home(tmp_path, monkeypatch):
    """账本全局化后,任何测试都不得读写真实 ~/.tiny-agent——per-test 家目录隔离。"""
    home = tmp_path / "agent-home"
    monkeypatch.setattr(agent, "TINY_AGENT_DIR", str(home))
    monkeypatch.setenv("TINY_AGENT_HOME", str(home))
    yield
