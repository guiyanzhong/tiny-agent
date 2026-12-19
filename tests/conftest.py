import pytest

import agent


@pytest.fixture(autouse=True)
def _isolate_global_home(tmp_path, monkeypatch):
    """Since the ledger is global, no test may touch the real ~/.tiny-agent — per-test home isolation."""
    home = tmp_path / "agent-home"
    monkeypatch.setattr(agent, "TINY_AGENT_DIR", str(home))
    monkeypatch.setenv("TINY_AGENT_HOME", str(home))
    yield
