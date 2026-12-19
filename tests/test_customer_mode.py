"""D4 customer mode: originals read-only, outputs saved under output/, bash removed from tool surface, CJK paths."""
import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import agent
import tools
from test_run_turn import FakeClient, FakeIO, _content_chunk, _tc_chunk, _usage_chunk


def test_customer_write_to_original_rejected(tmp_path, monkeypatch):
    """Originals read-only: in customer mode write_file to non-output paths under root is refused."""
    monkeypatch.setattr(tools, "_CUSTOMER_MODE", True)
    try:
        out = tools.run_tool("write_file", {"path": "doc.txt", "content": "x"}, str(tmp_path))
        assert out.startswith("Error")
        assert "output" in out
        assert not (tmp_path / "doc.txt").exists()
    finally:
        monkeypatch.setattr(tools, "_CUSTOMER_MODE", False)


def test_customer_write_under_output_allowed(tmp_path, monkeypatch):
    """Outputs saved separately: the output/ subtree is writable, directories auto-created."""
    monkeypatch.setattr(tools, "_CUSTOMER_MODE", True)
    try:
        out = tools.run_tool("write_file", {"path": "output/result.txt", "content": "x"}, str(tmp_path))
        assert not out.startswith("Error"), out
        assert (tmp_path / "output" / "result.txt").read_text() == "x"
    finally:
        monkeypatch.setattr(tools, "_CUSTOMER_MODE", False)


def test_customer_edit_existing_original_rejected(tmp_path, monkeypatch):
    """edit_file on originals is likewise refused (reads unrestricted, writes confined)."""
    (tmp_path / "orig.txt").write_text("hello world")
    monkeypatch.setattr(tools, "_CUSTOMER_MODE", True)
    try:
        out = tools.run_tool("edit_file", {"path": "orig.txt", "old_string": "world", "new_string": "x"}, str(tmp_path))
        assert out.startswith("Error")
        assert (tmp_path / "orig.txt").read_text() == "hello world"
    finally:
        monkeypatch.setattr(tools, "_CUSTOMER_MODE", False)
        # reads are unrestricted
    assert tools.run_tool("read_file", {"path": "orig.txt"}, str(tmp_path)).find("hello") >= 0


def test_customer_docx_output_confined(tmp_path, monkeypatch):
    """docx_replace output must also be under output/; source may read originals."""
    monkeypatch.setattr(tools, "_CUSTOMER_MODE", True)
    try:
        out = tools.run_tool("docx_replace", {
            "source": "in.docx", "output": "out.docx", "replacements": "[]"}, str(tmp_path))
        assert out.startswith("Error")
    finally:
        monkeypatch.setattr(tools, "_CUSTOMER_MODE", False)


def test_customer_mode_removes_bash_from_spec(monkeypatch):
    """bash is the write guard's escape hatch: customer mode removes it from the tool surface (fail-closed)."""
    names_before = [t["function"]["name"] for t in tools.TOOLS_SPEC]
    tools.enable_customer_mode()
    try:
        names = [t["function"]["name"] for t in tools.TOOLS_SPEC]
        assert "bash" not in names
        assert "write_file" in names  # write tools retained but confined to output/
    finally:
        tools.disable_customer_mode()
    names_after = [t["function"]["name"] for t in tools.TOOLS_SPEC]
    assert names_after == names_before


def test_customer_bash_dispatch_rejected_even_if_called(monkeypatch, tmp_path):
    """Even if a model/protocol flaw constructs a bash call, the dispatch layer refuses it (defense in depth)."""
    tools.enable_customer_mode()
    try:
        out = tools.run_tool("bash", {"command": "echo hi"}, str(tmp_path))
        assert "Error" in out
    finally:
        tools.disable_customer_mode()


def test_customer_mode_normal_mode_unaffected(tmp_path):
    """Non-customer mode (default): behavior unchanged, arbitrary paths writable."""
    assert not tools._CUSTOMER_MODE
    out = tools.run_tool("write_file", {"path": "anywhere.txt", "content": "x"}, str(tmp_path))
    assert not out.startswith("Error")
    assert (tmp_path / "anywhere.txt").exists()


def test_chinese_paths_roundtrip(tmp_path):
    """CJK paths: root/filename/content all Chinese, write-read-preview without corruption."""
    root = tmp_path / "对账项目"
    root.mkdir()
    # parent directories need not exist (auto-created); CJK paths fine throughout
    out = tools.run_tool("write_file", {"path": "输出/结果.txt", "content": "金额正确"}, str(root))
    assert not out.startswith("Error"), out
    read = tools.run_tool("read_file", {"path": "输出/结果.txt"}, str(root))
    assert "金额正确" in read
