"""D4 客户模式:原件只读、成果另存 output/、bash 移出工具面、中文路径。"""
import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import agent
import tools
from test_run_turn import FakeClient, FakeIO, _content_chunk, _tc_chunk, _usage_chunk


def test_customer_write_to_original_rejected(tmp_path, monkeypatch):
    """原件只读:客户模式下 write_file 写 root 下非 output 路径被拒。"""
    monkeypatch.setattr(tools, "_CUSTOMER_MODE", True)
    try:
        out = tools.run_tool("write_file", {"path": "doc.txt", "content": "x"}, str(tmp_path))
        assert out.startswith("Error")
        assert "output" in out
        assert not (tmp_path / "doc.txt").exists()
    finally:
        monkeypatch.setattr(tools, "_CUSTOMER_MODE", False)


def test_customer_write_under_output_allowed(tmp_path, monkeypatch):
    """成果另存:output/ 子树可写,自动建目录。"""
    monkeypatch.setattr(tools, "_CUSTOMER_MODE", True)
    try:
        out = tools.run_tool("write_file", {"path": "output/result.txt", "content": "x"}, str(tmp_path))
        assert not out.startswith("Error"), out
        assert (tmp_path / "output" / "result.txt").read_text() == "x"
    finally:
        monkeypatch.setattr(tools, "_CUSTOMER_MODE", False)


def test_customer_edit_existing_original_rejected(tmp_path, monkeypatch):
    """edit_file 改原件同样被拒(读任意、写受限)。"""
    (tmp_path / "orig.txt").write_text("hello world")
    monkeypatch.setattr(tools, "_CUSTOMER_MODE", True)
    try:
        out = tools.run_tool("edit_file", {"path": "orig.txt", "old_string": "world", "new_string": "x"}, str(tmp_path))
        assert out.startswith("Error")
        assert (tmp_path / "orig.txt").read_text() == "hello world"
    finally:
        monkeypatch.setattr(tools, "_CUSTOMER_MODE", False)
        # 读取不受限
    assert tools.run_tool("read_file", {"path": "orig.txt"}, str(tmp_path)).find("hello") >= 0


def test_customer_docx_output_confined(tmp_path, monkeypatch):
    """docx_replace 的 output 也必须在 output/ 下;source 可读原件。"""
    monkeypatch.setattr(tools, "_CUSTOMER_MODE", True)
    try:
        out = tools.run_tool("docx_replace", {
            "source": "in.docx", "output": "out.docx", "replacements": "[]"}, str(tmp_path))
        assert out.startswith("Error")
    finally:
        monkeypatch.setattr(tools, "_CUSTOMER_MODE", False)


def test_customer_mode_removes_bash_from_spec(monkeypatch):
    """bash 是纯写守卫的逃生门:客户模式移出工具面(fail-closed)。"""
    names_before = [t["function"]["name"] for t in tools.TOOLS_SPEC]
    tools.enable_customer_mode()
    try:
        names = [t["function"]["name"] for t in tools.TOOLS_SPEC]
        assert "bash" not in names
        assert "write_file" in names  # 写工具保留但受 output/ 约束
    finally:
        tools.disable_customer_mode()
    names_after = [t["function"]["name"] for t in tools.TOOLS_SPEC]
    assert names_after == names_before


def test_customer_bash_dispatch_rejected_even_if_called(monkeypatch, tmp_path):
    """即使模型/协议漏洞构造出 bash 调用,dispatch 层也拒绝(纵深)。"""
    tools.enable_customer_mode()
    try:
        out = tools.run_tool("bash", {"command": "echo hi"}, str(tmp_path))
        assert "Error" in out
    finally:
        tools.disable_customer_mode()


def test_customer_mode_normal_mode_unaffected(tmp_path):
    """非客户模式(默认):行为不变,任意路径可写。"""
    assert not tools._CUSTOMER_MODE
    out = tools.run_tool("write_file", {"path": "anywhere.txt", "content": "x"}, str(tmp_path))
    assert not out.startswith("Error")
    assert (tmp_path / "anywhere.txt").exists()


def test_chinese_paths_roundtrip(tmp_path):
    """中文路径:root/文件名/内容全中文,写读预览不错乱。"""
    root = tmp_path / "对账项目"
    root.mkdir()
    # 父目录不存在也能写(自动建目录),中文路径全程无碍
    out = tools.run_tool("write_file", {"path": "输出/结果.txt", "content": "金额正确"}, str(root))
    assert not out.startswith("Error"), out
    read = tools.run_tool("read_file", {"path": "输出/结果.txt"}, str(root))
    assert "金额正确" in read
