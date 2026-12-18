"""C3 附件与交付物:内容寻址快照、版本、来源;图片稳定引用;旧日志兼容。"""
import asyncio
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import agent
import deliverables
from test_run_turn import FakeClient, FakeIO, _content_chunk, _tc_chunk, _usage_chunk


def test_register_snapshots_content_addressed(tmp_path):
    """登记把文件内容快照进 store;同名重写后旧版本内容不变。"""
    f = tmp_path / "report.md"
    f.write_text("version-1")
    e1 = deliverables.register(str(tmp_path), str(f), source="write_file", run_id="r1")
    assert e1["version"] == 1
    assert e1["sha256"]
    assert e1["type"]
    assert e1["source"] == "write_file"
    assert os.path.isfile(os.path.join(str(tmp_path), e1["ref"]))

    f.write_text("version-2")
    e2 = deliverables.register(str(tmp_path), str(f), source="edit_file", run_id="r2")
    assert e2["version"] == 2
    assert e2["sha256"] != e1["sha256"]
    # 旧版本快照仍可读,内容不变
    with open(os.path.join(str(tmp_path), e1["ref"]), encoding="utf-8") as fh:
        assert fh.read() == "version-1"
    with open(os.path.join(str(tmp_path), e2["ref"]), encoding="utf-8") as fh:
        assert fh.read() == "version-2"


def test_register_same_content_dedupes_but_versions(tmp_path):
    """内容相同不重复存储(内容寻址),但版本仍递增。"""
    f = tmp_path / "a.txt"
    f.write_text("same")
    e1 = deliverables.register(str(tmp_path), str(f), source="write_file")
    e2 = deliverables.register(str(tmp_path), str(f), source="write_file")
    assert e1["ref"] == e2["ref"]
    assert e2["version"] == 2


def test_index_jsonl_persistent(tmp_path):
    """索引落盘 JSONL,可独立读取重建列表(无需解码文件内容)。"""
    f = tmp_path / "x.csv"
    f.write_text("a,b\n1,2")
    deliverables.register(str(tmp_path), str(f), source="write_file", run_id="r9")
    index = os.path.join(str(tmp_path), ".tiny-agent", "deliverables", "index.jsonl")
    assert os.path.isfile(index)
    with open(index, encoding="utf-8") as fh:
        rows = [json.loads(x) for x in fh if x.strip()]
    assert len(rows) == 1
    assert rows[0]["run_id"] == "r9"
    assert rows[0]["type"] == "text/csv"


def test_listing_reads_index_only(tmp_path):
    """list 只读索引:删掉原文件不影响列出元数据。"""
    f = tmp_path / "gone.txt"
    f.write_text("x")
    deliverables.register(str(tmp_path), str(f), source="write_file")
    f.unlink()
    rows = deliverables.list_deliverables(str(tmp_path))
    assert len(rows) == 1
    assert rows[0]["original_path"].endswith("gone.txt")


def test_write_tool_auto_registers(tmp_path):
    """write_file 成功后自动登记,file_delivered 事件带版本与 ref。"""
    sess = agent.Session(root=str(tmp_path))
    events = []
    sess.subscribers.append(events.append)
    call = json.dumps({"path": "out.txt", "content": "v1"})
    client = FakeClient([
        [_tc_chunk(0, "write_file", call, "c0"), _usage_chunk()],
        [_content_chunk("done"), _usage_chunk()],
    ])
    asyncio.run(agent.run_turn(client, None, "go", io=FakeIO(), session=sess))
    rows = deliverables.list_deliverables(str(tmp_path))
    assert len(rows) == 1
    assert rows[0]["original_path"].endswith("out.txt")
    delivered = [e for e in events if e["type"] == "file_delivered"]
    assert delivered and delivered[0]["version"] == 1
    assert delivered[0]["ref"]


def test_bash_generated_files_registered(tmp_path):
    """bash 脚本生成的文件也登记(来源 bash),不限于 write 工具。"""
    sess = agent.Session(root=str(tmp_path))
    call = json.dumps({"command": "echo data > script-output.csv"})
    client = FakeClient([
        [_tc_chunk(0, "bash", call, "c0"), _usage_chunk()],
        [_content_chunk("done"), _usage_chunk()],
    ])
    asyncio.run(agent.run_turn(client, None, "go", io=FakeIO(), session=sess))
    rows = deliverables.list_deliverables(str(tmp_path))
    assert any(r["original_path"].endswith("script-output.csv") and r["source"] == "bash" for r in rows)


def test_bash_scan_ignores_noise_and_store(tmp_path):
    """扫描跳过 .tiny-agent 自身、.git、node_modules;未变更文件不登记。"""
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("x")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "pkg.js").write_text("x")
    pre = tmp_path / "pre-existing.txt"
    pre.write_text("old")
    old_time = time.time() - 3600
    os.utime(pre, (old_time, old_time))

    sess = agent.Session(root=str(tmp_path))
    call = json.dumps({"command": "true"})
    client = FakeClient([
        [_tc_chunk(0, "bash", call, "c0"), _usage_chunk()],
        [_content_chunk("done"), _usage_chunk()],
    ])
    asyncio.run(agent.run_turn(client, None, "go", io=FakeIO(), session=sess))
    rows = deliverables.list_deliverables(str(tmp_path))
    paths = [r["original_path"] for r in rows]
    assert not any(".git" in p or "node_modules" in p or ".tiny-agent" in p for p in paths)
    assert not any(p.endswith("pre-existing.txt") for p in paths), "未修改的旧文件不应登记"


# ---------- 图片附件:稳定引用 ----------


def _make_png(path):
    from PIL import Image
    Image.new("RGB", (8, 8), (128, 64, 32)).save(path)


def test_user_image_stored_as_ref_not_inline(tmp_path, monkeypatch):
    """多模态下用户图片复制进 attachments,内存消息持 image_ref 而非 data URL。"""
    monkeypatch.setattr(agent, "MULTIMODAL", True)
    img = tmp_path / "photo.png"
    _make_png(img)
    monkeypatch.setattr(tools := __import__("tools"), "extract_image_paths", lambda text: [("photo.png", str(img))])
    msg = agent._build_user_message("看这 photo.png", root=str(tmp_path))
    parts = msg["content"]
    img_parts = [p for p in parts if p.get("type") == "image_ref"]
    assert img_parts, "应以 image_ref 存储"
    ref = img_parts[0]["image_ref"]
    assert ".tiny-agent" in ref["path"] and "attachments" in ref["path"]
    assert os.path.isfile(ref["path"])
    # 消息里不再有内联 base64
    assert "data:image" not in json.dumps(msg)


def test_send_view_expands_image_ref_to_data_url(tmp_path, monkeypatch):
    """发送视图把 image_ref 还原为 data URL;原始消息对象不变。"""
    img = tmp_path / "x.png"
    _make_png(img)
    stored = tmp_path / ".tiny-agent" / "attachments" / "x.png"
    stored.parent.mkdir(parents=True)
    import shutil
    shutil.copy(img, stored)
    msg = {"role": "user", "content": [
        {"type": "text", "text": "hi"},
        {"type": "image_ref", "image_ref": {"path": str(stored), "mime": "image/png"}},
    ]}
    view = agent._fixed_history_view([msg], agent.IO())
    parts = view[0]["content"]
    urls = [p for p in parts if p.get("type") == "image_url"]
    assert urls and urls[0]["image_url"]["url"].startswith("data:image/png;base64,")
    # 原对象未被改写
    assert msg["content"][1]["type"] == "image_ref"


def test_old_log_inline_data_url_still_loads(tmp_path):
    """旧日志:content parts 内联 data URL 的消息照常回放/发送,不报错。"""
    msg = {"role": "user", "content": [
        {"type": "text", "text": "old"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGVsbG8="}},
    ]}
    view = agent._fixed_history_view([msg], agent.IO())
    assert view[0]["content"][1]["type"] == "image_url"
    # echo/preview 不崩
    agent._echo_messages([msg], 5, agent.IO())


def test_missing_attachment_file_visible_not_crash(tmp_path):
    """引用的附件文件丢失:发送视图降级为文本标记,不静默也不崩。"""
    msg = {"role": "user", "content": [
        {"type": "image_ref", "image_ref": {"path": str(tmp_path / "nope.png"), "mime": "image/png"}},
    ]}
    view = agent._fixed_history_view([msg], agent.IO())
    part = view[0]["content"][0] if isinstance(view[0]["content"], list) else None
    # 要么替换为文本说明,要么保留但带缺失标记;关键是不抛异常且可见
    rendered = json.dumps(view[0]["content"], ensure_ascii=False)
    assert "nope.png" in rendered or "missing" in rendered.lower() or "缺失" in rendered
