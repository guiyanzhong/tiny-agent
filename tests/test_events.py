"""C2 结构化事件:run_id/seq 信封、覆盖文本/工具/进度/终态、回放确定性。"""
import asyncio
import copy
import json
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import agent
from test_run_turn import FakeClient, _content_chunk, _tc_chunk, _usage_chunk, FakeIO, _finish_chunk


def _collect(session):
    events = []
    session.subscribers.append(events.append)
    return events


def _strip(evts):
    """去掉每次运行都不同的字段,只留可回放对比的部分。"""
    return [
        {k: v for k, v in e.items() if k not in ("ts", "run_id")}
        for e in evts
    ]


def test_event_envelope_and_seq(tmp_path):
    """每个事件带 run_id/seq;seq 单调递增。"""
    sess = agent.Session(root=str(tmp_path))
    events = _collect(sess)
    client = FakeClient([[_content_chunk("hi"), _usage_chunk()]])
    asyncio.run(agent.run_turn(client, None, "go", io=FakeIO(), session=sess))
    assert events, "应该发出事件"
    for e in events:
        assert e["run_id"]
        assert "seq" in e and "ts" in e and "type" in e
    seqs = [e["seq"] for e in events]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs), "seq 严格递增"


def test_events_cover_text_tool_progress_terminal(tmp_path):
    """一轮带工具的完整运行覆盖:text_delta/tool_start/tool_end/progress/run_end。"""
    sess = agent.Session(root=str(tmp_path))
    events = _collect(sess)
    call = json.dumps({"path": "x.txt", "content": "v"})
    client = FakeClient([
        [_tc_chunk(0, "write_file", call, "c0"), _usage_chunk()],
        [_content_chunk("finished"), _usage_chunk()],
    ])
    asyncio.run(agent.run_turn(client, None, "go", io=FakeIO(), session=sess))
    types = [e["type"] for e in events]
    assert types[0] == "run_start"
    assert "text_delta" in types
    assert "tool_start" in types
    assert "tool_end" in types
    assert "progress" in types
    assert types[-1] == "run_end", "唯一终态必须是最后一个事件"
    assert types.count("run_end") == 1, "唯一终态"
    run_end = events[-1]
    assert run_end["status"] == "completed"
    # tool 事件配对且带工具名
    starts = [e for e in events if e["type"] == "tool_start"]
    ends = [e for e in events if e["type"] == "tool_end"]
    assert len(starts) == len(ends) == 1
    assert starts[0]["name"] == "write_file"
    assert ends[0]["name"] == "write_file"


def test_file_delivered_on_write_success(tmp_path):
    """写文件成功发出 file_delivered,带路径;失败不发。"""
    sess = agent.Session(root=str(tmp_path))
    events = _collect(sess)
    call = json.dumps({"path": "delivered.txt", "content": "v"})
    client = FakeClient([
        [_tc_chunk(0, "write_file", call, "c0"), _usage_chunk()],
        [_content_chunk("done"), _usage_chunk()],
    ])
    asyncio.run(agent.run_turn(client, None, "go", io=FakeIO(), session=sess))
    delivered = [e for e in events if e["type"] == "file_delivered"]
    assert len(delivered) == 1
    assert delivered[0]["path"].endswith("delivered.txt")


def test_replay_determinism(tmp_path):
    """验收:同一假流回放两次,事件类型顺序与内容一致(去掉 id/ts)。"""
    counter = {"n": 0}

    def build():
        # 每次回放用独立项目目录:交付物注册表的版本递增是真实的累积状态,
        # 回放确定性针对的是事件流本身,不包含跨项目共享的存储状态
        counter["n"] += 1
        proj = tmp_path / f"replay-{counter['n']}"
        proj.mkdir()
        sess = agent.Session(root=str(proj))
        events = _collect(sess)
        call = json.dumps({"path": "r.txt", "content": "v"})
        client = FakeClient([
            [_content_chunk("part1 "), _tc_chunk(0, "write_file", call, "c0"), _usage_chunk()],
            [_content_chunk("part2 done"), _usage_chunk()],
        ])
        asyncio.run(agent.run_turn(client, None, "go", io=FakeIO(), session=sess))
        return events, str(proj)

    def normalized(evts, root):
        # 不同回放的项目路径本身不同;把 root 归一化后再比,事件结构/顺序/内容必须一致
        return json.loads(json.dumps(_strip(evts)).replace(root, "<root>"))

    first_evts, first_root = build()
    second_evts, second_root = build()
    assert normalized(first_evts, first_root) == normalized(second_evts, second_root)


def test_cancel_terminates_with_interrupted(tmp_path):
    """取消收尾:最后一个事件是 run_end(interrupted),之后无事件。"""
    sess = agent.Session(root=str(tmp_path))
    events = _collect(sess)

    async def scenario():
        class SlowStream:
            def __init__(self):
                self._items = [_content_chunk("slow"), _usage_chunk()]
            def __aiter__(self):
                return self
            async def __anext__(self):
                await asyncio.sleep(0.05)
                if self._items:
                    return self._items.pop(0)
                raise StopAsyncIteration
            async def close(self):
                pass

        async def create(**kw):
            return SlowStream()
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        task = asyncio.ensure_future(agent.run_turn(client, None, "go", io=FakeIO(), session=sess))
        await asyncio.sleep(0.02)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    asyncio.run(scenario())
    assert events[-1]["type"] == "run_end"
    assert events[-1]["status"] == "interrupted"


def test_api_error_terminates_with_error(tmp_path):
    """API 错误收尾:run_end(status=error),唯一终态。"""
    import httpx
    sess = agent.Session(root=str(tmp_path))
    events = _collect(sess)

    class _ErrCompletions:
        async def create(self, **_kw):
            raise agent.APIError("boom 500", request=httpx.Request("POST", "http://x"), body=None)

    client = SimpleNamespace(chat=SimpleNamespace(completions=_ErrCompletions()))
    asyncio.run(agent.run_turn(client, None, "go", io=FakeIO(), session=sess))
    run_ends = [e for e in events if e["type"] == "run_end"]
    assert len(run_ends) == 1
    assert run_ends[0]["status"] == "error"
    assert events[-1]["type"] == "run_end"


def test_tool_crash_end_event_still_emitted(tmp_path):
    """工具崩溃:tool_end 仍发出(带 error 标记),run_end 唯一收尾。"""
    sess = agent.Session(root=str(tmp_path))
    events = _collect(sess)
    # 不存在的工具 → dispatch 报错,但仍应有 tool_end
    call = json.dumps({"command": "echo hi"})
    client = FakeClient([
        [_tc_chunk(0, "no_such_tool", call, "c0"), _usage_chunk()],
        [_content_chunk("done"), _usage_chunk()],
    ])
    asyncio.run(agent.run_turn(client, None, "go", io=FakeIO(), session=sess))
    types = [e["type"] for e in events]
    assert "tool_end" in types
    assert types[-1] == "run_end"
    end = [e for e in events if e["type"] == "tool_end"][0]
    assert end.get("error") or "rror" in str(end.get("result_preview", ""))


def test_parallel_tools_each_get_events(tmp_path):
    """并行只读调用:每个调用各有独立 tool_start/tool_end。"""
    (tmp_path / "a.txt").write_text("A")
    (tmp_path / "b.txt").write_text("B")
    sess = agent.Session(root=str(tmp_path))
    events = _collect(sess)
    client = FakeClient([
        [_tc_chunk(0, "read_file", '{"path":"a.txt"}', "c0"),
         _tc_chunk(1, "read_file", '{"path":"b.txt"}', "c1"), _usage_chunk()],
        [_content_chunk("done"), _usage_chunk()],
    ])
    asyncio.run(agent.run_turn(client, None, "go", io=FakeIO(), session=sess))
    starts = [e for e in events if e["type"] == "tool_start"]
    ends = [e for e in events if e["type"] == "tool_end"]
    assert len(starts) == len(ends) == 2
    ids_start = {e["tool_call_id"] for e in starts}
    ids_end = {e["tool_call_id"] for e in ends}
    assert ids_start == ids_end == {"c0", "c1"}
