"""C2 structured events: run_id/seq envelope, covering text/tools/progress/terminal state, replay determinism."""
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
    """Strip fields that differ per run, keeping only the replay-comparable parts."""
    return [
        {k: v for k, v in e.items() if k not in ("ts", "run_id")}
        for e in evts
    ]


def test_event_envelope_and_seq(tmp_path):
    """Every event carries run_id/seq; seq monotonically increases."""
    sess = agent.Session(root=str(tmp_path))
    events = _collect(sess)
    client = FakeClient([[_content_chunk("hi"), _usage_chunk()]])
    asyncio.run(agent.run_turn(client, None, "go", io=FakeIO(), session=sess))
    assert events, "should emit events"
    for e in events:
        assert e["run_id"]
        assert "seq" in e and "ts" in e and "type" in e
    seqs = [e["seq"] for e in events]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs), "seq strictly increasing"


def test_events_cover_text_tool_progress_terminal(tmp_path):
    """One full run with tools covers: text_delta/tool_start/tool_end/progress/run_end."""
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
    assert types[-1] == "run_end", "the single terminal state must be the last event"
    assert types.count("run_end") == 1, "single terminal state"
    run_end = events[-1]
    assert run_end["status"] == "completed"
    # tool events pair up and carry tool names
    starts = [e for e in events if e["type"] == "tool_start"]
    ends = [e for e in events if e["type"] == "tool_end"]
    assert len(starts) == len(ends) == 1
    assert starts[0]["name"] == "write_file"
    assert ends[0]["name"] == "write_file"


def test_file_delivered_on_write_success(tmp_path):
    """Successful file writes emit file_delivered with path; failures don't."""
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
    """Acceptance: the same fake stream replayed twice yields identical event type order and content (minus id/ts)."""
    counter = {"n": 0}

    def build():
        # each replay uses its own project directory: deliverable registry version increments are real cumulative state;
        # replay determinism concerns the event stream itself, not storage state shared across projects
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
        # project paths differ across replays; compare after normalizing root — event structure/order/content must match
        return json.loads(json.dumps(_strip(evts)).replace(root, "<root>"))

    first_evts, first_root = build()
    second_evts, second_root = build()
    assert normalized(first_evts, first_root) == normalized(second_evts, second_root)


def test_cancel_terminates_with_interrupted(tmp_path):
    """Cancellation teardown: the last event is run_end(interrupted), nothing after."""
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
    """API error teardown: run_end(status=error), single terminal state."""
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
    """Tool crash: tool_end still emitted (with error mark), run_end closes uniquely."""
    sess = agent.Session(root=str(tmp_path))
    events = _collect(sess)
    # nonexistent tool → dispatch errors, but tool_end should still exist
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
    """Parallel read-only calls: each call gets its own tool_start/tool_end."""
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
