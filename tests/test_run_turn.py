"""run_turn integration tests: fake streaming client, no GPU/network touched."""
import asyncio
import json
import os
import time
from collections import Counter
from types import SimpleNamespace

import pytest

import agent
import tools


@pytest.fixture(autouse=True)
def _tmp_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


# ---------- fake OpenAI streaming client ----------


class _AsyncStream:
    """Simulates the openai AsyncStream: async-for iteration + close()."""

    def __init__(self, items):
        self._it = iter(items)

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self._it)
        except StopIteration:
            raise StopAsyncIteration

    async def close(self):
        pass


def _content_chunk(text, finish_reason=None):
    choice = SimpleNamespace(delta=SimpleNamespace(
        reasoning_content=None, content=text, tool_calls=None))
    if finish_reason is not None:
        choice.finish_reason = finish_reason
    return SimpleNamespace(usage=None, choices=[choice])


def _finish_chunk(finish_reason):
    return SimpleNamespace(
        usage=None,
        choices=[SimpleNamespace(
            delta=SimpleNamespace(reasoning_content=None, content=None, tool_calls=None),
            finish_reason=finish_reason)],
    )


def _reasoning_chunk(text, field="reasoning"):
    return SimpleNamespace(
        usage=None,
        choices=[SimpleNamespace(delta=SimpleNamespace(
            reasoning_content=text if field == "reasoning_content" else None,
            reasoning=text if field == "reasoning" else None,
            reasoning_details=None, content=None, tool_calls=None))],
    )


def _reasoning_details_chunk(details):
    return SimpleNamespace(
        usage=None,
        choices=[SimpleNamespace(delta=SimpleNamespace(
            reasoning_content=None, reasoning=None, reasoning_details=details,
            content=None, tool_calls=None))],
    )


def _tc_chunk(index, name, arguments, call_id):
    tc = SimpleNamespace(index=index, id=call_id,
                         function=SimpleNamespace(name=name, arguments=arguments))
    return SimpleNamespace(
        usage=None,
        choices=[SimpleNamespace(delta=SimpleNamespace(
            reasoning_content=None, content=None, tool_calls=[tc]))],
    )


def _usage_chunk(prompt=100, completion=10):
    return SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=prompt, completion_tokens=completion,
            prompt_tokens_details=SimpleNamespace(cached_tokens=0),
            completion_tokens_details=None),
        choices=[],
    )


class _FakeCompletions:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []  # record kwargs of each create call (messages deep-copied at the time, later appends don't pollute assertions)

    async def create(self, **kw):
        import copy
        self.calls.append(copy.deepcopy(kw))
        return _AsyncStream(self._responses.pop(0))


class FakeClient:
    """Returns preset chunk lists in order; each element is an async chunk iterator for one round of response."""

    def __init__(self, responses):
        self.chat = SimpleNamespace(completions=_FakeCompletions(responses))


def _run(client):
    messages = [{"role": "system", "content": "sys"}]
    asyncio.run(agent.run_turn(client, messages, "go"))
    return messages


# ---------- tests ----------


def test_parallel_tool_calls_then_final_text():
    open("a.txt", "w").write("AAA")
    open("b.txt", "w").write("BBB")
    client = FakeClient([
        [_tc_chunk(0, "read_file", '{"path": "a.txt"}', "call_a"),
         _tc_chunk(1, "read_file", '{"path": "b.txt"}', "call_b"),
         _usage_chunk()],
        [_content_chunk("done."), _usage_chunk()],
    ])
    messages = _run(client)
    roles = [m["role"] for m in messages]
    assert roles == ["system", "user", "assistant", "tool", "tool", "assistant"]
    tool_msgs = [m for m in messages if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["call_a", "call_b"]
    assert "AAA" in tool_msgs[0]["content"] and "BBB" in tool_msgs[1]["content"]
    assert messages[-1]["content"] == "done."


def test_bad_json_tool_call_returns_error_message():
    client = FakeClient([
        [SimpleNamespace(usage=None, choices=[SimpleNamespace(delta=SimpleNamespace(
            reasoning_content=None, content=None,
            tool_calls=[SimpleNamespace(index=0, id="c1", function=SimpleNamespace(
                name="read_file", arguments="{broken json"))]))]),
         _usage_chunk()],
        [_content_chunk("ok"), _usage_chunk()],
    ])
    messages = _run(client)
    assert "not valid JSON" in messages[3]["content"]


@pytest.mark.parametrize(
    ("base_url", "field", "echo_field"),
    [
        ("https://openrouter.ai/api/v1", "reasoning", "reasoning"),
        ("https://api.deepseek.com/v1", "reasoning_content", "reasoning_content"),
    ],
)
def test_reasoning_is_echoed_in_assistant_history_after_tool_call(monkeypatch, base_url, field, echo_field):
    monkeypatch.setattr(agent, "BASE_URL", base_url)
    monkeypatch.setattr(agent, "MODEL", "test-model")
    open("a.txt", "w").write("AAA")
    thought = "I should inspect the file first"
    client = FakeClient([
        [_reasoning_chunk(thought, field),
         _tc_chunk(0, "read_file", '{"path": "a.txt"}', "call_reasoning"),
         _usage_chunk()],
        [_content_chunk("done"), _usage_chunk()],
    ])

    messages = _run(client)

    assistant = messages[2]
    assert assistant[echo_field] == thought
    assert client.chat.completions.calls[1]["messages"][2][echo_field] == thought
    other_field = "reasoning_content" if echo_field == "reasoning" else "reasoning"
    assert other_field not in assistant


def test_openrouter_reasoning_details_are_echoed_without_flattening(monkeypatch):
    monkeypatch.setattr(agent, "BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setattr(agent, "MODEL", "test-model")
    open("a.txt", "w").write("AAA")
    details = [
        {"type": "reasoning.text", "text": "I should inspect the file first", "signature": "sig"},
        {"type": "reasoning.encrypted", "data": "opaque"},
    ]
    client = FakeClient([
        [_reasoning_details_chunk(details),
         _tc_chunk(0, "read_file", '{"path": "a.txt"}', "call_details"),
         _usage_chunk()],
        [_content_chunk("done"), _usage_chunk()],
    ])

    messages = _run(client)

    assistant = messages[2]
    assert assistant["reasoning_details"] == details
    assert "reasoning" not in assistant and "reasoning_content" not in assistant
    assert client.chat.completions.calls[1]["messages"][2]["reasoning_details"] == details


def test_view_image_multimodal_returns_content_parts(tmp_path):
    tools.configure(multimodal=True)
    pytest.importorskip("PIL")
    from PIL import Image
    img = tmp_path / "red.png"
    Image.new("RGB", (8, 8), color="red").save(img)
    client = FakeClient([
        [_tc_chunk(0, "view_image", json.dumps({"image_path": str(img)}), "c_img"),
         _usage_chunk()],
        [_content_chunk("a red square"), _usage_chunk()],
    ])
    messages = _run(client)
    tool_msg = next(m for m in messages if m["role"] == "tool")
    assert isinstance(tool_msg["content"], list)
    kinds = [p["type"] for p in tool_msg["content"]]
    assert "text" in kinds and "image_url" in kinds
    assert tool_msg["content"][1]["image_url"]["url"].startswith("data:image/")


def test_spawn_subagent_returns_summary():
    client = FakeClient([
        [_tc_chunk(0, "spawn_subagent",
                   '{"task": "count files", "context": "ctx"}', "c_sub"),
         _usage_chunk()],
        # the sub-agent's own response (same fake client)
        [_content_chunk("sub result: 2 files"), _usage_chunk()],
        # the main agent's final reply
        [_content_chunk("final"), _usage_chunk()],
    ])
    messages = _run(client)
    tool_msg = next(m for m in messages if m["role"] == "tool")
    assert "sub result: 2 files" in tool_msg["content"]
    assert messages[-1]["content"] == "final"


def test_auto_compact_writes_notes_md(tmp_path, monkeypatch):
    monkeypatch.setattr(agent, "CTX_BUDGET", 100)
    monkeypatch.setattr(agent, "PRESSURE_RATIO", 0.5)
    monkeypatch.setattr(agent, "AUTO_COMPACT", True)
    # round 1: one tool call + usage 60 >= 100*0.5 → pressure check triggers compact after tool execution
    # round 2: model returns status-summary text → agent.py writes NOTES.md → stops
    open("f.txt", "w").write("x")
    client = FakeClient([
        [_tc_chunk(0, "read_file", '{"path": "f.txt"}', "c0"), _usage_chunk(prompt=60)],
        [_content_chunk("SNAPSHOT: task=x, next=y\nSNAPSHOT_COMPLETE"), _usage_chunk()],
    ])
    messages = _run(client)
    assert os.path.isfile("NOTES.md")
    assert "SNAPSHOT" in open("NOTES.md").read()
    # compact instruction injected as a user message
    assert any(m.get("role") == "user" and "state snapshot" in str(m.get("content", ""))
               for m in messages)


def test_manual_compact_omits_tools():
    """compact iteration passes no tools: the model can only reply plain text, the server won't parse giant tool-call JSON again."""
    client = FakeClient([[_content_chunk("SNAPSHOT\nSNAPSHOT_COMPLETE"), _usage_chunk()]])
    messages = [{"role": "system", "content": "sys"}]
    asyncio.run(agent.run_turn(client, messages, agent.COMPACT_PROMPT, compact=True))
    assert "tools" not in client.chat.completions.calls[0]
    assert "SNAPSHOT" in open("NOTES.md").read()


def test_compact_empty_reply_retries():
    """When compact gets an empty reply, urge a retry instead of failing outright."""
    client = FakeClient([
        [_content_chunk(""), _usage_chunk()],
        [_content_chunk("SNAPSHOT-2\nSNAPSHOT_COMPLETE"), _usage_chunk()],
    ])
    messages = [{"role": "system", "content": "sys"}]
    asyncio.run(agent.run_turn(client, messages, agent.COMPACT_PROMPT, compact=True))
    assert "SNAPSHOT-2" in open("NOTES.md").read()
    assert len(client.chat.completions.calls) == 2


def test_compact_length_truncation_preserves_previous_notes():
    open("NOTES.md", "w").write("GOOD-SNAPSHOT")
    io = FakeIO()
    client = FakeClient([[_content_chunk("PARTIAL", finish_reason="length"), _usage_chunk()]])
    messages = [{"role": "system", "content": "sys"}]
    asyncio.run(agent.run_turn(client, messages, agent.COMPACT_PROMPT, io=io, compact=True))
    assert open("NOTES.md").read() == "GOOD-SNAPSHOT"
    assert any("truncated" in line for line in io.lines)
    assert not any("compact done" in line for line in io.lines)


def test_compact_missing_finish_with_completion_marker_is_compatible():
    """Legacy backends missing finish_reason: still accepted when the stream ends cleanly with a completion marker."""
    client = FakeClient([[_content_chunk("SNAPSHOT-no-finish\nSNAPSHOT_COMPLETE"), _usage_chunk()]])
    messages = [{"role": "system", "content": "sys"}]
    asyncio.run(agent.run_turn(client, messages, agent.COMPACT_PROMPT, compact=True))
    assert "SNAPSHOT-no-finish" in open("NOTES.md").read()


def test_compact_missing_finish_without_marker_preserves_previous_notes(monkeypatch):
    monkeypatch.setattr(agent, "AUTO_COMPACT_MAX_ITER", 1)
    open("NOTES.md", "w").write("GOOD-SNAPSHOT")
    client = FakeClient([[_content_chunk("PARTIAL-NO-MARKER"), _usage_chunk()]])
    messages = [{"role": "system", "content": "sys"}]
    asyncio.run(agent.run_turn(client, messages, agent.COMPACT_PROMPT, compact=True))
    assert open("NOTES.md").read() == "GOOD-SNAPSHOT"
    assert len(client.chat.completions.calls) == 1


def test_compact_empty_reply_exhaustion_preserves_previous_notes(monkeypatch):
    monkeypatch.setattr(agent, "AUTO_COMPACT_MAX_ITER", 1)
    open("NOTES.md", "w").write("GOOD-SNAPSHOT")
    client = FakeClient([[_content_chunk(""), _usage_chunk()]])
    messages = [{"role": "system", "content": "sys"}]
    asyncio.run(agent.run_turn(client, messages, agent.COMPACT_PROMPT, compact=True))
    assert open("NOTES.md").read() == "GOOD-SNAPSHOT"


def test_compact_write_failure_preserves_previous_notes(monkeypatch):
    open("NOTES.md", "w").write("GOOD-SNAPSHOT")
    io = FakeIO()

    def fail_write(name, args, root=None):
        assert name == "write_file"
        return "Error: simulated write failure"

    monkeypatch.setattr(tools, "run_tool", fail_write)
    client = FakeClient([[_content_chunk("NEW-SNAPSHOT\nSNAPSHOT_COMPLETE"), _usage_chunk()]])
    messages = [{"role": "system", "content": "sys"}]
    asyncio.run(agent.run_turn(client, messages, agent.COMPACT_PROMPT, io=io, compact=True))
    assert open("NOTES.md").read() == "GOOD-SNAPSHOT"
    assert any("failed to write NOTES.md" in line for line in io.lines)


def test_compact_stream_error_preserves_previous_notes(monkeypatch):
    """Stream breaks/API errors don't publish snapshots; the previous version survives after retry budget is exhausted."""
    import httpx

    monkeypatch.setattr(agent, "AUTO_COMPACT_MAX_ITER", 1)
    open("NOTES.md", "w").write("GOOD-SNAPSHOT")

    class _ErrCompletions:
        async def create(self, **_kw):
            raise agent.APIError("stream interrupted", request=httpx.Request("POST", "http://x"), body=None)

    client = SimpleNamespace(chat=SimpleNamespace(completions=_ErrCompletions()))
    messages = [{"role": "system", "content": "sys"}]
    asyncio.run(agent.run_turn(client, messages, agent.COMPACT_PROMPT, compact=True))
    assert open("NOTES.md").read() == "GOOD-SNAPSHOT"


def test_truncated_tool_calls_are_not_executed():
    client = FakeClient([[
        _tc_chunk(0, "write_file", '{"path":"b.txt","content":"x"}', "c_write"),
        _finish_chunk("length"),
        _usage_chunk(),
    ]])
    messages = _run(client)
    assert not os.path.exists("b.txt")
    tools_msgs = [m for m in messages if m["role"] == "tool"]
    assert len(tools_msgs) == 1
    assert "not executed" in tools_msgs[0]["content"]
    assert len(client.chat.completions.calls) == 1


def test_trim_notes_for_resume_preserves_head_and_tail():
    notes = "HEAD\n" + ("middle\n" * 1000) + "NEXT: close the ledger"
    out = agent._trim_notes_for_resume(notes, 1000)
    assert len(out) <= 1000
    assert "HEAD" in out
    assert "NEXT: close the ledger" in out
    assert "middle omitted" in out


class ReplIO(agent.IO):
    def __init__(self, inputs):
        super().__init__()
        self.inputs = list(inputs)
        self.lines = []

    def write(self, text="", style=""):
        self.lines.append(text)

    async def read_input(self):
        return self.inputs.pop(0) if self.inputs else "/exit"


def test_new_reports_notes_restore_only_when_notes_exist(tmp_path):
    logger = agent.SessionLogger(str(tmp_path), enabled=False)

    io = ReplIO(["/new", "/exit"])
    asyncio.run(agent.repl_loop(None, [{"role": "system", "content": "sys"}], logger, io, "sys"))
    assert any("no recoverable NOTES.md found" in line for line in io.lines)
    assert not any("restored from NOTES.md" in line for line in io.lines)

    open("NOTES.md", "w").write("NEXT: continue here\nSNAPSHOT_COMPLETE")
    io2 = ReplIO(["/new", "/exit"])
    asyncio.run(agent.repl_loop(None, [{"role": "system", "content": "sys"}], logger, io2, "sys"))
    assert any("restored from NOTES.md" in line for line in io2.lines)


def test_llm_error_preserves_status():
    """API errors: pseudo Error messages don't enter the session, _STATUS isn't zeroed."""
    import httpx

    class _ErrCompletions:
        async def create(self, **_kw):
            raise agent.APIError("boom 500", request=httpx.Request("POST", "http://x"), body=None)

    client = SimpleNamespace(chat=SimpleNamespace(completions=_ErrCompletions()))
    agent._STATUS["prompt_tokens"] = 4321
    messages = [{"role": "system", "content": "sys"}]
    asyncio.run(agent.run_turn(client, messages, "go"))
    assert agent._STATUS["prompt_tokens"] == 4321
    assert not any(m.get("role") == "assistant" for m in messages)


# ---------- IO: steer injection and cancellation ----------


class FakeIO(agent.IO):
    """Test IO that collects output and presets the steer queue by batch.

    steers is a list of "batches returned per take_steers call",
    simulating steers arriving mid-turn.
    """

    def __init__(self, steers=None):
        super().__init__()
        self.lines = []
        self._steers = list(steers or [])

    def write(self, text="", style=""):
        self.lines.append(text)

    def take_steers(self):
        return self._steers.pop(0) if self._steers else []

    def pending_steers(self):
        return len(self._steers)

    def add_steer(self, text):
        self._steers.append([text])  # one element = one batch returned by one take_steers call


def test_steer_injected_at_iteration_boundary():
    """Steers queued while running are injected as user messages at the next iteration boundary."""
    open("a.txt", "w").write("AAA")
    io = FakeIO(steers=[[], ["顺便看下 b.txt"]])  # no steer in round 1, arrives after tools finish
    client = FakeClient([
        [_tc_chunk(0, "read_file", '{"path": "a.txt"}', "call_a"), _usage_chunk()],
        [_content_chunk("done."), _usage_chunk()],
    ])
    messages = [{"role": "system", "content": "sys"}]
    asyncio.run(agent.run_turn(client, messages, "go", io=io))
    roles = [m["role"] for m in messages]
    assert roles == ["system", "user", "assistant", "tool", "user", "assistant"]
    assert messages[4]["content"] == "顺便看下 b.txt"


def test_tail_steer_continues_run():
    """Tail steers: queue non-empty when the model returns control → don't hand back, inject and continue answering on the spot.

    Regression: tail steers used to leak into the next run (observed 'phantom resend' 3 hours later)."""
    class _TailCompletions(_FakeCompletions):
        """Simulate the user steering during the closing stream of the 1st create call (run still active)."""
        def __init__(self, responses, io):
            super().__init__(responses)
            self._io = io
            self._n = 0

        async def create(self, **kw):
            self._n += 1
            result = await super().create(**kw)
            if self._n == 1:
                self._io.add_steer("顺便看下 b.txt")
            return result

    io = FakeIO()
    client = SimpleNamespace(chat=SimpleNamespace(completions=_TailCompletions([
        [_content_chunk("done."), _usage_chunk()],
        [_content_chunk("b.txt: AAA"), _usage_chunk()],
    ], io)))
    messages = [{"role": "system", "content": "sys"}]
    asyncio.run(agent.run_turn(client, messages, "go", io=io))
    roles = [m["role"] for m in messages]
    assert roles == ["system", "user", "assistant", "user", "assistant"]
    assert messages[3]["content"] == "顺便看下 b.txt"
    assert io.pending_steers() == 0  # queue drained: always empty between runs


def test_steer_drained_at_run_end():
    """Backstop: a steer arriving after the last queue check (e.g. interrupt window) → committed as a proper user message at run end, not lost."""
    class _CancelCompletions(_FakeCompletions):
        def __init__(self, responses, io):
            super().__init__(responses)
            self._io = io

        async def create(self, **kw):
            self._io.add_steer("先别动了")  # the steer arrives during this call
            raise asyncio.CancelledError  # then the run is cancelled: boundary injection too late, only the closing backstop can save it

    io = FakeIO()
    client = SimpleNamespace(chat=SimpleNamespace(completions=_CancelCompletions([
        [_content_chunk("never")],
    ], io)))
    messages = [{"role": "system", "content": "sys"}]
    asyncio.run(agent.run_turn(client, messages, "go", io=io))
    assert messages[-1]["content"] == "先别动了"  # visible in the ledger, merged into the next answer
    assert io.pending_steers() == 0


def test_cancel_between_tool_calls(monkeypatch):
    """Cancelling the task between serial tool calls: remaining calls get interrupted receipts, protocol unbroken."""
    io = FakeIO()

    async def _scenario():
        inner = asyncio.create_task(agent._run_tool_calls(None, tcs, Counter(), results.append, io))
        calls = 0

        async def dispatch_then_cancel(c, n, a, _io=None, session=None):
            nonlocal calls
            calls += 1
            if calls == 1:
                inner.cancel()  # pend cancellation after the first completes, landing at the second await point
            else:
                await asyncio.sleep(0)  # simulate the await point a real dispatch always has
            return "r"

        monkeypatch.setattr(agent, "_dispatch_tool", dispatch_then_cancel)
        return await inner

    # the second call contains a write → the whole batch takes the serial path, timing deterministic
    tcs = [
        {"id": "c0", "function": {"name": "read_file", "arguments": '{"path":"a"}'}},
        {"id": "c1", "function": {"name": "write_file", "arguments": '{"path":"b","content":"x"}'}},
    ]
    results = []
    status = asyncio.run(_scenario())
    assert status == "interrupted"
    assert [r["tool_call_id"] for r in results] == ["c0", "c1"]
    assert results[0]["content"] == "r"
    assert "interrupted" in results[1]["content"]


def test_direct_shell_timeout_shows_partial_output(monkeypatch):
    monkeypatch.setattr(agent, "SHELL_TIMEOUT", 0.2)
    io = FakeIO()
    command = "echo ready; bash -c 'sleep 0.8; echo late > direct-late.txt' & sleep 5"
    t0 = time.monotonic()
    asyncio.run(agent._run_shell_direct(command, io))
    assert time.monotonic() - t0 < 1.5
    assert any("ready" in line for line in io.lines)
    assert any("command timed out" in line and "process tree stopped" in line for line in io.lines)
    time.sleep(0.9)
    assert not os.path.exists("direct-late.txt")


def test_cancel_mid_stream_interrupts():
    """Cancelling the task mid-stream: half-written messages aren't committed, the turn ends."""
    io = FakeIO()

    class _CancellingCompletions:
        async def create(self, **_kw):
            outer = asyncio.current_task()
            it = iter([_content_chunk("partial "), _content_chunk("rest")])

            class _S:
                def __init__(self):
                    self.n = 0

                def __aiter__(self):
                    return self

                async def __anext__(self):
                    self.n += 1
                    if self.n == 2:
                        outer.cancel()
                        await asyncio.sleep(0)  # let the pending cancel land at this await point
                    try:
                        return next(it)
                    except StopIteration:
                        raise StopAsyncIteration

                async def close(self):
                    pass

            return _S()

    client = SimpleNamespace(chat=SimpleNamespace(completions=_CancellingCompletions()))
    messages = [{"role": "system", "content": "sys"}]
    asyncio.run(agent.run_turn(client, messages, "go", io=io))
    roles = [m["role"] for m in messages]
    assert roles == ["system", "user"]  # the half-written assistant message is discarded, protocol unbroken


# ---------- B2 tool protocol: argument validation, independent receipts, duplicate-write interception ----------


def test_bash_empty_object_args_gets_error_receipt():
    """bash {} must not crash the whole turn: each call gets an independent error receipt, the turn continues."""
    client = FakeClient([
        [_tc_chunk(0, "bash", "{}", "c0"), _usage_chunk()],
        [_content_chunk("done"), _usage_chunk()],
    ])
    messages = _run(client)
    tool_msgs = [m for m in messages if m["role"] == "tool"]
    assert len(tool_msgs) == 1
    assert tool_msgs[0]["tool_call_id"] == "c0"
    assert "command" in tool_msgs[0]["content"]
    assert messages[-1]["content"] == "done"


def test_array_args_get_error_receipt_not_crash():
    """read_file with [] arguments: valid JSON but not an object — the summarization phase must not throw AttributeError."""
    client = FakeClient([
        [_tc_chunk(0, "read_file", "[]", "c0"), _usage_chunk()],
        [_content_chunk("done"), _usage_chunk()],
    ])
    messages = _run(client)
    tool_msgs = [m for m in messages if m["role"] == "tool"]
    assert len(tool_msgs) == 1
    assert "object" in tool_msgs[0]["content"]
    assert messages[-1]["content"] == "done"


def test_write_then_invalid_bash_both_get_receipts():
    """First write_file succeeds, second bash {} has bad arguments: both receipts must exist,
    the next request's protocol intact; the write happens only once."""
    client = FakeClient([
        [_tc_chunk(0, "write_file", '{"path":"w.txt","content":"x"}', "c0"),
         _tc_chunk(1, "bash", "{}", "c1"),
         _usage_chunk()],
        [_content_chunk("done"), _usage_chunk()],
    ])
    messages = _run(client)
    assert open("w.txt").read() == "x"
    tool_msgs = [m for m in messages if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["c0", "c1"]
    assert tool_msgs[0]["content"].startswith("Wrote ")
    assert "command" in tool_msgs[1]["content"]
    assert messages[-1]["content"] == "done"


def test_missing_required_arg_gets_error_receipt():
    """Agent-level tools (load_skill) missing required parameters also get receipts, no KeyError."""
    client = FakeClient([
        [_tc_chunk(0, "load_skill", "{}", "c0"), _usage_chunk()],
        [_content_chunk("done"), _usage_chunk()],
    ])
    messages = _run(client)
    tool_msgs = [m for m in messages if m["role"] == "tool"]
    assert len(tool_msgs) == 1
    assert "name" in tool_msgs[0]["content"]
    assert messages[-1]["content"] == "done"


def test_tool_crash_still_produces_receipt(monkeypatch):
    """Unexpected internal tool exceptions (not cancellation) become Error receipts; the turn doesn't crash, later requests stay protocol-intact."""

    async def boom(_command, cwd=None):
        raise RuntimeError("executor exploded")

    monkeypatch.setattr(tools, "run_bash", boom)
    client = FakeClient([
        [_tc_chunk(0, "bash", '{"command":"echo hi"}', "c0"), _usage_chunk()],
        [_content_chunk("done"), _usage_chunk()],
    ])
    messages = _run(client)
    tool_msgs = [m for m in messages if m["role"] == "tool"]
    assert len(tool_msgs) == 1
    assert "executor exploded" in tool_msgs[0]["content"]
    assert messages[-1]["content"] == "done"


def test_repeat_write_blocked_before_limit_execution(monkeypatch):
    """When the same write_file call repeats to the limit, the Nth is intercepted before execution:
    side effects = REPEAT_LIMIT - 1, rather than writing first then stopping."""
    real_write = tools._write_file
    writes = []

    def counting_write(path, content, root=None):
        writes.append(path)
        return real_write(path, content, root)

    monkeypatch.setattr(tools, "_write_file", counting_write)
    monkeypatch.setattr(agent, "REPEAT_LIMIT", 3)
    args = json.dumps({"path": "w.txt", "content": "x"})
    client = FakeClient([
        [_tc_chunk(0, "write_file", args, "c0"), _usage_chunk()],
        [_tc_chunk(0, "write_file", args, "c1"), _usage_chunk()],
        [_tc_chunk(0, "write_file", args, "c2"), _usage_chunk()],
        [_content_chunk("unreachable"), _usage_chunk()],
    ])
    messages = _run(client)
    assert len(writes) == 2  # the third is intercepted before execution
    tool_msgs = [m for m in messages if m["role"] == "tool"]
    assert len(tool_msgs) == 3
    assert "repeated" in tool_msgs[2]["content"]
    assert messages[-1]["role"] == "tool"  # runaway hands back control, no final text


def test_repeat_read_still_executes_before_limit(monkeypatch):
    """Read-only repetition: first two run normally, the third is intercepted."""
    open("a.txt", "w").write("AAA")
    monkeypatch.setattr(agent, "REPEAT_LIMIT", 3)
    args = '{"path":"a.txt"}'
    client = FakeClient([
        [_tc_chunk(0, "read_file", args, "c0"), _usage_chunk()],
        [_tc_chunk(0, "read_file", args, "c1"), _usage_chunk()],
        [_tc_chunk(0, "read_file", args, "c2"), _usage_chunk()],
    ])
    messages = _run(client)
    tool_msgs = [m for m in messages if m["role"] == "tool"]
    assert "AAA" in tool_msgs[0]["content"]
    assert "AAA" in tool_msgs[1]["content"]
    assert "AAA" not in tool_msgs[2]["content"]


# ---------- B2 recovery: missing receipts marked unknown, never auto-replayed ----------


def _tc(id_, name="write_file", args='{"path":"w.txt","content":"x"}'):
    return {"id": id_, "type": "function", "function": {"name": name, "arguments": args}}


def test_repair_missing_receipts_inserts_unknown_marker():
    msgs = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": None, "tool_calls": [_tc("c0"), _tc("c1")]},
        {"role": "tool", "tool_call_id": "c0", "content": "Wrote w.txt"},
        {"role": "user", "content": "next"},
    ]
    n = agent._repair_missing_receipts(msgs)
    assert n == 1
    roles = [m["role"] for m in msgs]
    assert roles == ["system", "user", "assistant", "tool", "tool", "user"]
    inserted = msgs[4]
    assert inserted["tool_call_id"] == "c1"
    assert "unknown" in inserted["content"]
    assert "核实" in inserted["content"] or "verify" in inserted["content"].lower()


def test_repair_missing_receipts_complete_batch_is_noop():
    msgs = [
        {"role": "assistant", "content": None, "tool_calls": [_tc("c0")]},
        {"role": "tool", "tool_call_id": "c0", "content": "ok"},
    ]
    assert agent._repair_missing_receipts(msgs) == 0
    assert len(msgs) == 2


def test_repair_missing_receipts_handles_crash_before_any_receipt():
    """Process exits before the receipt: the whole batch dangles, all get unknown markers."""
    msgs = [
        {"role": "assistant", "content": None, "tool_calls": [_tc("c0"), _tc("c1")]},
    ]
    n = agent._repair_missing_receipts(msgs)
    assert n == 2
    assert [m["tool_call_id"] for m in msgs[1:]] == ["c0", "c1"]
    assert all("unknown" in m["content"] for m in msgs[1:])


def test_resume_marks_unknown_tool_results(tmp_path):
    """/resume recovering a log missing receipts: user-visible warning, in-memory protocol backfilled."""
    sess_dir = tmp_path / "sessions"
    sess_dir.mkdir()
    path = sess_dir / "session-broken.jsonl"
    events = [
        {"type": "meta", "ts": 1, "model": "m"},
        {"type": "message", "message": {"role": "system", "content": "s"}},
        {"type": "message", "message": {"role": "user", "content": "do it"}},
        {"type": "message", "message": {"role": "assistant", "content": None,
                                        "tool_calls": [_tc("c0"), _tc("c1")]}},
        {"type": "message", "message": {"role": "tool", "tool_call_id": "c0", "content": "Wrote w.txt"}},
    ]
    with open(path, "w", encoding="utf-8") as f:
        for ev in events:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")
    logger = agent.SessionLogger(str(tmp_path), enabled=False)
    io = ReplIO([f"/resume {path}", "/exit"])
    asyncio.run(agent.repl_loop(None, [{"role": "system", "content": "sys"}], logger, io, "sys"))
    assert any("unknown" in line for line in io.lines)


# ---------- B2 send view fixes broken arguments without touching history objects ----------


def test_broken_history_tool_args_fixed_in_send_view_only():
    """Broken arguments are fixed to {} in the send view; in-memory history keeps the original, log objects aren't rewritten."""
    broken = '{"path":"NOTES.md","content":"# 报告…'
    client = FakeClient([[_content_chunk("ok"), _usage_chunk()]])
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "c1", "type": "function",
            "function": {"name": "write_file", "arguments": broken},
        }]},
        {"role": "tool", "tool_call_id": "c1", "content": "err"},
    ]
    asyncio.run(agent.run_turn(client, messages, "go"))
    # in-memory history not rewritten
    assert messages[1]["tool_calls"][0]["function"]["arguments"] == broken
    # the view sent to the server is fixed
    sent = client.chat.completions.calls[0]["messages"]
    assert sent[1]["tool_calls"][0]["function"]["arguments"] == "{}"
    # with no side effects the view is the original list (zero-copy)
    clean = [{"role": "system", "content": "sys"}]
    assert agent._fixed_history_view(clean, agent.IO()) is clean


# ---------- B2 log write failures visible ----------


def test_logger_write_failure_is_visible(tmp_path):
    logger = agent.SessionLogger(str(tmp_path), enabled=True)
    logger.start("sys")
    logger.path = str(tmp_path / "gone" / "session-x.jsonl")  # directory doesn't exist, append must fail
    io = FakeIO()
    client = FakeClient([[_content_chunk("hi"), _usage_chunk()]])
    messages = [{"role": "system", "content": "sys"}]
    asyncio.run(agent.run_turn(client, messages, "go", logger=logger, io=io))
    assert any("not persisted" in line for line in io.lines)
    assert messages[-1]["content"] == "hi"  # log failure doesn't affect the conversation itself


# ---------- B3 batch budget and pre-request estimation ----------


def test_batch_budget_shrinks_large_parallel_results(monkeypatch):
    """Multiple large results in parallel: batch hard budget, longest results shortened with full text spilled to disk."""
    monkeypatch.setattr(agent, "TOOL_BATCH_MAX_CHARS", 4000)
    big_a = "\n".join(f"aaaa{i:04d}" + "A" * 90 for i in range(100))  # ~10k multi-line
    big_b = "\n".join(f"bbbb{i:04d}" + "B" * 90 for i in range(100))
    open("a.txt", "w").write(big_a)
    open("b.txt", "w").write(big_b)
    client = FakeClient([
        [_tc_chunk(0, "read_file", '{"path":"a.txt","limit":400}', "ca"),
         _tc_chunk(1, "read_file", '{"path":"b.txt","limit":400}', "cb"),
         _usage_chunk()],
        [_content_chunk("done"), _usage_chunk()],
    ])
    messages = _run(client)
    tool_msgs = [m for m in messages if m["role"] == "tool"]
    total = sum(len(m["content"]) for m in tool_msgs)
    assert total <= 4000
    assert any("full output saved to" in m["content"] for m in tool_msgs)
    # full text retrievable from overflow
    saved = [f for f in os.listdir(tools.OVERFLOW_DIR) if f.startswith("tool-")]
    assert saved
    assert any("aaaa0000" in open(os.path.join(tools.OVERFLOW_DIR, f)).read() for f in saved)


def test_batch_budget_small_results_untouched(monkeypatch):
    monkeypatch.setattr(agent, "TOOL_BATCH_MAX_CHARS", 4000)
    open("small.txt", "w").write("tiny")
    client = FakeClient([
        [_tc_chunk(0, "read_file", '{"path":"small.txt"}', "c0"), _usage_chunk()],
        [_content_chunk("done"), _usage_chunk()],
    ])
    messages = _run(client)
    tool_msg = next(m for m in messages if m["role"] == "tool")
    assert "tiny" in tool_msg["content"]
    assert "full output saved to" not in tool_msg["content"]


def test_zero_usage_falls_back_to_estimate():
    """Server doesn't return usage: the status line shows an estimate, not 0."""
    io = FakeIO()
    client = FakeClient([[_content_chunk("hi")]])  # no usage chunk
    messages = [{"role": "system", "content": "sys"}]
    asyncio.run(agent.run_turn(client, messages, "go", io=io))
    ctx_lines = [line for line in io.lines if "ctx:" in line]
    assert ctx_lines
    assert "est" in ctx_lines[0]
    assert "in 0 " not in ctx_lines[0]


def test_pressure_uses_estimate_when_usage_missing(monkeypatch):
    """No usage and history already over the window: pressure judgment uses estimation to trigger compact, not blind continuation."""
    monkeypatch.setattr(agent, "CTX_BUDGET", 200)
    monkeypatch.setattr(agent, "PRESSURE_RATIO", 0.5)
    monkeypatch.setattr(agent, "AUTO_COMPACT", True)
    big_content = "\n".join(f"line{i} " + "x" * 40 for i in range(200))  # ~10k chars, estimate far exceeds 200*0.5
    open("big.txt", "w").write(big_content)
    client = FakeClient([
        [_tc_chunk(0, "read_file", '{"path":"big.txt","limit":400}', "c0")],  # no usage
        [_content_chunk("SNAPSHOT\nSNAPSHOT_COMPLETE"), _usage_chunk(prompt=150)],
    ])
    messages = [{"role": "system", "content": "sys"}]
    io = FakeIO()
    asyncio.run(agent.run_turn(client, messages, "go", io=io))
    assert any("context pressure" in line or "compact" in line for line in io.lines)
    assert os.path.isfile("NOTES.md")


# ---------- B5 CLI regression ----------


def test_steer_with_image_builds_multimodal_message(monkeypatch):
    """Steers and normal input share the same message construction: steers with images assemble into multimodal content parts."""
    pytest.importorskip("PIL")
    from PIL import Image
    monkeypatch.setattr(agent, "MULTIMODAL", True)
    img = "steer-img.png"
    Image.new("RGB", (8, 8), color="blue").save(img)
    open("a.txt", "w").write("AAA")
    io = FakeIO(steers=[[], [f"看下 {img} 这张图"]])
    client = FakeClient([
        [_tc_chunk(0, "read_file", '{"path": "a.txt"}', "call_a"), _usage_chunk()],
        [_content_chunk("done."), _usage_chunk()],
    ])
    messages = [{"role": "system", "content": "sys"}]
    asyncio.run(agent.run_turn(client, messages, "go", io=io))
    steer_msg = next(m for m in messages if m["role"] == "user" and m is not messages[1])
    assert isinstance(steer_msg["content"], list)
    kinds = [p["type"] for p in steer_msg["content"]]
    # C3: memory/log holds the stable image_ref; the send view expands it into a data URL in _fixed_history_view
    assert "image_ref" in kinds
    # the request sent to the model has the expanded image_url
    last_call = client.chat.completions.calls[-1]
    sent = [p for m in last_call["messages"] if isinstance(m.get("content"), list)
            for p in m["content"] if p.get("type") == "image_url"]
    assert sent and sent[0]["image_url"]["url"].startswith("data:image/")


def test_make_terminal_io_non_tty_avoids_prompt_session(monkeypatch):
    """Non-TTY (pipe/redirect) doesn't create a PromptSession: input and output share the same interactivity judgment."""
    if not agent._PROMPT_TOOLKIT:
        pytest.skip("prompt_toolkit not installed")
    monkeypatch.setattr(agent.sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(agent.sys.stdout, "isatty", lambda: False)
    io = agent._make_terminal_io()
    assert io._prompt_async is None


def test_agent_imports_without_prompt_toolkit():
    """Without prompt_toolkit: importing agent must not raise NameError."""
    import subprocess
    code = (
        "import sys\n"
        "sys.modules['prompt_toolkit'] = None  # a None entry makes import raise ImportError directly\n"
        "import agent\n"
        "print('import-ok')\n"
    )
    repo = os.path.dirname(os.path.abspath(agent.__file__))
    proc = subprocess.run(["python3", "-c", code], capture_output=True, text=True, cwd=repo)
    assert "import-ok" in proc.stdout, proc.stderr[-500:]


def test_fake_client_records_deepcopy_of_messages():
    """The fake upstream records a deep copy at request time: later history appends don't pollute the first request's snapshot."""
    open("a.txt", "w").write("AAA")
    client = FakeClient([
        [_tc_chunk(0, "read_file", '{"path":"a.txt"}', "c0"), _usage_chunk()],
        [_content_chunk("done"), _usage_chunk()],
    ])
    _run(client)
    first_call_msgs = client.chat.completions.calls[0]["messages"]
    assert len(first_call_msgs) == 2  # system + user, without the later-appended assistant/tool
    assert all(m.get("role") != "tool" for m in first_call_msgs)


def test_new_rebuilds_system_prompt_at_session_boundary(tmp_path, monkeypatch):
    """/new rebuilds the prompt: after /detect changes config, new sessions use the new prompt; old session prefixes unchanged."""
    marker = {"v": "PROMPT-V1"}
    monkeypatch.setattr(agent, "_system_prompt", lambda *a, **k: marker["v"])
    logger = agent.SessionLogger(str(tmp_path), enabled=True)
    logger.start("PROMPT-V1")
    io = ReplIO(["/new", "/exit"])
    messages = [{"role": "system", "content": "PROMPT-V1"}]
    # after /detect (simulated): the prompt factory's return value changed
    marker["v"] = "PROMPT-V2-AFTER-DETECT"
    asyncio.run(agent.repl_loop(None, messages, logger, io, "PROMPT-V1"))
    # the new session file's system is the rebuilt V2
    import glob
    files = sorted(glob.glob(os.path.join(str(tmp_path), "sessions", "*.jsonl")))  # filenames carry nanosecond sequence, mtimes may tie
    assert files
    with open(files[-1], encoding="utf-8") as f:
        lines = [json.loads(x) for x in f if x.strip()]
    sys_msgs = [e["message"] for e in lines if e.get("type") == "message" and e["message"].get("role") == "system"]
    assert sys_msgs[0]["content"] == "PROMPT-V2-AFTER-DETECT"


# ---------- C1 state ownership: Session/Run ----------


def test_sessions_alternate_projects_no_contamination(tmp_path, monkeypatch):
    """Acceptance: two projects run alternately without changing cwd; relative writes land in their own roots, messages don't cross-pollute."""
    proj_a = tmp_path / "proj-a"
    proj_b = tmp_path / "proj-b"
    proj_a.mkdir()
    proj_b.mkdir()

    sess_a = agent.Session(root=str(proj_a))
    sess_b = agent.Session(root=str(proj_b))

    call = json.dumps({"path": "out.txt", "content": "hello"})
    client_a = FakeClient([
        [_tc_chunk(0, "write_file", call, "c0"), _usage_chunk()],
        [_content_chunk("done-a"), _usage_chunk()],
    ])
    client_b = FakeClient([
        [_tc_chunk(0, "write_file", call, "c0"), _usage_chunk()],
        [_content_chunk("done-b"), _usage_chunk()],
    ])

    asyncio.run(agent.run_turn(client_a, None, "write it", io=FakeIO(), session=sess_a))
    asyncio.run(agent.run_turn(client_b, None, "write it", io=FakeIO(), session=sess_b))
    asyncio.run(agent.run_turn(client_a.__class__([[_content_chunk("again"), _usage_chunk()]]),
                               None, "again", io=FakeIO(), session=sess_a))

    # each writes into its own root, not the process cwd (tmp cwd fixture)
    assert (proj_a / "out.txt").read_text() == "hello"
    assert (proj_b / "out.txt").read_text() == "hello"
    assert not (tmp_path / "out.txt").exists()
    # histories don't cross-pollute: the other project's messages never enter one's context
    assert all("done-b" not in str(m) for m in sess_a.messages)
    assert all("done-a" not in str(m) for m in sess_b.messages)
    assert sess_a.messages is not sess_b.messages


def test_bash_tool_runs_in_session_root(tmp_path):
    """bash working directory belongs to the session root, not the process cwd."""
    proj = tmp_path / "proj"
    proj.mkdir()
    sess = agent.Session(root=str(proj))
    client = FakeClient([
        [_tc_chunk(0, "bash", json.dumps({"command": "pwd"}), "c0"), _usage_chunk()],
        [_content_chunk("done"), _usage_chunk()],
    ])
    asyncio.run(agent.run_turn(client, None, "go", io=FakeIO(), session=sess))
    tool_msgs = [m for m in sess.messages if m["role"] == "tool"]
    assert str(proj) in tool_msgs[0]["content"]


def test_concurrent_run_same_root_rejected(tmp_path):
    """When the same root already has an active run, a second round is rejected outright — no queueing, no history mutation."""
    proj = tmp_path / "proj"
    proj.mkdir()
    sess = agent.Session(root=str(proj))

    async def scenario():
        io1, io2 = FakeIO(), FakeIO()
        started = asyncio.Event()

        class SlowStream:
            def __init__(self, items):
                self._items = items
            def __aiter__(self):
                return self
            async def __anext__(self):
                if not started.is_set():
                    started.set()
                await asyncio.sleep(0.05)
                if self._items:
                    return self._items.pop(0)
                raise StopAsyncIteration
            async def close(self):
                pass

        class SlowClient:
            class chat:
                class completions:
                    @staticmethod
                    async def create(**kwargs):
                        return SlowStream([_content_chunk("slow"), _usage_chunk()])
        client = type("C", (), {"chat": type("ch", (), {"completions": SlowClient.chat.completions})()})()
        client = SimpleNamespace(chat=SimpleNamespace(
            completions=SimpleNamespace(create=SlowClient.chat.completions.create)))

        t1 = asyncio.ensure_future(agent.run_turn(client, None, "first", io=io1, session=sess))
        await started.wait()
        n_before = len(sess.messages)
        await agent.run_turn(client, None, "second", io=io2, session=sess)
        assert any("a run is already active" in line for line in io2.lines)
        assert len(sess.messages) == n_before  # the second round injected no messages
        await t1

    asyncio.run(scenario())


def test_different_roots_run_concurrently(tmp_path):
    """Different projects can run in parallel: two roots' runs don't block each other."""
    proj_a = tmp_path / "pa"
    proj_b = tmp_path / "pb"
    proj_a.mkdir()
    proj_b.mkdir()
    sess_a = agent.Session(root=str(proj_a))
    sess_b = agent.Session(root=str(proj_b))

    async def scenario():
        client_a = FakeClient([[_content_chunk("a-done"), _usage_chunk()]])
        client_b = FakeClient([[_content_chunk("b-done"), _usage_chunk()]])
        await asyncio.gather(
            agent.run_turn(client_a, None, "go", io=FakeIO(), session=sess_a),
            agent.run_turn(client_b, None, "go", io=FakeIO(), session=sess_b),
        )

    asyncio.run(scenario())
    assert sess_a.messages[-1]["content"] == "a-done"
    assert sess_b.messages[-1]["content"] == "b-done"


def test_adhoc_run_turn_backward_compatible(tmp_path):
    """Legacy call style without session behaves unchanged: messages write back into the passed list, tools land in the process cwd."""
    call = json.dumps({"path": "legacy.txt", "content": "x"})
    client = FakeClient([
        [_tc_chunk(0, "write_file", call, "c0"), _usage_chunk()],
        [_content_chunk("done"), _usage_chunk()],
    ])
    messages = [{"role": "system", "content": "sys"}]
    asyncio.run(agent.run_turn(client, messages, "go", io=FakeIO()))
    assert (tmp_path / "legacy.txt").exists()  # process cwd (tmp cwd fixture)
    assert messages[-1]["content"] == "done"


def test_active_runs_registry_cleaned_after_turn(tmp_path):
    """Registry cleared after the run ends; the same root can run the next round sequentially."""
    sess = agent.Session(root=str(tmp_path))
    for _ in range(2):
        client = FakeClient([[_content_chunk("ok"), _usage_chunk()]])
        asyncio.run(agent.run_turn(client, None, "go", io=FakeIO(), session=sess))
    assert not agent._ACTIVE_RUNS
    assert sess.messages[-1]["content"] == "ok"


def test_session_model_and_budget_per_project(tmp_path):
    """Different sessions can use different models/budgets: the model field in requests belongs to its own session."""
    sess_a = agent.Session(root=str(tmp_path / "a"), model="model-aaa", ctx_budget=1000)
    sess_b = agent.Session(root=str(tmp_path / "b"), model="model-bbb", ctx_budget=2000)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    client_a = FakeClient([[_content_chunk("x"), _usage_chunk()]])
    client_b = FakeClient([[_content_chunk("x"), _usage_chunk()]])
    asyncio.run(agent.run_turn(client_a, None, "go", io=FakeIO(), session=sess_a))
    asyncio.run(agent.run_turn(client_b, None, "go", io=FakeIO(), session=sess_b))
    assert client_a.chat.completions.calls[0]["model"] == "model-aaa"
    assert client_b.chat.completions.calls[0]["model"] == "model-bbb"


def test_compact_notes_written_under_session_root(tmp_path):
    """compact snapshot NOTES.md lands in the session root, not straying into the process cwd or other projects."""
    proj = tmp_path / "proj"
    proj.mkdir()
    sess = agent.Session(root=str(proj))
    client = FakeClient([[_content_chunk("SNAPSHOT\nSNAPSHOT_COMPLETE"), _usage_chunk()]])
    asyncio.run(agent.run_turn(client, None, agent.COMPACT_PROMPT, io=FakeIO(), compact=True, session=sess))
    assert (proj / "NOTES.md").exists()
    assert "SNAPSHOT" in (proj / "NOTES.md").read_text()
    assert not (tmp_path / "NOTES.md").exists()


def test_subagent_depth_per_session_not_global():
    """Nesting-depth counting belongs to the session: two parallel sessions don't consume each other's quota."""
    s1 = agent.Session(root="/tmp/x1")
    s2 = agent.Session(root="/tmp/x2")
    s1.subagent_depth = 1  # s1 is already inside a sub-agent
    assert s2.subagent_depth == 0  # s2 unaffected


# ---------- -p/--print mode ----------


def test_print_io_routes_settled_messages(capsys):
    """PrintIO buffers deltas; settle routes final answer → stdout, narration → stderr, drop discards."""
    io = agent.PrintIO()
    io.write("banner")
    io.write("tool line", "tool")
    io.write("ctx line", "dim")
    io.write("warn text", "warn")
    io.write("err text", "err")
    io.delta("think", "reasoning")
    io.delta("checking foo...")
    io.settle_delta("stderr")   # round 1: narration followed by tool calls
    io.delta("final answer")
    io.settle_delta("stdout")   # round 2: the turn's answer
    io.delta("snapshot text")
    io.settle_delta("drop")     # compact snapshot: internal state, never output

    out, err = capsys.readouterr()
    assert out == "final answer"
    assert "checking foo..." in err
    assert "warn text" in err and "err text" in err
    assert "banner" not in err and "tool line" not in err and "ctx line" not in err
    assert "snapshot" not in out and "snapshot" not in err


def test_print_io_shutdown_flushes_pending_to_stderr(capsys):
    """Text still pending at teardown (abnormal death) is kept visible, never silently lost."""
    io = agent.PrintIO()
    io.delta("partial")
    io.shutdown()
    out, err = capsys.readouterr()
    assert out == "" and err == "partial"


def test_print_exit_code_mapping():
    assert agent._print_exit_code("completed") == 0
    assert agent._print_exit_code("interrupted") == 130
    for status in ("error", "runaway", "max_iters", "rejected"):
        assert agent._print_exit_code(status) == 1


def test_print_mode_intermediate_narration_goes_to_stderr(capsys, tmp_path):
    """With tools in the loop, stdout carries only the final answer; narration lands on stderr."""
    open("a.txt", "w").write("AAA")
    client = FakeClient([
        [_content_chunk("let me look..."), _tc_chunk(0, "read_file", '{"path":"a.txt"}', "c1"), _usage_chunk()],
        [_content_chunk("all done"), _usage_chunk()],
    ])
    messages = [{"role": "system", "content": "sys"}]
    logger = agent.SessionLogger(str(tmp_path), enabled=False)

    status = asyncio.run(agent._print_main(client, messages, logger, agent.PrintIO(), "go"))

    assert status == "completed"
    out, err = capsys.readouterr()
    assert out == "all done\n"
    assert "let me look..." in err
    assert "AAA" not in out and "AAA" not in err  # tool output isn't narration


def test_print_mode_subagent_output_never_reaches_stdout(capsys, tmp_path):
    """spawn_subagent streams through the shared PrintIO: its text is process material for the
    main agent → settles to stderr, so stdout keeps only the main agent's final answer."""
    client = FakeClient([
        [_tc_chunk(0, "spawn_subagent", '{"task": "dig"}', "c1"), _usage_chunk()],
        [_content_chunk("SUBAGENT FINDING"), _usage_chunk()],
        [_content_chunk("FINAL ANSWER"), _usage_chunk()],
    ])
    messages = [{"role": "system", "content": "sys"}]
    logger = agent.SessionLogger(str(tmp_path), enabled=False)

    status = asyncio.run(agent._print_main(client, messages, logger, agent.PrintIO(), "go"))

    assert status == "completed"
    out, err = capsys.readouterr()
    assert out == "FINAL ANSWER\n"
    assert "SUBAGENT FINDING" in err
    assert messages[-2]["content"] == "SUBAGENT FINDING"  # still returned as the tool result


def test_print_main_returns_completed_and_streams_only_content(capsys, tmp_path):
    """One -p turn returns the terminal status and stdout carries only assistant content."""
    client = FakeClient([[_reasoning_chunk("secret reasoning"), _content_chunk("answer"), _usage_chunk()]])
    messages = [{"role": "system", "content": "sys"}]
    logger = agent.SessionLogger(str(tmp_path), enabled=False)

    status = asyncio.run(agent._print_main(client, messages, logger, agent.PrintIO(), "go"))

    assert status == "completed"
    out, err = capsys.readouterr()
    assert out == "answer\n"
    assert "secret reasoning" not in out
    assert err == ""


def test_run_turn_returns_terminal_status():
    client = FakeClient([[_content_chunk("ok"), _usage_chunk()]])
    messages = [{"role": "system", "content": "sys"}]
    status = asyncio.run(agent.run_turn(client, messages, "go", io=FakeIO()))
    assert status == "completed"


def test_run_turn_returns_rejected_when_run_active():
    """A second run on the same root is refused before any Run exists; history untouched."""
    sess = agent.Session()
    agent._ACTIVE_RUNS[sess.root] = 1
    try:
        client = FakeClient([[_content_chunk("ok"), _usage_chunk()]])
        messages = [{"role": "system", "content": "sys"}]
        status = asyncio.run(agent.run_turn(client, messages, "go", session=sess, io=FakeIO()))
        assert status == "rejected"
        assert len(messages) == 1
    finally:
        agent._ACTIVE_RUNS.pop(sess.root, None)


def test_run_turn_returns_error_and_printio_keeps_stdout_clean(capsys):
    """API failure: run_turn returns "error"; PrintIO carries the error on stderr, stdout stays empty."""
    import httpx

    class _ErrCompletions:
        async def create(self, **_kw):
            raise agent.APIError("boom", request=httpx.Request("POST", "http://x"), body=None)

    client = SimpleNamespace(chat=SimpleNamespace(completions=_ErrCompletions()))
    status = asyncio.run(agent.run_turn(client, [{"role": "system", "content": "sys"}], "go", io=agent.PrintIO()))
    assert status == "error"
    out, err = capsys.readouterr()
    assert out == ""
    assert "boom" in err


def test_run_turn_returns_interrupted_when_stream_cancelled():
    """Cancellation raised out of the stream: run_turn records and returns "interrupted"."""

    class _CancelStream:
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise asyncio.CancelledError

        async def close(self):
            pass

    async def _create(**_kw):
        return _CancelStream()

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create)))
    status = asyncio.run(agent.run_turn(client, [{"role": "system", "content": "sys"}], "go", io=FakeIO()))
    assert status == "interrupted"


def test_run_turn_returns_max_iters(monkeypatch):
    """Loop exhausting MAX_ITERS on a tool-calling model: terminal status is "max_iters"."""
    monkeypatch.setattr(agent, "MAX_ITERS", 1)
    client = FakeClient([[_tc_chunk(0, "read_file", '{"path":"a.txt"}', "c0"), _usage_chunk()]])
    status = asyncio.run(agent.run_turn(client, [{"role": "system", "content": "sys"}], "go", io=FakeIO()))
    assert status == "max_iters"


def test_parse_cli_options_separator_and_errors():
    cli = agent._parse_cli(["-p", "fix the bug"])
    assert cli["print_mode"] and cli["args"] == ["fix the bug"] and not cli["web"]
    cli = agent._parse_cli(["--dir", "/tmp", "--print", "hi"])
    assert cli["dir_arg"] == "/tmp" and cli["print_mode"] and cli["args"] == ["hi"]
    cli = agent._parse_cli(["--resume", "s.jsonl", "task"])
    assert cli["resume"] == "s.jsonl" and cli["args"] == ["task"]
    cli = agent._parse_cli(["--", "--web", "-p"])  # after -- everything is prompt text
    assert not cli["web"] and not cli["print_mode"] and cli["args"] == ["--web", "-p"]
    cli = agent._parse_cli(["--web"])
    assert cli["web"]
    with pytest.raises(SystemExit):  # --web and -p are mutually exclusive
        agent._parse_cli(["--web", "-p", "x"])
    with pytest.raises(SystemExit):  # unknown flag
        agent._parse_cli(["--bogus"])
    with pytest.raises(SystemExit):  # --resume without a value
        agent._parse_cli(["--resume"])
