"""run_turn 集成测试：fake streaming client，不碰 GPU/网络。"""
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
    """模拟 openai AsyncStream:async for 迭代 + close()。"""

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
        self.calls = []  # 记录每次 create 的 kwargs(messages 当时深拷贝,后续追加不污染断言)

    async def create(self, **kw):
        import copy
        self.calls.append(copy.deepcopy(kw))
        return _AsyncStream(self._responses.pop(0))


class FakeClient:
    """按序返回预设的 chunk 列表；每个元素是一轮响应的 async chunk 迭代器。"""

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
        # sub-agent 自己的响应（同一个 fake client）
        [_content_chunk("sub result: 2 files"), _usage_chunk()],
        # 主 agent 最终回复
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
    # 第一轮: 一个工具调用 + usage 60 >= 100*0.5 → 工具执行后压力检查触发 compact
    # 第二轮: 模型返回状态摘要文本 → agent.py 写入 NOTES.md → 停止
    open("f.txt", "w").write("x")
    client = FakeClient([
        [_tc_chunk(0, "read_file", '{"path": "f.txt"}', "c0"), _usage_chunk(prompt=60)],
        [_content_chunk("SNAPSHOT: task=x, next=y\nSNAPSHOT_COMPLETE"), _usage_chunk()],
    ])
    messages = _run(client)
    assert os.path.isfile("NOTES.md")
    assert "SNAPSHOT" in open("NOTES.md").read()
    # compact 指令以 user 消息注入
    assert any(m.get("role") == "user" and "state snapshot" in str(m.get("content", ""))
               for m in messages)


def test_manual_compact_omits_tools():
    """compact 迭代不传 tools:模型只能回纯文本,服务端不会再解析巨型 tool-call JSON。"""
    client = FakeClient([[_content_chunk("SNAPSHOT\nSNAPSHOT_COMPLETE"), _usage_chunk()]])
    messages = [{"role": "system", "content": "sys"}]
    asyncio.run(agent.run_turn(client, messages, agent.COMPACT_PROMPT, compact=True))
    assert "tools" not in client.chat.completions.calls[0]
    assert "SNAPSHOT" in open("NOTES.md").read()


def test_compact_empty_reply_retries():
    """compact 拿到空回复时催促重试,而不是直接失败。"""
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
    """缺少 finish_reason 的旧后端:流干净结束且有完成标记时仍接受。"""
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
    """断流/API 错误不发布快照;重试预算耗尽后上一版仍保留。"""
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
    """API 错误:伪 Error 消息不进 session,_STATUS 不被清零。"""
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


# ---------- IO:插话注入与取消 ----------


class FakeIO(agent.IO):
    """收集输出、按批次预置插话队列的测试 IO。

    steers 是"每次 take_steers 调用返回的一批"的列表,
    用来模拟插话在 turn 中途才到达的时序。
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
        self._steers.append([text])  # 一个元素 = 一次 take_steers 返回的一批


def test_steer_injected_at_iteration_boundary():
    """运行中排队的插话在下一迭代边界注入为 user 消息。"""
    open("a.txt", "w").write("AAA")
    io = FakeIO(steers=[[], ["顺便看下 b.txt"]])  # 第一轮无插话,工具跑完后到达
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
    """收尾插话:模型交回控制权时队列非空 → 不交回,注入后当场继续回答。

    回归:此前尾巴插话会泄漏到下一次 run(实测延迟 3 小时才"凭空重发")。"""
    class _TailCompletions(_FakeCompletions):
        """第 1 次 create 结束时模拟用户在收尾流式期间发插话(run 仍在跑)。"""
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
    assert io.pending_steers() == 0  # 队列清空:两次运行之间恒空


def test_steer_drained_at_run_end():
    """兜底:插话在最后一次队列检查后到达(如中断窗口)→ run 结束时落账为正式 user 消息,不丢失。"""
    class _CancelCompletions(_FakeCompletions):
        def __init__(self, responses, io):
            super().__init__(responses)
            self._io = io

        async def create(self, **kw):
            self._io.add_steer("先别动了")  # 插话在本次调用期间到达
            raise asyncio.CancelledError  # 随即 run 被取消:边界注入来不及,只能靠收尾兜底

    io = FakeIO()
    client = SimpleNamespace(chat=SimpleNamespace(completions=_CancelCompletions([
        [_content_chunk("never")],
    ], io)))
    messages = [{"role": "system", "content": "sys"}]
    asyncio.run(agent.run_turn(client, messages, "go", io=io))
    assert messages[-1]["content"] == "先别动了"  # 落账可见,并入下次回答
    assert io.pending_steers() == 0


def test_cancel_between_tool_calls(monkeypatch):
    """串行 tool call 之间取消任务:剩余调用补 interrupted,协议不破。"""
    io = FakeIO()

    async def _scenario():
        inner = asyncio.create_task(agent._run_tool_calls(None, tcs, Counter(), results.append, io))
        calls = 0

        async def dispatch_then_cancel(c, n, a, _io=None, session=None):
            nonlocal calls
            calls += 1
            if calls == 1:
                inner.cancel()  # 第一个完成后挂起取消,第二个 await 点落地
            else:
                await asyncio.sleep(0)  # 模拟真实 dispatch 必有 await 点
            return "r"

        monkeypatch.setattr(agent, "_dispatch_tool", dispatch_then_cancel)
        return await inner

    # 第二个调用含写 → 整批走串行路径,时序确定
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
    """流式途中取消任务:半截消息不落库,turn 结束。"""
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
                        await asyncio.sleep(0)  # 让 pending cancel 在此 await 点落地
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
    assert roles == ["system", "user"]  # 半截 assistant 消息被丢弃,协议不破


# ---------- B2 工具协议:参数校验、独立回执、重复写入拦截 ----------


def test_bash_empty_object_args_gets_error_receipt():
    """bash {} 不应崩掉整轮:每个调用有独立错误回执,turn 继续。"""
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
    """read_file 参数为 []:合法 JSON 但不是 object,摘要阶段不得抛 AttributeError。"""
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
    """第一个 write_file 成功、第二个 bash {} 参数错:两个回执都必须存在,
    下一请求协议完整;写操作只发生一次。"""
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
    """agent 层工具(load_skill)缺 required 参数也要有回执,不抛 KeyError。"""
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
    """工具内部意外异常(非取消)转为 Error 回执;整轮不崩,后续请求协议完整。"""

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
    """同一 write_file 调用重复到上限时,第 N 次在执行前拦截:
    副作用次数 = REPEAT_LIMIT - 1,而不是先写再停。"""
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
    assert len(writes) == 2  # 第三次在执行前拦截
    tool_msgs = [m for m in messages if m["role"] == "tool"]
    assert len(tool_msgs) == 3
    assert "repeated" in tool_msgs[2]["content"]
    assert messages[-1]["role"] == "tool"  # runaway 交回控制权,不再有最终文本


def test_repeat_read_still_executes_before_limit(monkeypatch):
    """只读重复:前两次照跑,第三次拦截。"""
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


# ---------- B2 恢复:缺失回执标记未知,不自动重放 ----------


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
    """进程在回执前退出:整批悬空,全部补未知标记。"""
    msgs = [
        {"role": "assistant", "content": None, "tool_calls": [_tc("c0"), _tc("c1")]},
    ]
    n = agent._repair_missing_receipts(msgs)
    assert n == 2
    assert [m["tool_call_id"] for m in msgs[1:]] == ["c0", "c1"]
    assert all("unknown" in m["content"] for m in msgs[1:])


def test_resume_marks_unknown_tool_results(tmp_path):
    """/resume 恢复缺回执的日志:用户可见警告,内存协议补齐。"""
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


# ---------- B2 发送视图修正坏参数,不改历史对象 ----------


def test_broken_history_tool_args_fixed_in_send_view_only():
    """坏 arguments 在发送视图修成 {};内存历史保留原样,日志对象不被改写。"""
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
    # 内存历史未被改写
    assert messages[1]["tool_calls"][0]["function"]["arguments"] == broken
    # 发给服务端的视图已修正
    sent = client.chat.completions.calls[0]["messages"]
    assert sent[1]["tool_calls"][0]["function"]["arguments"] == "{}"
    # 无副作用时视图就是原列表(零拷贝)
    clean = [{"role": "system", "content": "sys"}]
    assert agent._fixed_history_view(clean, agent.IO()) is clean


# ---------- B2 日志写失败可见 ----------


def test_logger_write_failure_is_visible(tmp_path):
    logger = agent.SessionLogger(str(tmp_path), enabled=True)
    logger.start("sys")
    logger.path = str(tmp_path / "gone" / "session-x.jsonl")  # 目录不存在,append 必失败
    io = FakeIO()
    client = FakeClient([[_content_chunk("hi"), _usage_chunk()]])
    messages = [{"role": "system", "content": "sys"}]
    asyncio.run(agent.run_turn(client, messages, "go", logger=logger, io=io))
    assert any("not persisted" in line for line in io.lines)
    assert messages[-1]["content"] == "hi"  # 日志失败不影响对话本身


# ---------- B3 整批预算与发请求前估算 ----------


def test_batch_budget_shrinks_large_parallel_results(monkeypatch):
    """并行多个大结果:整批硬预算,最长结果缩短且全文落盘可取。"""
    monkeypatch.setattr(agent, "TOOL_BATCH_MAX_CHARS", 4000)
    big_a = "\n".join(f"aaaa{i:04d}" + "A" * 90 for i in range(100))  # ~10k 多行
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
    # 全文可从 overflow 取回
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
    """服务器不回 usage:状态行显示估算值,不是 0。"""
    io = FakeIO()
    client = FakeClient([[_content_chunk("hi")]])  # 无 usage chunk
    messages = [{"role": "system", "content": "sys"}]
    asyncio.run(agent.run_turn(client, messages, "go", io=io))
    ctx_lines = [line for line in io.lines if "ctx:" in line]
    assert ctx_lines
    assert "est" in ctx_lines[0]
    assert "in 0 " not in ctx_lines[0]


def test_pressure_uses_estimate_when_usage_missing(monkeypatch):
    """无 usage 且历史已超窗:压力判断用估算触发 compact,不是盲目继续。"""
    monkeypatch.setattr(agent, "CTX_BUDGET", 200)
    monkeypatch.setattr(agent, "PRESSURE_RATIO", 0.5)
    monkeypatch.setattr(agent, "AUTO_COMPACT", True)
    big_content = "\n".join(f"line{i} " + "x" * 40 for i in range(200))  # ~10k 字符,估算远超 200*0.5
    open("big.txt", "w").write(big_content)
    client = FakeClient([
        [_tc_chunk(0, "read_file", '{"path":"big.txt","limit":400}', "c0")],  # 无 usage
        [_content_chunk("SNAPSHOT\nSNAPSHOT_COMPLETE"), _usage_chunk(prompt=150)],
    ])
    messages = [{"role": "system", "content": "sys"}]
    io = FakeIO()
    asyncio.run(agent.run_turn(client, messages, "go", io=io))
    assert any("context pressure" in line or "compact" in line for line in io.lines)
    assert os.path.isfile("NOTES.md")


# ---------- B5 CLI 回归 ----------


def test_steer_with_image_builds_multimodal_message(monkeypatch):
    """插话和普通输入走同一消息构建:带图插话组装为多模态 content parts。"""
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
    # C3:内存/日志持 image_ref 稳定引用;发送视图在 _fixed_history_view 展开为 data URL
    assert "image_ref" in kinds
    # 发给模型的请求里是展开后的 image_url
    last_call = client.chat.completions.calls[-1]
    sent = [p for m in last_call["messages"] if isinstance(m.get("content"), list)
            for p in m["content"] if p.get("type") == "image_url"]
    assert sent and sent[0]["image_url"]["url"].startswith("data:image/")


def test_make_terminal_io_non_tty_avoids_prompt_session(monkeypatch):
    """非 TTY(管道/重定向)不创建 PromptSession:输入输出共用交互能力判断。"""
    if not agent._PROMPT_TOOLKIT:
        pytest.skip("prompt_toolkit 未安装")
    monkeypatch.setattr(agent.sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(agent.sys.stdout, "isatty", lambda: False)
    io = agent._make_terminal_io()
    assert io._prompt_async is None


def test_agent_imports_without_prompt_toolkit():
    """无 prompt_toolkit 环境:import agent 不得 NameError。"""
    import subprocess
    code = (
        "import sys\n"
        "sys.modules['prompt_toolkit'] = None  # None 条目使 import 直接 ImportError\n"
        "import agent\n"
        "print('import-ok')\n"
    )
    repo = os.path.dirname(os.path.abspath(agent.__file__))
    proc = subprocess.run(["python3", "-c", code], capture_output=True, text=True, cwd=repo)
    assert "import-ok" in proc.stdout, proc.stderr[-500:]


def test_fake_client_records_deepcopy_of_messages():
    """假上游记录的是请求当时的深拷贝:后续历史追加不污染第一次请求的快照。"""
    open("a.txt", "w").write("AAA")
    client = FakeClient([
        [_tc_chunk(0, "read_file", '{"path":"a.txt"}', "c0"), _usage_chunk()],
        [_content_chunk("done"), _usage_chunk()],
    ])
    _run(client)
    first_call_msgs = client.chat.completions.calls[0]["messages"]
    assert len(first_call_msgs) == 2  # system + user,不含后来追加的 assistant/tool
    assert all(m.get("role") != "tool" for m in first_call_msgs)


def test_new_rebuilds_system_prompt_at_session_boundary(tmp_path, monkeypatch):
    """/new 重建提示:/detect 改配置后,新会话用新提示;旧会话前缀不变。"""
    marker = {"v": "PROMPT-V1"}
    monkeypatch.setattr(agent, "_system_prompt", lambda *a, **k: marker["v"])
    logger = agent.SessionLogger(str(tmp_path), enabled=True)
    logger.start("PROMPT-V1")
    io = ReplIO(["/new", "/exit"])
    messages = [{"role": "system", "content": "PROMPT-V1"}]
    # /detect 之后(模拟):prompt 工厂返回值变了
    marker["v"] = "PROMPT-V2-AFTER-DETECT"
    asyncio.run(agent.repl_loop(None, messages, logger, io, "PROMPT-V1"))
    # 新 session 文件的 system 是重建后的 V2
    import glob
    files = sorted(glob.glob(os.path.join(str(tmp_path), "sessions", "*.jsonl")))  # 文件名含纳秒序号,mtime 可能相同
    assert files
    with open(files[-1], encoding="utf-8") as f:
        lines = [json.loads(x) for x in f if x.strip()]
    sys_msgs = [e["message"] for e in lines if e.get("type") == "message" and e["message"].get("role") == "system"]
    assert sys_msgs[0]["content"] == "PROMPT-V2-AFTER-DETECT"


# ---------- C1 状态归属:Session/Run ----------


def test_sessions_alternate_projects_no_contamination(tmp_path, monkeypatch):
    """验收:两个项目交替运行,不切 cwd;相对路径写入各自 root,消息互不污染。"""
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

    # 各自写到自己的 root,不落在进程 cwd(tmp cwd  fixture)
    assert (proj_a / "out.txt").read_text() == "hello"
    assert (proj_b / "out.txt").read_text() == "hello"
    assert not (tmp_path / "out.txt").exists()
    # 历史互不污染:对方项目的消息不进自己的上下文
    assert all("done-b" not in str(m) for m in sess_a.messages)
    assert all("done-a" not in str(m) for m in sess_b.messages)
    assert sess_a.messages is not sess_b.messages


def test_bash_tool_runs_in_session_root(tmp_path):
    """bash 的工作目录归属 session root,不是进程 cwd。"""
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
    """同一 root 已有活跃 run 时,第二轮直接拒绝、不排队、不动历史。"""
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
        assert len(sess.messages) == n_before  # 第二轮没注入任何消息
        await t1

    asyncio.run(scenario())


def test_different_roots_run_concurrently(tmp_path):
    """不同项目可以并行:两个 root 的 run 互不阻塞。"""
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
    """不传 session 的旧调用方式行为不变:消息写回传入列表,工具落在进程 cwd。"""
    call = json.dumps({"path": "legacy.txt", "content": "x"})
    client = FakeClient([
        [_tc_chunk(0, "write_file", call, "c0"), _usage_chunk()],
        [_content_chunk("done"), _usage_chunk()],
    ])
    messages = [{"role": "system", "content": "sys"}]
    asyncio.run(agent.run_turn(client, messages, "go", io=FakeIO()))
    assert (tmp_path / "legacy.txt").exists()  # 进程 cwd(tmp cwd fixture)
    assert messages[-1]["content"] == "done"


def test_active_runs_registry_cleaned_after_turn(tmp_path):
    """run 结束后注册表清空,同 root 可以顺序跑下一轮。"""
    sess = agent.Session(root=str(tmp_path))
    for _ in range(2):
        client = FakeClient([[_content_chunk("ok"), _usage_chunk()]])
        asyncio.run(agent.run_turn(client, None, "go", io=FakeIO(), session=sess))
    assert not agent._ACTIVE_RUNS
    assert sess.messages[-1]["content"] == "ok"


def test_session_model_and_budget_per_project(tmp_path):
    """不同 session 可用不同模型/预算:请求里的 model 字段归属各自 session。"""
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
    """compact 快照 NOTES.md 落在 session root,不串到进程 cwd 或其他项目。"""
    proj = tmp_path / "proj"
    proj.mkdir()
    sess = agent.Session(root=str(proj))
    client = FakeClient([[_content_chunk("SNAPSHOT\nSNAPSHOT_COMPLETE"), _usage_chunk()]])
    asyncio.run(agent.run_turn(client, None, agent.COMPACT_PROMPT, io=FakeIO(), compact=True, session=sess))
    assert (proj / "NOTES.md").exists()
    assert "SNAPSHOT" in (proj / "NOTES.md").read_text()
    assert not (tmp_path / "NOTES.md").exists()


def test_subagent_depth_per_session_not_global():
    """嵌套深度计数归属 session:两个并行 session 互不占用对方额度。"""
    s1 = agent.Session(root="/tmp/x1")
    s2 = agent.Session(root="/tmp/x2")
    s1.subagent_depth = 1  # s1 已在子代理内
    assert s2.subagent_depth == 0  # s2 不受影响
