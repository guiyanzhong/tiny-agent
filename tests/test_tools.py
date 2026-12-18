"""tools.py 纯函数测试：文件工具、bash、截断、图片路径、dispatch、tools spec。"""
import asyncio
import io
import json
import os
import time
import xml.etree.ElementTree as ET
import zipfile

import pytest

import tools


def _bash_sync(command: str) -> str:
    """同步上下文里跑 async run_bash(测试/外部同步调用方用)。"""
    return asyncio.run(tools.run_bash(command))


@pytest.fixture(autouse=True)
def _tmp_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


# ---------- read/write/edit ----------


def test_write_and_read_file():
    tools._write_file("a/b/x.txt", "hello")
    assert open("a/b/x.txt").read() == "hello"
    out = tools._read_file("a/b/x.txt")
    assert "hello" in out and "1\thello" in out


def test_read_file_paging_and_line_numbers():
    content = "\n".join(f"line{i}" for i in range(1, 101))
    tools._write_file("big.txt", content)
    out = tools._read_file("big.txt", offset=51, limit=10)
    assert " 51\tline51" in out
    assert " 60\tline60" in out
    assert "line61" not in out
    assert "file has 100 lines; continue with offset=61" in out


def test_read_file_missing():
    assert tools._read_file("nope.txt").startswith("Error:")


def test_read_file_long_line_truncated():
    tools._write_file("long.txt", "x" * (tools.READ_MAX_LINE_CHARS + 50))
    out = tools._read_file("long.txt")
    assert "[truncated]" in out


def test_edit_file_unique_replace():
    tools._write_file("e.txt", "foo bar foo")
    assert tools._edit_file("e.txt", "foo bar", "baz") == "Edited e.txt"
    assert open("e.txt").read() == "baz foo"


def test_edit_file_not_found_and_ambiguous():
    tools._write_file("e.txt", "foo foo")
    assert "not found" in tools._edit_file("e.txt", "zzz", "y")
    assert "appears 2 times" in tools._edit_file("e.txt", "foo", "y")


def test_write_file_rejects_none_before_touching_existing_file():
    with open("atomic.txt", "wb") as f:
        f.write(b"original-bytes")
    out = tools._write_file("atomic.txt", None)
    assert out.startswith("Error:")
    assert open("atomic.txt", "rb").read() == b"original-bytes"


def test_atomic_write_failure_preserves_original_and_cleans_temp(monkeypatch):
    with open("atomic.txt", "wb") as f:
        f.write(b"original-bytes")

    real_write = os.write

    def fail_write(fd, data):
        if bytes(data) == b"new":
            raise OSError("simulated write failure")
        return real_write(fd, data)

    monkeypatch.setattr(os, "write", fail_write)
    out = tools._write_file("atomic.txt", "new")
    assert out.startswith("Error:")
    assert open("atomic.txt", "rb").read() == b"original-bytes"
    assert not [p for p in os.listdir() if p.startswith(".atomic.txt.")]


def test_atomic_replace_failure_preserves_original_and_cleans_temp(monkeypatch):
    with open("atomic.txt", "wb") as f:
        f.write(b"original-bytes")

    real_replace = os.replace

    def fail_replace(src, dst):
        if dst == "atomic.txt":
            raise OSError("simulated replace failure")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_replace)
    out = tools._write_file("atomic.txt", "new")
    assert out.startswith("Error:")
    assert open("atomic.txt", "rb").read() == b"original-bytes"
    assert not [p for p in os.listdir() if p.startswith(".atomic.txt.")]


def test_atomic_edit_preserves_mode_and_untouched_crlf_bytes():
    with open("atomic.txt", "wb") as f:
        f.write(b"foo\r\nbar")
    os.chmod("atomic.txt", 0o640)
    assert tools._edit_file("atomic.txt", "foo", "baz") == "Edited atomic.txt"
    assert open("atomic.txt", "rb").read() == b"baz\r\nbar"
    assert os.stat("atomic.txt").st_mode & 0o777 == 0o640
    assert not [p for p in os.listdir() if p.startswith(".atomic.txt.")]


def test_write_file_replaces_symlink_instead_of_writing_target():
    with open("target.txt", "wb") as f:
        f.write(b"target")
    try:
        os.symlink("target.txt", "link.txt")
    except OSError as e:
        pytest.skip(f"symlink unavailable: {e}")
    assert tools._write_file("link.txt", "new") == "Wrote 3 chars to link.txt"
    assert not os.path.islink("link.txt")
    assert open("link.txt", "rb").read() == b"new"
    assert open("target.txt", "rb").read() == b"target"


# ---------- bash ----------


def test_bash_echo_and_exit_code():
    assert _bash_sync("echo hi") == "hi"
    out = _bash_sync("echo oops >&2; exit 3")
    assert "oops" in out and "[exit code: 3]" in out


def test_bash_stdin_closed_no_hang():
    """stdin=DEVNULL:需要交互输入的命令立即返回,不静默挂死。"""
    assert _bash_sync("cat") == "(no output)"  # 若无 DEVNULL,cat 会一直等输入


def test_bash_timeout(monkeypatch):
    monkeypatch.setattr(tools, "BASH_TIMEOUT", 1)
    assert "timed out" in _bash_sync("sleep 5")


def test_bash_cancel_kills_process():
    """task.cancel() → 运行中的 bash 被杀,CancelledError 向上传播。"""
    async def go():
        task = asyncio.create_task(tools.run_bash("sleep 30"))
        await asyncio.sleep(0.2)
        t0 = time.monotonic()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert time.monotonic() - t0 < 5  # 没有傻等 30s

    asyncio.run(go())


def test_bash_timeout_stops_process_tree_and_preserves_partial_output():
    command = "echo ready; bash -c 'sleep 0.8; echo late > late.txt' & sleep 5"
    t0 = time.monotonic()
    out = asyncio.run(tools.run_shell_collect(command, 0.2))
    dt = time.monotonic() - t0
    text, _rc, status = out
    assert status == "timeout"
    assert "ready" in text
    assert dt < 1.5
    time.sleep(0.9)
    assert not os.path.exists("late.txt")


def test_bash_timeout_result_includes_partial_output(monkeypatch):
    monkeypatch.setattr(tools, "BASH_TIMEOUT", 0.2)
    command = "echo ready; bash -c 'sleep 0.8; echo late > late2.txt' & sleep 5"
    t0 = time.monotonic()
    out = _bash_sync(command)
    assert "ready" in out
    assert "timed out" in out
    assert time.monotonic() - t0 < 1.5


def test_bash_cancel_stops_process_tree_without_late_write():
    async def go():
        command = "bash -c 'sleep 0.8; echo late > cancel-late.txt' & sleep 30"
        task = asyncio.create_task(tools.run_shell_collect(command, 30))
        await asyncio.sleep(0.2)
        t0 = time.monotonic()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert time.monotonic() - t0 < 1.5

    asyncio.run(go())
    time.sleep(0.9)
    assert not os.path.exists("cancel-late.txt")


def test_truncate_bash_overflow(tmp_path):
    big = "\n".join(f"l{i}" for i in range(5000))
    out = tools.cap_output(big, tools.BASH_MAX_CHARS, "bash")
    assert "output truncated" in out
    assert "l0" in out and "l4999" in out  # head + tail 保留
    assert len(out) <= tools.BASH_MAX_CHARS
    saved = [f for f in os.listdir(tools.OVERFLOW_DIR) if f.startswith("bash-")]
    assert len(saved) == 1
    assert open(os.path.join(tools.OVERFLOW_DIR, saved[0])).read() == big


def test_cleanup_outputs(tmp_path):
    import time as _t
    os.makedirs(tools.OVERFLOW_DIR)
    new_f = os.path.join(tools.OVERFLOW_DIR, "web-new.txt")
    old_f = os.path.join(tools.OVERFLOW_DIR, "bash-old.txt")
    open(new_f, "w").write("x")
    open(old_f, "w").write("x")
    os.utime(old_f, (_t.time() - 30 * 86400, _t.time() - 30 * 86400))
    assert tools.cleanup_outputs(keep_days=7) == 1
    assert os.path.isfile(new_f) and not os.path.isfile(old_f)
    assert tools.cleanup_outputs(keep_days=0) == 0  # 0 = 不清理


def test_truncate_bash_parallel_unique_filenames():
    big = "x\n" * 5000
    tools.cap_output(big, tools.BASH_MAX_CHARS, "bash")
    tools.cap_output(big, tools.BASH_MAX_CHARS, "bash")  # 同一毫秒内两次调用不能撞名
    saved = [f for f in os.listdir(tools.OVERFLOW_DIR) if f.startswith("bash-")]
    assert len(saved) == 2


# ---------- image paths / tools spec ----------


def test_extract_image_paths(tmp_path):
    img = tmp_path / "shot.png"
    img.write_bytes(b"\x89PNG")  # 只需存在,不验内容
    found = tools.extract_image_paths(f"看图 {img} 和 ./missing.png")
    assert (str(img), str(img)) in found
    assert all("missing" not in p for _, p in found)


def test_make_tools_spec_modes():
    spec = tools.make_tools_spec(multimodal=True)
    vi = next(t for t in spec if t["function"]["name"] == "view_image")
    assert "question" not in vi["function"]["parameters"]["properties"]

    spec = tools.make_tools_spec(multimodal=False)
    assert all(t["function"]["name"] != "view_image" for t in spec)


def test_make_tools_spec_web_gate():
    off = tools.make_tools_spec(multimodal=False)
    assert all(t["function"]["name"] not in ("web_search", "web_fetch") for t in off)
    on = tools.make_tools_spec(multimodal=False, web=True)
    names = {t["function"]["name"] for t in on}
    assert {"web_search", "web_fetch"} <= names


def test_web_search_requires_key(monkeypatch):
    monkeypatch.setattr(tools, "_TAVILY_API_KEY", None)
    assert "TAVILY_API_KEY" in tools._web_search("test query")


def test_web_fetch_scheme_check():
    assert "must start with" in tools._web_fetch("file:///etc/passwd")
    assert "must start with" in tools._web_fetch("ftp://x")


def test_extract_readable_text():
    html = ("<html><head><title>T &amp; X</title><style>x{}</style></head>"
            "<body><script>evil()</script><nav>menu</nav><p>Hello <b>world</b> &amp; all</p></body></html>")
    title, text = tools._extract_readable_text(html)
    assert title == "T & X"
    assert "Hello world & all" in text
    assert "evil" not in text and "menu" not in text


def test_web_fetch_large_page_overflow(tmp_path, monkeypatch):
    """大页面:先全量抽取再截断,完整文本落盘可翻页——不丢后半截。"""
    import io
    import urllib.request

    # 构造 ~100KB HTML,关键值放在末尾(旧实现只读 24KB 会丢)
    body = "<p>filler content </p>" * 5000 + "<p>sha256: deadbeefcafe</p>"
    raw = ("<html><head><title>Big</title></head><body>" + body + "</body></html>").encode()

    class FakeResp:
        status = 200
        headers = type("H", (), {"get_content_type": lambda s: "text/html",
                                 "get_content_charset": lambda s: "utf-8"})()
        def read(self, _n=-1): return raw
        def __enter__(self): return self
        def __exit__(self, *a): return False

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=30: FakeResp())
    out = tools._web_fetch("https://x.test/big")
    assert "full text saved to" in out          # 截断且给落盘路径
    assert "<img" not in out and "<p>" not in out  # 抽取干净,无残留 tag
    saved = [f for f in os.listdir(tools.OVERFLOW_DIR) if f.startswith("web-")]
    assert len(saved) == 1
    full = open(os.path.join(tools.OVERFLOW_DIR, saved[0])).read()
    assert "deadbeefcafe" in full               # 页尾精确值仍在落盘文本里


def test_run_tool_dispatch_errors():
    assert "unknown tool" in tools.run_tool("nope", {})
    assert "missing required argument" in tools.run_tool("read_file", {})




def test_cap_output_single_long_line_within_budget():
    """2 万字符单行:截断结果不超过配置上限,首尾不重叠,原文可完整取回。"""
    before = set(os.listdir(tools.OVERFLOW_DIR)) if os.path.isdir(tools.OVERFLOW_DIR) else set()
    big = "x" * 20_000  # 单行
    out = tools.cap_output(big, tools.BASH_MAX_CHARS, "bash")
    assert len(out) <= tools.BASH_MAX_CHARS
    # 首尾不重叠:20k 的 'x' 不可区分,用唯一标记测
    marked = "HEAD" + "m" * 19_992 + "TAIL"
    out2 = tools.cap_output(marked, tools.BASH_MAX_CHARS, "bash")
    assert len(out2) <= tools.BASH_MAX_CHARS
    assert "HEAD" in out2 and "TAIL" in out2
    assert out2.count("m" * 5000) <= 1  # 中段只出现一次:没有重复
    new_files = [f for f in set(os.listdir(tools.OVERFLOW_DIR)) - before]
    assert new_files
    contents = [open(os.path.join(tools.OVERFLOW_DIR, f)).read() for f in new_files]
    assert marked in contents  # 文件名序列号不零填充,不能按字典序取最后一个


def test_cap_output_short_text_unchanged():
    assert tools.cap_output("small", tools.BASH_MAX_CHARS, "bash") == "small"


def test_cap_output_notice_and_path_count_toward_budget():
    """提示与路径也计入硬预算:无论路径多长,结果都不超限。"""
    big = "y" * 50_000
    out = tools.cap_output(big, tools.BASH_MAX_CHARS, "bash")
    assert len(out) <= tools.BASH_MAX_CHARS
    assert "full output saved to" in out


def test_run_bash_streaming_memory_bounded():
    """大输出流式落盘:峰值内存与输出体积脱钩,结果在硬预算内,原文完整。"""
    import tracemalloc

    async def go(n):
        return await tools.run_bash(f"python3 -c \"print('z' * {n}, end='')\"")

    before = set(os.listdir(tools.OVERFLOW_DIR)) if os.path.isdir(tools.OVERFLOW_DIR) else set()
    peaks = {}
    for n in (500_000, 5_000_000):
        tracemalloc.start()
        out = asyncio.run(go(n))
        _cur, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peaks[n] = peak
    assert len(out) <= tools.BASH_MAX_CHARS + 100  # 结果严格有界(含后缀小余量)
    # 输出放大 10 倍,峰值不涨:有界(常量是 asyncio 管道开销,与体积脱钩)
    assert peaks[5_000_000] < 1_000_000
    assert peaks[5_000_000] < peaks[500_000] * 2
    saved = sorted(f for f in set(os.listdir(tools.OVERFLOW_DIR)) - before if f.startswith("bash-"))
    assert saved
    content = open(os.path.join(tools.OVERFLOW_DIR, saved[-1])).read()
    assert content == "z" * 5_000_000


def test_run_bash_partial_output_on_timeout_also_spilled():
    """超时路径同样走有界截断:部分输出保留在 overflow 文件。"""
    before = set(os.listdir(tools.OVERFLOW_DIR)) if os.path.isdir(tools.OVERFLOW_DIR) else set()
    monkeypatch_timeout = tools.BASH_TIMEOUT
    try:
        tools.BASH_TIMEOUT = 1
        out = asyncio.run(tools.run_bash(
            "python3 -c \"print('p' * 100_000, end=''); import time; time.sleep(30)\""))
    finally:
        tools.BASH_TIMEOUT = monkeypatch_timeout
    assert len(out) <= tools.BASH_MAX_CHARS + 100
    assert "timed out" in out
    saved = sorted(f for f in set(os.listdir(tools.OVERFLOW_DIR)) - before if f.startswith("bash-"))
    assert saved
    assert open(os.path.join(tools.OVERFLOW_DIR, saved[-1])).read() == "p" * 100_000


def test_read_file_char_range():
    """长单行按字符区间取回:line 模式只能截断,char_offset/char_limit 可取任意段。"""
    line = "".join(f"{i:05d}" for i in range(6000))  # 30k 字符,位置编码唯一
    open("one-line.txt", "w").write(line)
    out = tools._read_file("one-line.txt", char_offset=10_001, char_limit=100)
    assert "[chars 10001–10100 of 30000]" in out
    assert line[10_000:10_100] in out
    assert "continue with char_offset=10101" in out
    # 行模式默认截断在 300 字符,取不回中段
    out_lines = tools._read_file("one-line.txt")
    assert "[truncated]" in out_lines
    assert line[10_000:10_010] not in out_lines


def test_read_file_char_range_tail():
    open("t.txt", "w").write("abcdef")
    out = tools._read_file("t.txt", char_offset=4, char_limit=10)
    assert "def" in out
    assert "continue with char_offset" not in out  # 已到末尾


def test_web_fetch_input_byte_cap_is_disclosed(monkeypatch):
    """原始字节撞到抓取上限时必须声明并非完整页面。"""
    import urllib.request

    raw = ("<html><body><p>" + "filler " * tools._WEB_RAW_BYTES_CAP + "</p></body></html>").encode()

    class FakeResp:
        status = 200
        headers = type("H", (), {"get_content_type": lambda s: "text/html",
                                 "get_content_charset": lambda s: "utf-8"})()
        def read(self, n=-1):
            return raw[:n] if n and n > 0 else raw
        def __enter__(self): return self
        def __exit__(self, *a): return False

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=30: FakeResp())
    out = tools._web_fetch("https://x.test/huge")
    assert "not the complete page" in out


def test_file_tools_resolve_against_explicit_root(tmp_path):
    """显式 root 下,相对路径解析到 root,不切进程 cwd。"""
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "x.txt").write_text("rooted")
    out = tools.run_tool("read_file", {"path": "x.txt"}, root=str(proj))
    assert "rooted" in out
    r = tools.run_tool("write_file", {"path": "sub/new.txt", "content": "abc"}, root=str(proj))
    assert r.startswith("Wrote ")
    assert (proj / "sub" / "new.txt").read_text() == "abc"
    # 进程 cwd 不变
    assert not os.path.exists("sub/new.txt")


def test_bash_runs_in_root_cwd(tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "marker.txt").write_text("here")
    out = asyncio.run(tools.run_bash("cat marker.txt && pwd", cwd=str(proj)))
    assert "here" in out
    assert str(proj) in out


def test_bash_default_cwd_unchanged():
    """不传 cwd 时保持进程 cwd(向后兼容)。"""
    open("local-marker.txt", "w").write("x")
    out = asyncio.run(tools.run_bash("cat local-marker.txt"))
    assert "x" in out


def test_overflow_written_under_root(tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    big = "z" * 20_000
    out = tools.cap_output(big, tools.BASH_MAX_CHARS, "bash", root=str(proj))
    assert "full output saved to" in out
    overflow = proj / ".tiny-agent" / "outputs"
    assert overflow.is_dir()
    assert any(f.startswith("bash-") for f in os.listdir(overflow))


def test_path_escape_outside_root_allowed_but_explicit(tmp_path):
    """绝对路径不受 root 限制(个人工具,不假装沙箱)。"""
    outside = tmp_path / "outside.txt"
    outside.write_text("out")
    proj = tmp_path / "proj"
    proj.mkdir()
    out = tools.run_tool("read_file", {"path": str(outside)}, root=str(proj))
    assert "out" in out
