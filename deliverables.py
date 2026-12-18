"""交付物登记:内容寻址快照 + JSONL 索引。

设计:
- 每次登记把文件当前内容复制进 <root>/.tiny-agent/deliverables/blobs/<sha256[:16]>-<basename>;
  内容寻址 → 同名文件重写产生新版本,旧版本快照内容不变。
- 元数据追加进 index.jsonl;列表/展示只读索引,不解码文件内容。
- version = 同一 original_path 之前的登记次数 + 1。
"""
import hashlib
import json
import mimetypes
import os
import time

_SKIP_DIRS = {".git", ".tiny-agent", "node_modules", "__pycache__", ".venv", "venv", ".overflow"}
_SCAN_MAX_FILES = 20000   # 单次扫描的文件数上限,超限放弃扫尾(个人项目量级远低于此)
_SCAN_MAX_REGISTER = 50   # 单次 bash 最多自动登记的文件数,防误扫大批量产物时索引爆炸


def _store(root: str) -> str:
    return os.path.join(root, ".tiny-agent", "deliverables")


def _index_path(root: str) -> str:
    return os.path.join(_store(root), "index.jsonl")


def register(root: str, path: str, source: str, run_id: str | None = None) -> dict:
    """把 path 当前内容快照进 store 并登记;返回条目 dict。

    source: 来源工具(write_file/edit_file/bash/manual)。
    文件不可读时抛 OSError——调用方决定是否降级;登记只针对确定存在的产物。
    """
    with open(path, "rb") as f:
        data = f.read()
    sha = hashlib.sha256(data).hexdigest()
    store = _store(root)
    blobs = os.path.join(store, "blobs")
    os.makedirs(blobs, exist_ok=True)
    basename = os.path.basename(path)
    blob_name = f"{sha[:16]}-{basename}"
    blob_path = os.path.join(blobs, blob_name)
    if not os.path.isfile(blob_path):
        tmp = blob_path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, blob_path)

    existing = list_deliverables(root)
    version = sum(1 for r in existing if r["original_path"] == os.path.abspath(path)) + 1
    mime, _ = mimetypes.guess_type(path)
    entry = {
        "ref": os.path.relpath(blob_path, root),
        "original_path": os.path.abspath(path),
        "version": version,
        "sha256": sha,
        "size": len(data),
        "type": mime or "application/octet-stream",
        "source": source,
        "run_id": run_id,
        "ts": time.time(),
    }
    with open(_index_path(root), "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def list_deliverables(root: str) -> list:
    """只读索引重建交付物列表;索引不存在返回空。坏行跳过但不静默——计入 errors。"""
    rows = []
    index = _index_path(root)
    if not os.path.isfile(index):
        return rows
    with open(index, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                rows.append({"error": "corrupt index line", "raw": line[:100]})
    return rows


def snapshot_mtimes(root: str) -> dict:
    """root 下全部文件 path→mtime 快照(bash 前);跳过噪声目录。"""
    snap = {}
    seen = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        for name in filenames:
            seen += 1
            if seen > _SCAN_MAX_FILES:
                return snap
            full = os.path.join(dirpath, name)
            try:
                snap[full] = os.path.getmtime(full)
            except OSError:
                continue
    return snap


def diff_snapshot(root: str, before: dict) -> list:
    """对比快照:返回新建或 mtime 变大的文件。不靠时间窗——内核 ext4 inode
    时间戳走粗粒度时钟(timer tick),mtime 可能比真实写入早几 ms,
    按 mtime >= start 圈定会漏掉脚本刚写出的文件。"""
    after = snapshot_mtimes(root)
    return [p for p, mt in after.items() if p not in before or mt > before[p]]




def register_scan(root: str, before: dict, run_id: str | None = None) -> list:
    """按前后快照 diff 登记 bash 窗口内新建/修改的文件;返回新登记条目。超限截断。"""
    registered = []
    for path in diff_snapshot(root, before)[:_SCAN_MAX_REGISTER]:
        try:
            registered.append(register(root, path, source="bash", run_id=run_id))
        except OSError:
            continue  # 扫描到读取之间文件被删,跳过
    return registered
