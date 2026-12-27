"""Deliverable registration: content-addressed snapshots + JSONL index.

Design:
- each registration copies the file's current content into <root>/.tiny-agent/deliverables/blobs/<sha256[:16]>-<basename>;
  content addressing means rewriting the same-named file produces a new version while old snapshots stay intact.
- metadata is appended to index.jsonl; listing/display reads only the index, never decodes file content.
- version = number of prior registrations of the same original_path + 1.
"""
import hashlib
import json
import mimetypes
import os
import time

_SKIP_DIRS = {".git", ".tiny-agent", "node_modules", "__pycache__", ".venv", "venv", ".overflow"}
_SCAN_MAX_FILES = 20000   # max files per scan; beyond this we give up scanning the tail (personal projects are far below this)
_SCAN_MAX_REGISTER = 50   # max files auto-registered per bash call, so accidentally sweeping a huge output tree doesn't explode the index


def _store(root: str) -> str:
    return os.path.join(root, ".tiny-agent", "deliverables")


def _index_path(root: str) -> str:
    return os.path.join(_store(root), "index.jsonl")


def register(root: str, path: str, source: str, run_id: str | None = None) -> dict:
    """Snapshot path's current content into the store and register it; returns the entry dict.

    source: originating tool (write_file/edit_file/bash/manual).
    Raises OSError if the file is unreadable — the caller decides whether to degrade; registration only targets artifacts that definitely exist.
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
    """Rebuild the deliverable list from the read-only index; missing index returns empty. Corrupt lines are skipped but not silent — counted in errors."""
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
    """Snapshot path→mtime for all files under root (before bash); skips noise directories."""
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
    """Diff snapshots: returns files that are new or whose mtime increased. No time windows — the kernel's ext4 inode
    timestamps run on a coarse clock (timer tick), so mtime can be a few ms earlier than the real write,
    and bracketing by mtime >= start would miss files the script just wrote."""
    after = snapshot_mtimes(root)
    return [p for p, mt in after.items() if p not in before or mt > before[p]]




def register_scan(root: str, before: dict, run_id: str | None = None) -> list:
    """Register files created/modified within the bash window per before/after snapshot diff; returns newly registered entries. Truncated at the cap."""
    registered = []
    for path in diff_snapshot(root, before)[:_SCAN_MAX_REGISTER]:
        try:
            registered.append(register(root, path, source="bash", run_id=run_id))
        except OSError:
            continue  # file deleted between scan and read; skip
    return registered
