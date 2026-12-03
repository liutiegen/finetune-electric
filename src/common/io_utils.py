#!/usr/bin/env python3
"""Small shared helpers: logging, atomic JSON, staging off ossfs, failure records.

The staging helpers exist because every input path (/data, /output, /bench) is an
ossfs mount: transformers mmaps safetensors and stats auxiliary files in a loop,
and each stat over ossfs is a network round trip.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}", flush=True)


def write_json(path: str | Path, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str, ensure_ascii=False))
    tmp.replace(p)          # atomic: a reader never sees half a record


def read_json(path: str | Path, default=None):
    p = Path(path)
    if not p.exists():
        return default
    return json.loads(p.read_text())


def stage_dir(src: str, dst_root: str) -> str:
    """Copy a directory from the (slow) ossfs mount onto local disk."""
    src_p = Path(src)
    dst = Path(dst_root) / src_p.name
    if dst.exists() and any(dst.iterdir()):
        log(f"already staged at {dst}")
        return str(dst)
    dst.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for item in src_p.iterdir():
        if item.name == ".cache":
            continue
        target = dst / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)
    log(f"staged {src} -> {dst} in {time.time() - t0:.0f}s")
    return str(dst)


def stage_model(src: str, dst_root: str = "/tmp/model") -> str:
    """Copy a checkpoint dir from ossfs to local disk, skipping if already there.

    Accepts any *.safetensors as the 'present' test so a sharded checkpoint is not
    re-copied, and tolerates a stale .cache/ dir from a hf download.
    """
    dst = Path(dst_root) / Path(src).name
    if dst.exists() and any(dst.glob("*.safetensors")):
        log(f"model already staged at {dst}")
        return str(dst)
    return stage_dir(src, dst_root)


def push_tree(tmp_dir: str, out_dir: str) -> None:
    """Copy a locally written artifact tree into the OSS mount.

    Writing a 15 GB merged checkpoint straight into ossfs does thousands of small
    renames; writing locally then copying sequentially is markedly faster.
    """
    src = Path(tmp_dir)
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for item in src.iterdir():
        target = dst / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)
    log(f"pushed {src} -> {dst} in {time.time() - t0:.0f}s")


def fail(status_path: str, label: str, exc: BaseException) -> None:
    """Write the status record on the failure path, then exit non-zero.

    Without this an aggregator cannot tell 'failed' from 'never ran'.
    """
    import traceback

    write_json(status_path, {
        "label": label,
        "status": "error",
        "error_type": type(exc).__name__,
        "error": str(exc),
        "traceback": traceback.format_exc(),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    log(f"FAILED {label}: {exc}")
    traceback.print_exc()
    sys.exit(1)