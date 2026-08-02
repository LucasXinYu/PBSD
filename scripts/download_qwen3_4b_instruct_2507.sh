#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

REPO_ID="${REPO_ID:-Qwen/Qwen3-4B-Instruct-2507}"
DEST_DIR="${DEST_DIR:-$REPO_ROOT/models/Qwen3-4B-Instruct-2507}"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
MAX_WORKERS="${MAX_WORKERS:-8}"
COPY_MODE="${COPY_MODE:-0}"

WATCH_INTERVAL_SECONDS="${WATCH_INTERVAL_SECONDS:-20}"
STALL_TIMEOUT_SECONDS="${STALL_TIMEOUT_SECONDS:-180}"

export REPO_ID DEST_DIR MAX_WORKERS COPY_MODE WATCH_INTERVAL_SECONDS STALL_TIMEOUT_SECONDS

export HF_HOME="${HF_HOME:-$REPO_ROOT/.cache/huggingface}"
CACHE_DIR="${CACHE_DIR:-$HF_HOME/hub}"

mkdir -p "$HF_HOME" "$CACHE_DIR" "$(dirname "$DEST_DIR")"

echo "Downloading: $REPO_ID"
echo "To: $DEST_DIR"
echo "HF_HOME: $HF_HOME"
echo "CACHE_DIR: $CACHE_DIR"
echo "MAX_WORKERS: $MAX_WORKERS"
echo "COPY_MODE: $COPY_MODE"
echo "WATCH_INTERVAL_SECONDS: $WATCH_INTERVAL_SECONDS"
echo "STALL_TIMEOUT_SECONDS: $STALL_TIMEOUT_SECONDS"

python - <<'PY'
import os
import shutil
import signal
import sys
import threading
import time
from pathlib import Path

from huggingface_hub import snapshot_download


def scan_cache(root: Path):
    incompletes = []
    locks = []
    if not root.exists():
        return incompletes, locks

    for p in root.rglob("*"):
        try:
            if not p.is_file():
                continue
            if p.name.endswith(".incomplete"):
                st = p.stat()
                incompletes.append((str(p), st.st_size, int(st.st_mtime)))
            elif p.name.endswith(".lock"):
                st = p.stat()
                locks.append((str(p), st.st_size, int(st.st_mtime)))
        except FileNotFoundError:
            continue

    incompletes.sort(key=lambda x: (x[2], x[1]), reverse=True)
    locks.sort(key=lambda x: (x[2], x[1]), reverse=True)
    return incompletes, locks


def watchdog(cache_root: Path, watch_interval: int, stall_timeout: int):
    last_state = None
    last_change = time.time()
    last_print = 0.0

    while True:
        now = time.time()
        incompletes, locks = scan_cache(cache_root)
        state = (
            len(incompletes),
            sum(s for _, s, _ in incompletes),
            max((m for _, _, m in incompletes), default=0),
            len(locks),
            max((m for _, _, m in locks), default=0),
        )

        if state != last_state:
            last_state = state
            last_change = now

        if now - last_print >= watch_interval:
            last_print = now
            free_gb = None
            try:
                usage = shutil.disk_usage(str(cache_root))
                free_gb = usage.free / (1024**3)
            except Exception:
                pass

            header = (
                f"[download-watch] incompletes={state[0]} locks={state[3]} cache_free_gb={free_gb:.1f}"
                if free_gb is not None
                else f"[download-watch] incompletes={state[0]} locks={state[3]}"
            )
            print(header, file=sys.stderr, flush=True)

            if incompletes:
                p, sz, mt = incompletes[0]
                print(
                    f"  newest_incomplete: size={sz/1024/1024:.1f}MB mtime={mt} path={p}",
                    file=sys.stderr,
                    flush=True,
                )
            if locks:
                p, sz, mt = locks[0]
                print(
                    f"  newest_lock: size={sz}B mtime={mt} path={p}",
                    file=sys.stderr,
                    flush=True,
                )

        if now - last_change > stall_timeout:
            print(
                f"[download-watch] No cache file changes for {stall_timeout}s. Download likely stalled. "
                f"Re-run the script (it will resume).",
                file=sys.stderr,
                flush=True,
            )
            try:
                os.kill(os.getpid(), signal.SIGTERM)
            except Exception:
                os._exit(2)

        time.sleep(1)


repo_id = os.environ["REPO_ID"]
dest_dir = Path(os.environ["DEST_DIR"]).expanduser().resolve()
cache_dir = os.environ.get("CACHE_DIR")
max_workers = int(os.environ.get("MAX_WORKERS", "1"))
copy_mode = os.environ.get("COPY_MODE", "0") == "1"
watch_interval = int(os.environ.get("WATCH_INTERVAL_SECONDS", "20"))
stall_timeout = int(os.environ.get("STALL_TIMEOUT_SECONDS", "180"))

cache_root = Path(cache_dir).expanduser().resolve() if cache_dir else None
if cache_root is not None:
    t = threading.Thread(target=watchdog, args=(cache_root, watch_interval, stall_timeout), daemon=True)
    t.start()

snapshot_path = Path(
    snapshot_download(
        repo_id=repo_id,
        cache_dir=cache_dir,
        max_workers=max_workers,
    )
).resolve()

if dest_dir.exists() or dest_dir.is_symlink():
    if dest_dir.is_symlink() and dest_dir.resolve() == snapshot_path:
        print(f"Already linked: {dest_dir} -> {snapshot_path}")
        raise SystemExit(0)
    raise SystemExit(f"DEST_DIR already exists: {dest_dir}. Remove it first or set DEST_DIR to another path.")

dest_dir.parent.mkdir(parents=True, exist_ok=True)

if copy_mode:
    shutil.copytree(snapshot_path, dest_dir)
    print(f"Copied snapshot to: {dest_dir}")
else:
    dest_dir.symlink_to(snapshot_path, target_is_directory=True)
    print(f"Linked snapshot: {dest_dir} -> {snapshot_path}")
PY