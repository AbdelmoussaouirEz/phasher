"""
[8] Compute & cache hashes  /  [9] Cache stats
"""

import json
import time
from pathlib import Path

from ..ui import info, warn, error, success, ask, ask_int, ask_yes
from ..config import DEFAULT_HASH_SIZE, DEFAULT_WORKERS, CACHE_FILENAME
from ..hashing import hash_folder


def precompute_hashes():
    """Pre-compute and cache hashes for a folder."""
    print("\n-- Compute & Cache Hashes --\n")

    folder_path = ask("Folder to hash")
    if not folder_path or not Path(folder_path).is_dir():
        error("Invalid folder"); return

    hash_size = ask_int("Hash size (8=64-bit, 16=256-bit)", default=DEFAULT_HASH_SIZE)
    workers = ask_int("Parallel workers", default=DEFAULT_WORKERS)

    folder = Path(folder_path)
    t0 = time.time()
    hashes = hash_folder(folder, hash_size, workers)
    elapsed = time.time() - t0

    success(f"Hashed {len(hashes)} images in {elapsed:.1f}s ({len(hashes)/max(elapsed,0.01):.0f} img/s)")
    info(f"Cache: {folder / CACHE_FILENAME}")


def cache_stats():
    """Show info about a cached hash file."""
    print("\n-- Cache Stats --\n")

    folder_path = ask("Folder with cache")
    if not folder_path or not Path(folder_path).is_dir():
        error("Invalid folder"); return

    cache_path = Path(folder_path) / CACHE_FILENAME
    if not cache_path.exists():
        warn(f"No cache at {cache_path}"); return

    with open(cache_path, "r") as f:
        data = json.load(f)

    hs = data.get("hash_size", "?")
    hashes = data.get("hashes", {})
    fsize = cache_path.stat().st_size

    print()
    info(f"Cache:    {cache_path}")
    info(f"Hash:     {hs}x{hs} = {hs**2 if isinstance(hs, int) else '?'}-bit")
    info(f"Entries:  {len(hashes)}")
    info(f"Size:     {fsize / 1024:.1f} KB")

    existing = sum(1 for fp in hashes if Path(fp).exists())
    stale = len(hashes) - existing
    if stale:
        warn(f"Stale entries: {stale}")

    if stale and ask_yes("Clean stale entries?", default=False):
        cleaned = {fp: h for fp, h in hashes.items() if Path(fp).exists()}
        data["hashes"] = cleaned
        with open(cache_path, "w") as f:
            json.dump(data, f)
        success(f"Removed {stale} stale, {len(cleaned)} remaining")
