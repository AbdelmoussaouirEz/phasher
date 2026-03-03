"""
[4] Similarity sort — reorder images so consecutive files are visually similar.

Uses a greedy nearest-neighbor walk over pHash bit vectors.
Output preserves subfolder structure; file modification times
encode the sort order (sort by 'Date Modified' to view).
"""

import os
import time
import shutil
from pathlib import Path

import numpy as np
import imagehash
from tqdm import tqdm

from ..ui import info, warn, success, error, ask, ask_int
from ..config import DEFAULT_HASH_SIZE
from ..hashing import hash_folder


def similarity_sort():
    """Reorder images so consecutive files are visually similar."""
    print("\n-- Similarity Sort --\n")

    folder_path = ask("Folder to sort")
    if not folder_path or not Path(folder_path).is_dir():
        error("Invalid folder path"); return

    hash_size = ask_int("Hash size (8=fast, 16=accurate)", default=DEFAULT_HASH_SIZE)

    folder = Path(folder_path).resolve()
    hashes = hash_folder(folder, hash_size)
    if not hashes:
        return

    filenames = list(hashes.keys())
    n = len(filenames)
    if n < 2:
        warn("Need at least 2 images to sort"); return

    # Build boolean bit-matrix from phash for NN walk
    info(f"Building bit matrix for {n} images...")
    hash_objs = [imagehash.hex_to_hash(hashes[f]) for f in filenames]
    bit_matrix = np.array([h.hash.flatten() for h in hash_objs], dtype=np.bool_)

    # Greedy nearest-neighbor
    visited = np.zeros(n, dtype=bool)
    order = []
    current = 0
    visited[current] = True
    order.append(current)

    info(f"Running nearest-neighbor ordering...")
    for _ in tqdm(range(n - 1), desc="Ordering", ncols=80):
        dists = np.sum(bit_matrix != bit_matrix[current], axis=1)
        dists[visited] = np.iinfo(np.int64).max
        nearest = np.argmin(dists)
        visited[nearest] = True
        order.append(nearest)
        current = nearest

    ordered_files = [filenames[i] for i in order]

    # Stats on consecutive distances
    consec_dists = []
    for idx in range(len(order) - 1):
        d = int(np.sum(bit_matrix[order[idx]] != bit_matrix[order[idx + 1]]))
        consec_dists.append(d)

    info(f"  Avg consecutive distance: {np.mean(consec_dists):.1f}")
    info(f"  Max consecutive distance: {max(consec_dists)}")

    out_default = str(folder) + "_sorted"
    out_dir = ask("Output directory", default=out_default)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    base_time = time.time()
    for i, src in enumerate(tqdm(ordered_files, desc="Copying", ncols=80)):
        rel = os.path.relpath(src, str(folder))
        dst = out_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        t = base_time + i
        os.utime(dst, (t, t))

    success(f"Sorted {n} images -> {out_path}/")
    info("Sort by 'Date Modified' in your file manager to see the similarity order.")
