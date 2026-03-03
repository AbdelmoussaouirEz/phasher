"""
[1] Search similar — find images in a folder that look like a query image.
"""

import shutil
from pathlib import Path

from ..ui import (
    info, warn, error, success, ask, ask_int, ask_yes,
    RICH, console,
)
from ..config import DEFAULT_HAMMING, DEFAULT_HASH_SIZE
from ..hashing import compute_phash, hash_folder
from ..hamming import hex_to_uint64_array, build_hash_matrix, vectorized_hamming_1_vs_n

try:
    from rich.table import Table
except ImportError:
    Table = None


def search_similar():
    """Find images in a folder that are similar to a given query image."""
    print("\n-- Search Similar Images --\n")

    query_path = ask("Path to query image")
    if not query_path or not Path(query_path).is_file():
        error("Invalid file path"); return

    folder_path = ask("Folder to search in")
    if not folder_path or not Path(folder_path).is_dir():
        error("Invalid folder path"); return

    hamming_thresh = ask_int("Hamming distance threshold", default=DEFAULT_HAMMING)
    hash_size = ask_int("Hash size (8=fast, 16=accurate)", default=DEFAULT_HASH_SIZE)

    info("Hashing query image...")
    _, query_hash = compute_phash(Path(query_path), hash_size)
    if query_hash is None:
        error("Could not hash query image"); return
    info(f"Query hash: {query_hash}")

    folder = Path(folder_path)
    hashes = hash_folder(folder, hash_size)
    if not hashes:
        return

    # Vectorized search: query vs all folder hashes
    info(f"Searching (threshold <= {hamming_thresh})...")
    paths = list(hashes.keys())
    hex_list = [hashes[p] for p in paths]
    target_matrix = build_hash_matrix(hex_list)
    query_row = hex_to_uint64_array(query_hash)
    dists = vectorized_hamming_1_vs_n(query_row, target_matrix)

    matches = [(paths[i], int(dists[i])) for i in range(len(paths)) if dists[i] <= hamming_thresh]
    matches.sort(key=lambda x: x[1])

    print()
    if not matches:
        warn("No similar images found. Try increasing the Hamming threshold.")
        return

    success(f"Found {len(matches)} similar images:\n")

    if RICH and Table:
        table = Table(title="Similar Images", show_lines=True)
        table.add_column("#", style="dim", width=4)
        table.add_column("Distance", style="bold cyan", width=10)
        table.add_column("File Path", style="white")
        for i, (fp, dist) in enumerate(matches, 1):
            s = "green" if dist <= 2 else "yellow" if dist <= 5 else "red"
            table.add_row(str(i), f"[{s}]{dist}[/]", fp)
        console.print(table)
    else:
        for i, (fp, dist) in enumerate(matches, 1):
            print(f"  {i:4d}  | dist={dist:3d} | {fp}")

    print()
    if ask_yes("Copy matching images to an output folder?", default=False):
        out_dir = ask("Output folder name", default="similar_results")
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        shutil.copy2(query_path, out_path / f"_QUERY_{Path(query_path).name}")
        for fp, dist in matches:
            src = Path(fp)
            shutil.copy2(src, out_path / f"dist{dist:03d}_{src.name}")
        success(f"Copied {len(matches)} matches + query to {out_path}/")
