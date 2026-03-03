#!/usr/bin/env python3
"""
phasher — Perceptual Image Similarity Tool

CLI tool for finding duplicates, searching by image, clustering,
and sorting images using perceptual hashing (pHash) + Hamming distance.

All pairwise comparisons use vectorized uint64 XOR + popcount for speed.
"""

import os
import sys
import json
import shutil
import time
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from PIL import Image
import imagehash
import numpy as np
from tqdm import tqdm

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.prompt import Prompt, IntPrompt, Confirm
    from rich import print as rprint
    RICH = True
    console = Console()
except ImportError:
    RICH = False
    console = None

# --- Constants ---
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tiff"}
DEFAULT_HASH_SIZE = 16
DEFAULT_HAMMING = 6
DEFAULT_WORKERS = 8
CACHE_FILENAME = ".phash_cache.json"


# =========================================================================
#  I/O helpers
# =========================================================================

def banner():
    text = """
+------------------------------------------------------------------+
|                          phasher                                 |
|                                                                  |
|  -- Single Folder -----------                                    |
|  [1] Search similar        find images similar to a query        |
|  [2] Find duplicates       find identical / near-identical       |
|  [3] Cluster images        group all by similarity               |
|  [4] Similarity sort       reorder by visual similarity          |
|                                                                  |
|  -- Multi Folder ------------                                    |
|  [5] Match folder vs folder                                      |
|  [6] Multi-folder classify                                       |
|  [7] Cross-folder overlap                                        |
|                                                                  |
|  -- Utilities ---------------                                    |
|  [8] Compute & cache hashes                                      |
|  [9] Cache stats                                                 |
|  [0] Exit                                                        |
+------------------------------------------------------------------+"""
    if RICH:
        console.print(text, style="bold cyan")
    else:
        print(text)


def info(msg):
    print(f"[bold green]i[/] {msg}") if RICH else print(f"[INFO] {msg}")

def warn(msg):
    print(f"[bold yellow]![/] {msg}") if RICH else print(f"[WARN] {msg}")

def error(msg):
    print(f"[bold red]x[/] {msg}") if RICH else print(f"[ERROR] {msg}")

def success(msg):
    print(f"[bold green]ok[/] {msg}") if RICH else print(f"[OK] {msg}")

# Rich wrappers fall back to plain input
if RICH:
    info = lambda msg: console.print(f"[bold green]i[/] {msg}")
    warn = lambda msg: console.print(f"[bold yellow]![/] {msg}")
    error = lambda msg: console.print(f"[bold red]x[/] {msg}")
    success = lambda msg: console.print(f"[bold green]ok[/] {msg}")


def ask(prompt_text, default=None):
    if RICH:
        return Prompt.ask(prompt_text, default=default)
    suffix = f" [{default}]" if default else ""
    val = input(f"{prompt_text}{suffix}: ").strip()
    return val if val else default


def ask_int(prompt_text, default=None):
    if RICH:
        return IntPrompt.ask(prompt_text, default=default)
    suffix = f" [{default}]" if default else ""
    val = input(f"{prompt_text}{suffix}: ").strip()
    return int(val) if val else default


def ask_yes(prompt_text, default=True):
    if RICH:
        return Confirm.ask(prompt_text, default=default)
    suffix = " [Y/n]" if default else " [y/N]"
    val = input(f"{prompt_text}{suffix}: ").strip().lower()
    if not val:
        return default
    return val in ("y", "yes")


def get_images(folder: Path) -> list:
    """Recursively collect all image files in *folder*."""
    images = []
    for root, _, files in os.walk(folder):
        for f in files:
            if Path(f).suffix.lower() in IMAGE_EXTENSIONS:
                images.append(Path(root) / f)
    return sorted(images)


# =========================================================================
#  Hashing engine
# =========================================================================

def compute_phash(img_path: Path, hash_size: int = DEFAULT_HASH_SIZE):
    """Return (path_str, hash_hex) or (path_str, None) on failure."""
    try:
        img = Image.open(img_path)
        h = imagehash.phash(img, hash_size=hash_size)
        return (str(img_path), str(h))
    except Exception:
        return (str(img_path), None)


def hash_folder(folder: Path, hash_size: int = DEFAULT_HASH_SIZE,
                num_workers: int = DEFAULT_WORKERS, use_cache: bool = True) -> dict:
    """Hash every image under *folder*, backed by a JSON cache."""
    images = get_images(folder)
    if not images:
        error(f"No images found in {folder}")
        return {}

    info(f"Found {len(images)} images in {folder}")

    # Load cache
    cache_path = folder / CACHE_FILENAME
    cache = {}
    if use_cache and cache_path.exists():
        try:
            with open(cache_path, "r") as f:
                raw = json.load(f)
            if raw.get("hash_size") == hash_size:
                cache = raw.get("hashes", {})
                info(f"Loaded cache with {len(cache)} entries (hash_size={hash_size})")
            else:
                warn(f"Cache hash_size mismatch ({raw.get('hash_size')}), recomputing")
        except Exception:
            warn("Cache file corrupted, recomputing")

    to_hash = []
    results = {}
    for img in images:
        key = str(img)
        if key in cache and cache[key] is not None:
            results[key] = cache[key]
        else:
            to_hash.append(img)

    if to_hash:
        info(f"Hashing {len(to_hash)} new images ({len(results)} cached)")
    else:
        info(f"All {len(results)} images loaded from cache")
        return results

    failed = 0
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        futures = {pool.submit(compute_phash, p, hash_size): p for p in to_hash}
        for future in tqdm(as_completed(futures), total=len(to_hash),
                           desc="Hashing", unit="img", ncols=80):
            path_str, hash_hex = future.result()
            if hash_hex is not None:
                results[path_str] = hash_hex
            else:
                failed += 1

    if failed:
        warn(f"{failed} images failed to hash")

    if use_cache:
        try:
            with open(cache_path, "w") as f:
                json.dump({"hash_size": hash_size, "hashes": results}, f)
            info(f"Cache saved ({len(results)} hashes)")
        except Exception as e:
            warn(f"Could not save cache: {e}")

    return results


# =========================================================================
#  Vectorized Hamming helpers
# =========================================================================

def hex_to_uint64_array(hex_str: str) -> np.ndarray:
    """Convert hex hash string -> array of uint64 for fast XOR."""
    padded = hex_str.zfill((len(hex_str) + 15) // 16 * 16)
    chunks = [padded[i:i+16] for i in range(0, len(padded), 16)]
    return np.array([int(c, 16) for c in chunks], dtype=np.uint64)


def build_hash_matrix(hex_list: list) -> np.ndarray:
    """Stack list of hex strings into a 2-D uint64 matrix."""
    return np.stack([hex_to_uint64_array(h) for h in hex_list])


def _popcount_table():
    """Byte-level popcount lookup (0-255)."""
    tbl = np.zeros(256, dtype=np.int32)
    for i in range(256):
        tbl[i] = bin(i).count('1')
    return tbl

POPCOUNT_TABLE = _popcount_table()


def vectorized_hamming_1_vs_n(ref_row: np.ndarray, target_matrix: np.ndarray) -> np.ndarray:
    """Hamming distance of one ref hash against every row in target_matrix.
    Returns int32 array of length n_target."""
    xor = np.bitwise_xor(ref_row, target_matrix)
    return POPCOUNT_TABLE[xor.view(np.uint8)].reshape(target_matrix.shape[0], -1).sum(axis=1)


def vectorized_hamming_best(ref_matrix: np.ndarray, target_matrix: np.ndarray,
                            threshold: int) -> tuple:
    """For each target row, find the closest ref row.

    Returns (best_ref_idx, best_dist) arrays of length n_target.
    Processes targets in chunks to keep memory bounded.
    """
    n_target = target_matrix.shape[0]
    best_ref_idx = np.full(n_target, -1, dtype=np.int64)
    best_dist = np.full(n_target, 9999, dtype=np.int32)
    CHUNK = 10_000

    for start in range(0, n_target, CHUNK):
        end = min(start + CHUNK, n_target)
        chunk = target_matrix[start:end]
        for r_idx in range(ref_matrix.shape[0]):
            xor = np.bitwise_xor(ref_matrix[r_idx], chunk)
            dists = POPCOUNT_TABLE[xor.view(np.uint8)].reshape(chunk.shape[0], -1).sum(axis=1)
            mask = dists < best_dist[start:end]
            best_dist[start:end] = np.where(mask, dists, best_dist[start:end])
            best_ref_idx[start:end] = np.where(mask, r_idx, best_ref_idx[start:end])

    return best_ref_idx, best_dist


def vectorized_pairwise_below(hash_matrix: np.ndarray, threshold: int) -> list:
    """Return list of (i, j, dist) pairs where Hamming dist <= threshold.
    Used for clustering / duplicate detection within a single set."""
    n = hash_matrix.shape[0]
    pairs = []
    for i in range(n):
        if i + 1 >= n:
            break
        dists = vectorized_hamming_1_vs_n(hash_matrix[i], hash_matrix[i+1:])
        hits = np.where(dists <= threshold)[0]
        for off in hits:
            pairs.append((i, i + 1 + int(off), int(dists[off])))
    return pairs


def hamming_distance(h1_hex: str, h2_hex: str) -> int:
    """Single-pair Hamming distance (convenience wrapper)."""
    return imagehash.hex_to_hash(h1_hex) - imagehash.hex_to_hash(h2_hex)


# =========================================================================
#  [1] Search similar
# =========================================================================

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

    if RICH:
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


# =========================================================================
#  [2] Find duplicates
# =========================================================================

def find_duplicates():
    """Find exact or near-exact duplicate images."""
    print("\n-- Find Duplicates --\n")

    folder_path = ask("Folder to scan for duplicates")
    if not folder_path or not Path(folder_path).is_dir():
        error("Invalid folder path"); return

    hamming_thresh = ask_int("Hamming threshold (0=exact, 1-3=near-exact)", default=0)
    hash_size = ask_int("Hash size", default=DEFAULT_HASH_SIZE)

    folder = Path(folder_path)
    hashes = hash_folder(folder, hash_size)
    if not hashes:
        return

    info("Finding duplicates...")

    # Group by exact hash first
    exact_groups = defaultdict(list)
    for filepath, h in hashes.items():
        exact_groups[h].append(filepath)

    if hamming_thresh == 0:
        dup_groups = [files for files in exact_groups.values() if len(files) >= 2]
    else:
        # Vectorized merge using Union-Find
        group_keys = list(exact_groups.keys())
        n = len(group_keys)
        mat = build_hash_matrix(group_keys)

        parent = list(range(n))
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        close_pairs = vectorized_pairwise_below(mat, hamming_thresh)
        for i, j, _ in close_pairs:
            union(i, j)

        clusters = defaultdict(list)
        for idx in range(n):
            root = find(idx)
            clusters[root].extend(exact_groups[group_keys[idx]])

        dup_groups = [files for files in clusters.values() if len(files) >= 2]

    dup_groups.sort(key=len, reverse=True)
    total_dups = sum(len(g) for g in dup_groups)
    wasted = sum(len(g) - 1 for g in dup_groups)

    print()
    if not dup_groups:
        success("No duplicates found!"); return

    success(f"Found {len(dup_groups)} duplicate groups ({total_dups} images, {wasted} removable)")
    print()

    action = ask("Action: (c)opy to folder / (d)elete dupes (keep 1) / (r)eport only", default="r").lower()

    if action == "r":
        out_path = Path(ask("Report output dir", default="duplicates_report"))
        out_path.mkdir(parents=True, exist_ok=True)
        report = {
            "total_groups": len(dup_groups), "total_duplicates": total_dups,
            "removable": wasted,
            "groups": [{"size": len(g), "files": g} for g in dup_groups]
        }
        rpt_file = out_path / "duplicates_report.json"
        with open(rpt_file, "w") as f:
            json.dump(report, f, indent=2)
        success(f"Report saved to {rpt_file}")

    elif action == "c":
        out_path = Path(ask("Output dir", default="duplicates_found"))
        out_path.mkdir(parents=True, exist_ok=True)
        pad = len(str(len(dup_groups)))
        for idx, group in enumerate(dup_groups, 1):
            grp_dir = out_path / f"dup_{idx:0{pad}d}"
            grp_dir.mkdir(exist_ok=True)
            for fp in group:
                shutil.copy2(fp, grp_dir / Path(fp).name)
        success(f"Copied {len(dup_groups)} groups to {out_path}/")

    elif action == "d":
        warn("This will DELETE duplicate files (keeping one per group).")
        if ask_yes("Are you sure?", default=False):
            deleted = 0
            for group in dup_groups:
                for fp in group[1:]:
                    try:
                        os.remove(fp)
                        deleted += 1
                    except Exception as e:
                        error(f"Could not delete {fp}: {e}")
            success(f"Deleted {deleted} duplicate files")
        else:
            info("Cancelled.")


# =========================================================================
#  [3] Cluster images
# =========================================================================

def cluster_images():
    """Cluster all images in a folder by pHash similarity."""
    print("\n-- Cluster All Images --\n")

    folder_path = ask("Folder containing images")
    if not folder_path or not Path(folder_path).is_dir():
        error("Invalid folder path"); return

    hamming_thresh = ask_int("Hamming distance threshold for clustering", default=DEFAULT_HAMMING)
    hash_size = ask_int("Hash size (8=fast, 16=accurate)", default=DEFAULT_HASH_SIZE)
    min_cluster = ask_int("Min cluster size (1=keep singletons, 2=pairs+)", default=1)

    folder = Path(folder_path)
    hashes = hash_folder(folder, hash_size)
    if not hashes:
        return

    # Group by exact hash, then merge close groups via vectorized comparison
    info("Grouping by exact hash...")
    exact_groups = defaultdict(list)
    for filepath, h in hashes.items():
        exact_groups[h].append(filepath)

    group_keys = list(exact_groups.keys())
    n = len(group_keys)

    info(f"Merging {n} unique hashes with threshold <= {hamming_thresh}...")

    mat = build_hash_matrix(group_keys)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    close_pairs = vectorized_pairwise_below(mat, hamming_thresh)
    for i, j, _ in close_pairs:
        union(i, j)

    clusters_map = defaultdict(list)
    for idx in range(n):
        root = find(idx)
        clusters_map[root].extend(exact_groups[group_keys[idx]])

    clusters = [c for c in clusters_map.values() if len(c) >= min_cluster]
    clusters.sort(key=len, reverse=True)

    total_in = sum(len(c) for c in clusters)
    singletons = len(hashes) - total_in if min_cluster > 1 else 0

    print()
    success(f"Formed {len(clusters)} clusters")
    info(f"  Images in clusters: {total_in}")
    if singletons:
        info(f"  Singletons: {singletons}")
    info(f"  Largest cluster: {len(clusters[0]) if clusters else 0}")
    if len(clusters) > 1:
        sizes = [len(c) for c in clusters]
        info(f"  Avg cluster size: {sum(sizes)/len(sizes):.1f}")

    print()
    output_mode = ask("Output: (c)opy to folders / (j)son report / (b)oth", default="c").lower()
    out_dir = ask("Output directory", default="clusters_output")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if output_mode in ("c", "b"):
        info("Copying clusters to folders...")
        pad = len(str(len(clusters)))
        for idx, cluster in enumerate(tqdm(clusters, desc="Copying", ncols=80), 1):
            cluster_dir = out_path / f"cluster_{idx:0{pad}d}"
            cluster_dir.mkdir(exist_ok=True)
            for filepath in cluster:
                shutil.copy2(filepath, cluster_dir / Path(filepath).name)
        success(f"Copied {len(clusters)} cluster folders to {out_path}/")

    if output_mode in ("j", "b"):
        report = {
            "source_folder": str(folder), "hash_size": hash_size,
            "hamming_threshold": hamming_thresh, "min_cluster_size": min_cluster,
            "total_images": len(hashes), "total_clusters": len(clusters),
            "clusters": [{"id": i, "size": len(c), "files": c}
                         for i, c in enumerate(clusters, 1)]
        }
        json_path = out_path / "clusters_report.json"
        with open(json_path, "w") as f:
            json.dump(report, f, indent=2)
        success(f"JSON report saved to {json_path}")

    show_count = min(20, len(clusters))
    if show_count > 0 and RICH:
        table = Table(title=f"Top {show_count} Clusters")
        table.add_column("Cluster", style="dim", width=10)
        table.add_column("Size", style="bold cyan", width=8)
        table.add_column("Sample Files", style="white")
        for i, cluster in enumerate(clusters[:show_count], 1):
            samples = ", ".join(Path(f).name for f in cluster[:3])
            if len(cluster) > 3:
                samples += f" (+{len(cluster)-3} more)"
            table.add_row(str(i), str(len(cluster)), samples)
        console.print(table)
    elif show_count > 0:
        print(f"\nTop {show_count} clusters:")
        for i, cluster in enumerate(clusters[:show_count], 1):
            samples = ", ".join(Path(f).name for f in cluster[:3])
            if len(cluster) > 3:
                samples += f" (+{len(cluster)-3} more)"
            print(f"  Cluster {i:4d}: {len(cluster):5d} images  |  {samples}")


# =========================================================================
#  [4] Similarity sort (greedy nearest-neighbor ordering)
# =========================================================================

def similarity_sort():
    """Reorder images so consecutive files are visually similar.

    Uses a greedy nearest-neighbor walk over pHash bit vectors.
    Output preserves subfolder structure; file modification times
    encode the sort order (sort by 'Date Modified' to view).
    """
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


# =========================================================================
#  [5] Match folder vs folder
# =========================================================================

def match_folders():
    """Find images in a target folder that are similar to reference examples."""
    print("\n-- Match Folder vs Folder --\n")

    ref_path = ask("Reference folder (known examples)")
    if not ref_path or not Path(ref_path).is_dir():
        error("Invalid reference folder"); return

    target_path = ask("Target folder (pool to search)")
    if not target_path or not Path(target_path).is_dir():
        error("Invalid target folder"); return

    ref_folder = Path(ref_path).resolve()
    target_folder = Path(target_path).resolve()
    if ref_folder == target_folder:
        error("Reference and target must be different"); return

    # Pre-scan
    print()
    info("== Pre-Scan ==")
    ref_images = get_images(ref_folder)
    target_images = get_images(target_folder)

    ref_name_counts = defaultdict(int)
    for img in ref_images:
        ref_name_counts[img.name] += 1

    target_subfolders = set()
    target_names = set()
    for img in target_images:
        target_names.add(img.name)
        parent = img.parent.resolve()
        if parent != target_folder:
            target_subfolders.add(parent)

    info(f"Reference: {len(ref_images)} images in {ref_folder}")
    info(f"Target:    {len(target_images)} images in {target_folder}")
    if target_subfolders:
        info(f"  Target subfolders: {len(target_subfolders)}")

    overlapping = set(ref_name_counts.keys()) & target_names
    skip_same_names = False
    if overlapping:
        warn(f"{len(overlapping)} filenames exist in both folders")
        skip_same_names = ask_yes(f"Skip these {len(overlapping)} overlapping names?", default=True)

    if not ref_images or not target_images:
        error("Both folders need images"); return
    if not ask_yes("Proceed?", default=True):
        return

    hamming_thresh = ask_int("Hamming distance threshold", default=DEFAULT_HAMMING)
    hash_size = ask_int("Hash size (8=fast, 16=accurate)", default=DEFAULT_HASH_SIZE)

    expand_folders = False
    if target_subfolders:
        info(f"Target has {len(target_subfolders)} subfolders (pre-clustered data).")
        info("Folder expand: if ONE image in a subfolder matches, ALL siblings are included.")
        expand_folders = ask_yes("Enable folder expand?", default=True)

    # Hash
    print()
    info("=== Hashing reference ===")
    ref_hashes = hash_folder(ref_folder, hash_size)
    if not ref_hashes:
        return

    print()
    info("=== Hashing target ===")
    target_hashes = hash_folder(target_folder, hash_size)
    if not target_hashes:
        return

    # Filter target: exclude reference images
    ref_full_paths = set(ref_hashes.keys())
    ref_name_set = set(Path(p).name for p in ref_hashes.keys())

    filtered_target = {}
    skipped = 0
    for t_path, t_hash in target_hashes.items():
        if t_path in ref_full_paths:
            skipped += 1; continue
        if skip_same_names and Path(t_path).name in ref_name_set:
            skipped += 1; continue
        filtered_target[t_path] = t_hash

    if skipped:
        info(f"Skipped {skipped} overlapping images")

    # Build folder map for expand mode
    target_folder_map = defaultdict(list)
    for t_path, t_hash in filtered_target.items():
        target_folder_map[str(Path(t_path).parent)].append((t_path, t_hash))

    # Deduplicate reference hashes
    ref_unique = {}
    for fp, h in ref_hashes.items():
        if h not in ref_unique:
            ref_unique[h] = []
        ref_unique[h].append(fp)

    ref_hex_list = list(ref_unique.keys())
    ref_hex_files = [ref_unique[h][0] for h in ref_hex_list]

    info(f"Comparing {len(ref_hex_list)} unique refs vs {len(filtered_target)} targets...")

    # Vectorized matching
    target_paths = list(filtered_target.keys())
    target_hex_list = [filtered_target[p] for p in target_paths]

    t0 = time.time()
    ref_matrix = build_hash_matrix(ref_hex_list)
    target_matrix = build_hash_matrix(target_hex_list)

    info(f"  Ref matrix:    {ref_matrix.shape}")
    info(f"  Target matrix: {target_matrix.shape}")
    info(f"  Comparisons:   {ref_matrix.shape[0] * target_matrix.shape[0]:,}")

    best_ref_idx, best_dist = vectorized_hamming_best(ref_matrix, target_matrix, hamming_thresh)
    info(f"  Done in {time.time() - t0:.2f}s")

    # Distance distribution
    below_thresh = int(np.sum(best_dist <= hamming_thresh))
    info(f"  Matches (dist <= {hamming_thresh}): {below_thresh}")

    # Build results
    matched_files = {}
    matched_folders = set()
    ref_hashes_matched = set()

    for t_idx in range(len(target_paths)):
        dist = int(best_dist[t_idx])
        if dist <= hamming_thresh:
            t_path = target_paths[t_idx]
            r_idx = int(best_ref_idx[t_idx])
            matched_files[t_path] = (dist, ref_hex_files[r_idx])
            ref_hashes_matched.add(ref_hex_list[r_idx])

    direct_count = len(matched_files)

    # Folder expansion
    if expand_folders and matched_files:
        for t_path in list(matched_files.keys()):
            t_parent = str(Path(t_path).parent)
            if t_parent not in matched_folders:
                matched_folders.add(t_parent)
                dist, ref_file = matched_files[t_path]
                for sib_path, _ in target_folder_map[t_parent]:
                    if sib_path not in matched_files:
                        matched_files[sib_path] = (dist, ref_file)
        info(f"  After expansion: {len(matched_files)} ({len(matched_files) - direct_count} siblings)")

    matches = sorted(
        [(t, d, r) for t, (d, r) in matched_files.items()],
        key=lambda x: x[1]
    )
    no_match = [t for t in filtered_target if t not in matched_files]

    # Unmatched refs
    unmatched_refs = []
    for h, files in ref_unique.items():
        if h not in ref_hashes_matched:
            unmatched_refs.extend(files)

    print()
    success(f"Found {len(matches)} matching target images")
    info(f"  Non-matching: {len(no_match)}")
    info(f"  Ref coverage: {len(ref_hashes) - len(unmatched_refs)}/{len(ref_hashes)}")
    if unmatched_refs:
        warn(f"  {len(unmatched_refs)} reference images had no match")

    if not matches:
        warn("No matches. Try a higher threshold."); return

    # Preview
    show_n = min(30, len(matches))
    if RICH:
        table = Table(title=f"Top {show_n} Matches")
        table.add_column("#", style="dim", width=4)
        table.add_column("Dist", style="bold cyan", width=6)
        table.add_column("Target", style="white")
        table.add_column("Closest Ref", style="dim")
        for i, (t, d, r) in enumerate(matches[:show_n], 1):
            s = "green" if d <= 2 else "yellow" if d <= 5 else "red"
            table.add_row(str(i), f"[{s}]{d}[/]", Path(t).name, Path(r).name)
        console.print(table)

    # Output
    print()
    action = ask("Action: (c)opy / (m)ove / (s)eparate matched+unmatched / (r)eport / (n)one",
                 default="c").lower()

    if action == "n":
        return

    out_dir = ask("Output directory", default="folder_match_results")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if action in ("c", "m"):
        matched_dir = out_path / "matched"
        matched_dir.mkdir(exist_ok=True)
        op = shutil.copy2 if action == "c" else shutil.move
        op_name = "Copying" if action == "c" else "Moving"

        done, errs = 0, 0
        for t_path, dist, _ in tqdm(matches, desc=op_name, ncols=80):
            src = Path(t_path)
            dst = matched_dir / src.name
            if dst.exists():
                dst = matched_dir / f"{src.stem}_d{dist}{src.suffix}"
            try:
                if src.exists():
                    op(str(src), str(dst)); done += 1
                else:
                    errs += 1
            except Exception:
                errs += 1
        success(f"{op_name}: {done} files -> {matched_dir}/")
        if errs:
            warn(f"  {errs} failed")

    elif action == "s":
        matched_dir = out_path / "matched"
        unmatched_dir = out_path / "unmatched"
        matched_dir.mkdir(exist_ok=True)
        unmatched_dir.mkdir(exist_ok=True)

        use_copy = ask("Use (c)opy or (m)ove?", default="c").lower() == "c"
        op = shutil.copy2 if use_copy else shutil.move

        done_m, done_u, errs = 0, 0, 0
        for t_path, dist, _ in tqdm(matches, desc="Matched", ncols=80):
            src = Path(t_path)
            dst = matched_dir / src.name
            if dst.exists():
                dst = matched_dir / f"{src.stem}_d{dist}{src.suffix}"
            try:
                if src.exists():
                    op(str(src), str(dst)); done_m += 1
                else:
                    errs += 1
            except Exception:
                errs += 1

        for t_path in tqdm(no_match, desc="Unmatched", ncols=80):
            src = Path(t_path)
            dst = unmatched_dir / src.name
            if dst.exists():
                dst = unmatched_dir / f"{src.stem}_dup{src.suffix}"
            try:
                if src.exists():
                    op(str(src), str(dst)); done_u += 1
                else:
                    errs += 1
            except Exception:
                errs += 1

        success(f"Matched: {done_m}, Unmatched: {done_u}")
        if errs:
            warn(f"  {errs} failed")

    elif action == "r":
        report = {
            "reference_folder": str(ref_folder),
            "target_folder": str(target_folder),
            "hash_size": hash_size, "hamming_threshold": hamming_thresh,
            "total_reference": len(ref_hashes),
            "unique_ref_hashes": len(ref_hex_list),
            "total_target": len(target_hashes),
            "filtered_target": len(filtered_target),
            "total_matches": len(matches),
            "total_non_matches": len(no_match),
            "unmatched_refs": [Path(p).name for p in unmatched_refs],
            "matches": [{"target": t, "distance": d, "closest_ref": r}
                        for t, d, r in matches]
        }
        rpt_file = out_path / "match_report.json"
        with open(rpt_file, "w") as f:
            json.dump(report, f, indent=2)
        success(f"Report saved to {rpt_file}")


# =========================================================================
#  [6] Multi-folder classify
# =========================================================================

def multi_classify():
    """Classify target images into multiple reference categories."""
    print("\n-- Multi-Folder Classify --\n")

    num_folders = ask_int("How many reference categories?", default=3)
    if not num_folders or num_folders < 2:
        error("Need at least 2 categories"); return

    ref_folders = {}
    for i in range(1, num_folders + 1):
        print()
        fp = ask(f"Reference folder {i} path")
        if not fp or not Path(fp).is_dir():
            error(f"Invalid path: {fp}"); return
        label = ask("  Label", default=Path(fp).name)
        if label in ref_folders:
            error(f"Duplicate label '{label}'"); return
        ref_folders[label] = Path(fp).resolve()

    print()
    target_path = ask("Target folder (images to classify)")
    if not target_path or not Path(target_path).is_dir():
        error("Invalid target folder"); return
    target_folder = Path(target_path).resolve()

    # Pre-scan
    print()
    info("== Pre-Scan ==")
    total_ref = 0
    ref_counts = {}
    for label, folder in ref_folders.items():
        n = len(get_images(folder))
        ref_counts[label] = n
        total_ref += n
        info(f"  {label:20s} -> {n:5d} images")

    target_images = get_images(target_folder)
    target_subfolders = set()
    for img in target_images:
        p = img.parent.resolve()
        if p != target_folder:
            target_subfolders.add(p)

    print()
    info(f"Target: {len(target_images)} images")
    info(f"Total ref: {total_ref} across {len(ref_folders)} categories")

    if not target_images:
        error("No target images!"); return

    hamming_thresh = ask_int("Hamming threshold (above -> 'unmatched')", default=DEFAULT_HAMMING)
    hash_size = ask_int("Hash size", default=DEFAULT_HASH_SIZE)

    expand_folders = False
    if target_subfolders:
        info(f"Target has {len(target_subfolders)} subfolders.")
        expand_folders = ask_yes("Enable folder expand?", default=True)

    if not ask_yes("\nProceed?", default=True):
        return

    # Hash all references
    all_ref_hex = []
    all_ref_labels = []
    all_ref_files = []

    for label, folder in ref_folders.items():
        print()
        info(f"=== Hashing '{label}' ===")
        hashes = hash_folder(folder, hash_size)
        if not hashes:
            continue
        seen = set()
        for fp, h in hashes.items():
            if h not in seen:
                seen.add(h)
                all_ref_hex.append(h)
                all_ref_labels.append(label)
                all_ref_files.append(fp)

    if not all_ref_hex:
        error("No reference images hashed!"); return
    info(f"\nTotal unique ref hashes: {len(all_ref_hex)}")

    print()
    info("=== Hashing target ===")
    target_hashes = hash_folder(target_folder, hash_size)
    if not target_hashes:
        return

    target_folder_map = defaultdict(list)
    for t_path, t_hash in target_hashes.items():
        target_folder_map[str(Path(t_path).parent)].append((t_path, t_hash))

    # Vectorized matching
    target_paths = list(target_hashes.keys())
    target_hex = [target_hashes[p] for p in target_paths]

    t0 = time.time()
    ref_matrix = build_hash_matrix(all_ref_hex)
    target_matrix = build_hash_matrix(target_hex)
    info(f"  {ref_matrix.shape[0]} x {target_matrix.shape[0]} = {ref_matrix.shape[0] * target_matrix.shape[0]:,} comparisons")

    best_ref_idx, best_dist = vectorized_hamming_best(ref_matrix, target_matrix, hamming_thresh)
    info(f"  Done in {time.time() - t0:.2f}s")

    # Assign categories
    classified = {}
    classified_folders = {}

    for t_idx in range(len(target_paths)):
        dist = int(best_dist[t_idx])
        if dist <= hamming_thresh:
            r_idx = int(best_ref_idx[t_idx])
            classified[target_paths[t_idx]] = (all_ref_labels[r_idx], dist, all_ref_files[r_idx])

    direct_count = len(classified)

    if expand_folders and classified:
        for t_path in list(classified.keys()):
            t_parent = str(Path(t_path).parent)
            if t_parent not in classified_folders:
                label, dist, ref_file = classified[t_path]
                classified_folders[t_parent] = label
                for sib, _ in target_folder_map[t_parent]:
                    if sib not in classified:
                        classified[sib] = (label, dist, ref_file)

    unmatched = [(p, int(best_dist[i])) for i, p in enumerate(target_paths) if p not in classified]

    # Summary
    cat_counts = defaultdict(int)
    for _, (label, _, _) in classified.items():
        cat_counts[label] += 1

    print()
    success("Classification Results:")
    print()

    if RICH:
        table = Table(title="Category Breakdown")
        table.add_column("Category", style="bold white")
        table.add_column("Reference", style="dim", justify="right")
        table.add_column("Matched", style="bold cyan", justify="right")
        max_c = max(cat_counts.values()) if cat_counts else 1
        for label in ref_folders:
            c = cat_counts.get(label, 0)
            bar = "=" * max(1, int(c / max_c * 40))
            table.add_row(label, str(ref_counts.get(label, 0)), f"{c}  {bar}")
        table.add_row("UNMATCHED", "", str(len(unmatched)))
        table.add_row("TOTAL", str(total_ref), str(len(target_hashes)))
        console.print(table)
    else:
        for label in ref_folders:
            c = cat_counts.get(label, 0)
            print(f"  {label:20s}: {c:6d} matched  (ref: {ref_counts.get(label, 0)})")
        print(f"  {'UNMATCHED':20s}: {len(unmatched):6d}")
        print(f"  {'TOTAL':20s}: {len(target_hashes):6d}")

    # Output
    print()
    action = ask("Action: (c)opy / (m)ove / (r)eport / (n)one", default="c").lower()
    if action == "n":
        return

    out_dir = ask("Output directory", default="classified_output")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    include_unmatched = ask_yes("Include unmatched in 'unmatched' folder?", default=True)

    if action in ("c", "m"):
        op = shutil.copy2 if action == "c" else shutil.move
        op_name = "Copying" if action == "c" else "Moving"

        for label in ref_folders:
            (out_path / label).mkdir(exist_ok=True)
        if include_unmatched:
            (out_path / "unmatched").mkdir(exist_ok=True)

        done, errs = 0, 0
        for t_path, (label, dist, _) in tqdm(classified.items(), desc=op_name, ncols=80):
            src = Path(t_path)
            dst = out_path / label / src.name
            if dst.exists():
                dst = out_path / label / f"{src.stem}_d{dist}{src.suffix}"
            try:
                if src.exists():
                    op(str(src), str(dst)); done += 1
                else:
                    errs += 1
            except Exception:
                errs += 1

        um_done = 0
        if include_unmatched:
            for t_path, _ in tqdm(unmatched, desc="Unmatched", ncols=80):
                src = Path(t_path)
                dst = out_path / "unmatched" / src.name
                if dst.exists():
                    dst = out_path / "unmatched" / f"{src.stem}_dup{src.suffix}"
                try:
                    if src.exists():
                        op(str(src), str(dst)); um_done += 1
                    else:
                        errs += 1
                except Exception:
                    errs += 1

        print()
        success(f"{op_name} complete!")
        for label in ref_folders:
            d = out_path / label
            info(f"  {label:20s}: {len(list(d.iterdir())) if d.exists() else 0} files")
        if include_unmatched:
            d = out_path / "unmatched"
            info(f"  {'unmatched':20s}: {len(list(d.iterdir())) if d.exists() else 0} files")

    elif action == "r":
        report = {
            "categories": {l: str(f) for l, f in ref_folders.items()},
            "target_folder": str(target_folder),
            "hash_size": hash_size, "hamming_threshold": hamming_thresh,
            "total_target": len(target_hashes),
            "classified": len(classified), "unmatched": len(unmatched),
            "per_category": {l: cat_counts.get(l, 0) for l in ref_folders},
            "results": [{"target": t, "category": l, "distance": d, "ref": r}
                        for t, (l, d, r) in classified.items()]
        }
        rpt_file = out_path / "classification_report.json"
        with open(rpt_file, "w") as f:
            json.dump(report, f, indent=2)
        success(f"Report saved to {rpt_file}")


# =========================================================================
#  [7] Cross-folder overlap
# =========================================================================

def cross_folder_overlap():
    """Find images that are similar across multiple folders (cross-contamination)."""
    print("\n-- Cross-Folder Overlap --\n")

    num_folders = ask_int("How many folders to compare?", default=3)
    if not num_folders or num_folders < 2:
        error("Need at least 2 folders"); return

    folders = {}
    for i in range(1, num_folders + 1):
        fp = ask(f"Folder {i} path")
        if not fp or not Path(fp).is_dir():
            error(f"Invalid: {fp}"); return
        label = ask("  Label", default=Path(fp).name)
        if label in folders:
            error(f"Duplicate label '{label}'"); return
        folders[label] = Path(fp).resolve()

    print()
    hamming_thresh = ask_int("Hamming threshold for overlap", default=DEFAULT_HAMMING)
    hash_size = ask_int("Hash size", default=DEFAULT_HASH_SIZE)

    # Hash all folders
    folder_hashes = {}
    folder_hex_lists = {}
    folder_hex_files = {}
    folder_hex_to_files = {}

    for label, folder in folders.items():
        print()
        info(f"=== Hashing '{label}' ===")
        hashes = hash_folder(folder, hash_size)
        if not hashes:
            continue
        folder_hashes[label] = hashes

        hex_map = defaultdict(list)
        for fp, h in hashes.items():
            hex_map[h].append(fp)
        folder_hex_to_files[label] = hex_map
        folder_hex_lists[label] = list(hex_map.keys())
        folder_hex_files[label] = [hex_map[h][0] for h in folder_hex_lists[label]]

    labels = list(folder_hashes.keys())
    if len(labels) < 2:
        error("Need 2+ folders with images"); return

    print()
    info("== Summary ==")
    for label in labels:
        info(f"  {label:20s}: {len(folder_hashes[label]):5d} images ({len(folder_hex_lists[label])} unique)")

    pairs = [(labels[i], labels[j]) for i in range(len(labels)) for j in range(i+1, len(labels))]
    info(f"\nComparing {len(pairs)} pairs")

    if not ask_yes("Proceed?", default=True):
        return

    # Compare all pairs
    all_overlaps = {}
    total_overlap_images = set()

    for pair_idx, (la, lb) in enumerate(pairs, 1):
        info(f"\n-- Pair {pair_idx}/{len(pairs)}: {la} <-> {lb} --")

        hex_a = folder_hex_lists[la]
        hex_b = folder_hex_lists[lb]

        mat_a = build_hash_matrix(hex_a)
        mat_b = build_hash_matrix(hex_b)

        info(f"  {len(hex_a)} x {len(hex_b)} = {len(hex_a)*len(hex_b):,} pairs")

        t0 = time.time()
        best_a_idx, best_a_dist = vectorized_hamming_best(mat_a, mat_b, hamming_thresh)

        overlaps = []
        for b_idx in range(len(hex_b)):
            dist = int(best_a_dist[b_idx])
            if dist <= hamming_thresh:
                a_idx = int(best_a_idx[b_idx])
                a_hash, b_hash = hex_a[a_idx], hex_b[b_idx]
                for fa in folder_hex_to_files[la][a_hash]:
                    for fb in folder_hex_to_files[lb][b_hash]:
                        overlaps.append((fa, fb, dist))
                        total_overlap_images.update([fa, fb])

        all_overlaps[(la, lb)] = overlaps
        elapsed = time.time() - t0

        if overlaps:
            dists = [o[2] for o in overlaps]
            warn(f"  OVERLAP: {len(overlaps)} pairs, dist {min(dists)}-{max(dists)}, "
                 f"exact={sum(1 for d in dists if d==0)} ({elapsed:.2f}s)")
        else:
            success(f"  Clean ({elapsed:.2f}s)")

    # Overall summary
    print("\n")
    info("===================== OVERLAP SUMMARY =====================")
    print()

    if RICH:
        table = Table(title="Cross-Folder Overlaps")
        table.add_column("Folder A", style="bold white")
        table.add_column("Folder B", style="bold white")
        table.add_column("Pairs", style="bold cyan", justify="right")
        table.add_column("Exact", style="green", justify="right")
        table.add_column("Status")
        for (la, lb), ovl in all_overlaps.items():
            exact = sum(1 for _, _, d in ovl if d == 0)
            st = "[red]CONTAMINATED[/]" if ovl else "[green]Clean[/]"
            table.add_row(la, lb, str(len(ovl)), str(exact), st)
        console.print(table)
    else:
        for (la, lb), ovl in all_overlaps.items():
            exact = sum(1 for _, _, d in ovl if d == 0)
            st = "CONTAMINATED" if ovl else "Clean"
            print(f"  {la:15s} <-> {lb:15s}: {len(ovl):5d} pairs  (exact: {exact})  {st}")

    total_pairs = sum(len(v) for v in all_overlaps.values())
    print()
    info(f"Total overlap pairs: {total_pairs}")
    info(f"Images involved: {len(total_overlap_images)}")

    if total_pairs == 0:
        success("All folders are clean!"); return

    # Sample display
    if ask_yes("Show sample overlaps?", default=True):
        for (la, lb), ovl in all_overlaps.items():
            if not ovl:
                continue
            print()
            info(f"-- {la} <-> {lb} (top 10) --")
            for fa, fb, d in sorted(ovl, key=lambda x: x[2])[:10]:
                print(f"  dist={d:3d}  {Path(fa).name}  <->  {Path(fb).name}")

    # Output
    print()
    action = ask("Action: (c)opy / (m)ove overlaps / (r)eport / (n)one", default="c").lower()
    if action == "n":
        return

    out_dir = ask("Output directory", default="overlap_results")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if action in ("c", "m"):
        op = shutil.copy2 if action == "c" else shutil.move
        op_name = "Copying" if action == "c" else "Moving"
        done, errs = 0, 0

        for (la, lb), ovl in all_overlaps.items():
            if not ovl:
                continue
            pair_dir = out_path / f"{la}_x_{lb}"
            side_a = pair_dir / f"from_{la}"
            side_b = pair_dir / f"from_{lb}"
            side_a.mkdir(parents=True, exist_ok=True)
            side_b.mkdir(parents=True, exist_ok=True)

            seen_a, seen_b = set(), set()
            for fa, fb, d in ovl:
                if fa not in seen_a:
                    seen_a.add(fa)
                    src = Path(fa)
                    dst = side_a / f"d{d:03d}_{src.name}"
                    if dst.exists():
                        dst = side_a / f"d{d:03d}_{src.stem}_{hash(fa)%9999}{src.suffix}"
                    try:
                        if src.exists():
                            op(str(src), str(dst)); done += 1
                    except Exception:
                        errs += 1

                if fb not in seen_b:
                    seen_b.add(fb)
                    src = Path(fb)
                    dst = side_b / f"d{d:03d}_{src.name}"
                    if dst.exists():
                        dst = side_b / f"d{d:03d}_{src.stem}_{hash(fb)%9999}{src.suffix}"
                    try:
                        if src.exists():
                            op(str(src), str(dst)); done += 1
                    except Exception:
                        errs += 1

        success(f"{op_name}: {done} files -> {out_path}/")
        if errs:
            warn(f"  {errs} failed")

    elif action == "r":
        report = {
            "folders": {l: str(f) for l, f in folders.items()},
            "hash_size": hash_size, "hamming_threshold": hamming_thresh,
            "total_pairs": total_pairs, "images_involved": len(total_overlap_images),
            "pairs": {}
        }
        for (la, lb), ovl in all_overlaps.items():
            report["pairs"][f"{la}_x_{lb}"] = {
                "count": len(ovl),
                "exact": sum(1 for _, _, d in ovl if d == 0),
                "overlaps": [{"a": a, "b": b, "dist": d} for a, b, d in ovl]
            }
        rpt_file = out_path / "overlap_report.json"
        with open(rpt_file, "w") as f:
            json.dump(report, f, indent=2)
        success(f"Report saved to {rpt_file}")


# =========================================================================
#  [8] Compute & cache hashes
# =========================================================================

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


# =========================================================================
#  [9] Cache stats
# =========================================================================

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


# =========================================================================
#  Main
# =========================================================================

def main():
    banner()

    dispatch = {
        "1": search_similar,
        "2": find_duplicates,
        "3": cluster_images,
        "4": similarity_sort,
        "5": match_folders,
        "6": multi_classify,
        "7": cross_folder_overlap,
        "8": precompute_hashes,
        "9": cache_stats,
    }

    while True:
        print()
        choice = ask("Choose [0-9]", default="0")

        if choice == "0":
            print("\nBye!\n")
            break
        elif choice in dispatch:
            dispatch[choice]()
        else:
            warn("Invalid choice. Enter 0-9.")

        print("\n" + "-" * 60)
        banner()


if __name__ == "__main__":
    main()
