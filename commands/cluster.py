"""
[3] Cluster images — group all images in a folder by pHash similarity.
"""

import json
import shutil
from pathlib import Path
from collections import defaultdict

from tqdm import tqdm

from ..ui import info, warn, success, error, ask, ask_int, RICH, console
from ..config import DEFAULT_HAMMING, DEFAULT_HASH_SIZE
from ..hashing import hash_folder
from ..hamming import build_hash_matrix, vectorized_pairwise_below
from ..union_find import UnionFind

try:
    from rich.table import Table
except ImportError:
    Table = None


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
    uf = UnionFind(n)

    close_pairs = vectorized_pairwise_below(mat, hamming_thresh)
    for i, j, _ in close_pairs:
        uf.union(i, j)

    clusters_map = defaultdict(list)
    for idx in range(n):
        root = uf.find(idx)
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
    if show_count > 0 and RICH and Table:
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
