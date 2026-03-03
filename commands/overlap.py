"""
[7] Cross-folder overlap — detect contamination / duplicates across folders.
"""

import json
import time
import shutil
from pathlib import Path
from collections import defaultdict

from ..ui import (
    info, warn, error, success, ask, ask_int, ask_yes,
    RICH, console,
)
from ..config import DEFAULT_HAMMING, DEFAULT_HASH_SIZE
from ..hashing import hash_folder
from ..hamming import build_hash_matrix, vectorized_hamming_best

try:
    from rich.table import Table
except ImportError:
    Table = None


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

    if RICH and Table:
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
