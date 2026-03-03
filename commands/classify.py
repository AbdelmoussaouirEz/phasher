"""
[6] Multi-folder classify — sort target images into multiple named categories.
"""

import json
import shutil
from pathlib import Path
from collections import defaultdict
import time

from tqdm import tqdm

from ..ui import (
    info, warn, error, success, ask, ask_int, ask_yes,
    get_images, RICH, console,
)
from ..config import DEFAULT_HAMMING, DEFAULT_HASH_SIZE
from ..hashing import hash_folder
from ..hamming import build_hash_matrix, vectorized_hamming_best

try:
    from rich.table import Table
except ImportError:
    Table = None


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

    if RICH and Table:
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
