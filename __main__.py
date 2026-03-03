#!/usr/bin/env python3
"""
Entry point for `python -m phasher`.
"""

from .ui import banner, ask, warn
from .commands.search import search_similar
from .commands.duplicates import find_duplicates
from .commands.cluster import cluster_images
from .commands.sort import similarity_sort
from .commands.match import match_folders
from .commands.classify import multi_classify
from .commands.overlap import cross_folder_overlap
from .commands.cache import precompute_hashes, cache_stats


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
