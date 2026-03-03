"""
Vectorized Hamming distance engine.

Packs perceptual hashes into uint64 matrices and runs
XOR + byte-level popcount entirely in NumPy's C layer.
No I/O, no side effects — pure math.
"""

import numpy as np
import imagehash


# ------------------------------------------------------------------
#  Popcount lookup table (0-255)
# ------------------------------------------------------------------

def _popcount_table():
    tbl = np.zeros(256, dtype=np.int32)
    for i in range(256):
        tbl[i] = bin(i).count('1')
    return tbl

POPCOUNT_TABLE = _popcount_table()


# ------------------------------------------------------------------
#  Hash ↔ matrix conversions
# ------------------------------------------------------------------

def hex_to_uint64_array(hex_str: str) -> np.ndarray:
    """Convert hex hash string -> array of uint64 for fast XOR."""
    padded = hex_str.zfill((len(hex_str) + 15) // 16 * 16)
    chunks = [padded[i:i+16] for i in range(0, len(padded), 16)]
    return np.array([int(c, 16) for c in chunks], dtype=np.uint64)


def build_hash_matrix(hex_list: list) -> np.ndarray:
    """Stack list of hex strings into a 2-D uint64 matrix."""
    return np.stack([hex_to_uint64_array(h) for h in hex_list])


# ------------------------------------------------------------------
#  Distance computations
# ------------------------------------------------------------------

def vectorized_hamming_1_vs_n(ref_row: np.ndarray,
                              target_matrix: np.ndarray) -> np.ndarray:
    """Hamming distance of one ref hash against every row in target_matrix.
    Returns int32 array of length n_target."""
    xor = np.bitwise_xor(ref_row, target_matrix)
    return POPCOUNT_TABLE[xor.view(np.uint8)].reshape(
        target_matrix.shape[0], -1
    ).sum(axis=1)


def vectorized_hamming_best(ref_matrix: np.ndarray,
                            target_matrix: np.ndarray,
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
            dists = POPCOUNT_TABLE[xor.view(np.uint8)].reshape(
                chunk.shape[0], -1
            ).sum(axis=1)
            mask = dists < best_dist[start:end]
            best_dist[start:end] = np.where(mask, dists, best_dist[start:end])
            best_ref_idx[start:end] = np.where(
                mask, r_idx, best_ref_idx[start:end]
            )

    return best_ref_idx, best_dist


def vectorized_pairwise_below(hash_matrix: np.ndarray,
                              threshold: int) -> list:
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
