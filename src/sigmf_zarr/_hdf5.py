"""Bounded reads from untrusted HDF5 datasets.

HDF5's deflate filter enlarges its output buffer until the compressed stream
ends, so one small chunk can inflate to gigabytes. Readers in this module
accept only the gzip (deflate), shuffle, and Fletcher-32 filters. A dataset
that uses gzip is read one raw chunk at a time, and this module undoes its
filters itself, inflating at most one byte past the size that the chunk must
decode to. Other datasets are read through HDF5, because shuffle and
Fletcher-32 never enlarge a chunk.
"""

from __future__ import annotations

import numpy as np

_FLETCHER32_BLOCK_WORDS = 1 << 20
"""Number of 16-bit words checksummed per NumPy operation."""


def _fold_checksum(total: int, *, positive: bool) -> int:
    """Reduce a Fletcher-32 sum to HDF5's 16-bit representation.

    HDF5 adds carries back into the low 16 bits, which preserves the sum modulo
    65535 and maps a positive multiple of 65535 to `0xffff`.

    Args:
        total: Sum, exact or reduced modulo 65535.
        positive: Whether the exact sum is positive.

    Returns:
        Sum in the range HDF5 produces.
    """
    return (total - 1) % 0xFFFF + 1 if positive else 0


def fletcher32(data: bytes) -> int:
    """Return HDF5's Fletcher-32 checksum of a byte string.

    HDF5 sums big-endian 16-bit words, padding an odd final byte with a zero
    low byte. The second sum adds every prefix of the first, so word `i` of `n`
    contributes `n - i` times.

    Args:
        data: Checksummed bytes.

    Returns:
        Checksum as HDF5 computes it.
    """
    words = np.frombuffer(data, dtype=">u2", count=len(data) // 2)
    count = len(words) + len(data) % 2
    first = 0
    second = 0
    for begin in range(0, len(words), _FLETCHER32_BLOCK_WORDS):
        block = words[begin : begin + _FLETCHER32_BLOCK_WORDS].astype(
            np.uint64
        )
        # Reduce the weights so that one block's dot product fits in 64 bits.
        weights = np.arange(
            count - begin, count - begin - len(block), -1, dtype=np.uint64
        )
        first += int(block.sum())
        second += int(np.dot(block, weights % 0xFFFF))
    if len(data) % 2:
        first += data[-1] << 8
        second += data[-1] << 8
    positive = first > 0
    return _fold_checksum(second, positive=positive) << 16 | _fold_checksum(
        first, positive=positive
    )


__all__ = ["fletcher32"]
