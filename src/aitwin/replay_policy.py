"""Test inclusive spans against a sorted, disjoint replay policy snapshot."""

from bisect import bisect_right


def overlaps_block(blocks, first, last):
    if first > last:
        return False
    index = bisect_right(blocks, (last, 2**64)) - 1
    return index >= 0 and first <= blocks[index][1]
