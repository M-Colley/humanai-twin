"""Identify approved Aria capture ranges without loading a recording reader."""

from hashlib import sha256

_SPAN_DOMAIN = b"aitwin/aria-vrs/replay-span/v1\x00"


def replay_key(source, first, last):
    """Return the original Aria ingest key for an inclusive device-time range."""
    endpoints = first.to_bytes(8, "big") + last.to_bytes(8, "big")
    return sha256(_SPAN_DOMAIN + source + endpoints).digest()


def coverage_microseconds(first, last):
    """Round an inclusive capture end up relative to the stored floored start."""
    if first == last:
        return 0
    return (last + 999) // 1000 - first // 1000
