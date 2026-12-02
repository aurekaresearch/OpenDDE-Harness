"""Text measurement that holds across languages."""

from __future__ import annotations

__all__ = ["ascii_width"]

import unicodedata


def ascii_width(text: str) -> int:
    """Return the length of ``text`` in ASCII-equivalent units: East Asian wide characters count 2, the rest 1.

    One yardstick for every language: 200 units read as one or two short sentences in English and in CJK alike.
    """
    return sum(2 if unicodedata.east_asian_width(char) in ("W", "F") else 1 for char in text)
