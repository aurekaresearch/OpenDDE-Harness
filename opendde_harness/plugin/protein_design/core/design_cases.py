"""Shared design-feedback helpers for protein design."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def recurring_offender_ids(value: Any) -> list[str]:
    if not isinstance(value, Mapping):
        return []

    def count(item: tuple[Any, Any]) -> float:
        try:
            return float(item[1])
        except (TypeError, ValueError):
            return 0.0

    return [
        f"{str(key).rsplit(':', 1)[0]}:{int(str(key).rsplit(':', 1)[1]) + 1}"
        for key, _value in sorted(
            value.items(),
            key=lambda item: (-count(item), str(item[0])),
        )
    ]
