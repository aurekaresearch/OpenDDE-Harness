"""Strict serialization shared by MV2 records and biological adapters."""

import hashlib
import json
import os
import re
import tempfile
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

from .blobs import fsync_directory


def timestamp(value=None):
    dt = datetime.now(timezone.utc) if value is None else datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("Timestamps must include a timezone")
    return dt.astimezone(timezone.utc).isoformat(timespec="microseconds")


def canonical(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    )


def sequence_text(value):
    if not isinstance(value, str):
        raise ValueError("sequence must be a string")
    value = "".join(value.split()).upper()
    if not value or not re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWYBXZJUO]+", value):
        raise ValueError("Expected an amino-acid sequence without gaps or stop symbols")
    return value


HASH_SCHEME = "canonical-json-sha256-v1"


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


# ---- durable_json: atomic local receipts ----


def write_json(path, value):
    path = Path(path)
    raw = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".receipt-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        fsync_directory(path.parent)
        fsync_directory(path.parent.parent)
    finally:
        if os.path.exists(name):
            os.unlink(name)


# ---- provider_receipts: JSON-safe provider objects ----


def json_value(value):
    if is_dataclass(value) and not isinstance(value, type):
        return json_value(asdict(value))
    if isinstance(value, Enum):
        return json_value(value.value)
    if hasattr(value, "model_dump"):
        return json_value(value.model_dump(mode="json"))
    if isinstance(value, dict):
        return {k: json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported provider receipt type: {type(value).__name__}")
