"""Immutable, byte-addressed artifacts; MV2 stores references, never attachment bytes."""

from __future__ import annotations

import fcntl
import hashlib
import os
import re
import tempfile
from pathlib import Path

MEDIA_TYPES = {
    ".json": "application/json",
    ".cif": "chemical/x-mmcif",
    ".pdb": "chemical/x-pdb",
    ".fasta": "text/x-fasta",
    ".a3m": "text/x-a3m",
    ".npy": "application/x-npy",
    ".npz": "application/x-npz",
}
ALIASES = {".mmcif": ".cif", ".fa": ".fasta"}


def validate_reference(ref):
    if not isinstance(ref, dict):
        raise ValueError("Invalid blob reference")
    if "data" in ref:
        raise ValueError("Legacy embedded attachments are unsupported; explicit migration required")
    if (
        ref.get("storage") != "sha256-blob-v1"
        or not re.fullmatch(r"[0-9a-f]{64}", str(ref.get("sha256", "")))
        or type(ref.get("size")) is not int
        or ref["size"] < 0
        or ref.get("suffix") not in MEDIA_TYPES
        or ref.get("media_type") != MEDIA_TYPES.get(ref.get("suffix"))
        or not isinstance(ref.get("role"), str)
        or not ref["role"]
    ):
        raise ValueError("Invalid blob reference")


def fsync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class BlobStore:
    def __init__(self, root):
        self.root = Path(root).absolute()

    def _safe(self, path):
        # Reject symlinks in the store, including directories, before reading/writing.
        for part in (path, *path.parents):
            if part.is_symlink():
                raise ValueError("Blob path is a symlink")
        if not path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("Blob path escapes store")
        return path

    def resolve(self, ref):
        validate_reference(ref)
        sha = ref["sha256"]
        path = self._safe(self.root / "sha256" / sha[:2] / (sha + ref["suffix"]))
        with path.open("rb") as stream:
            if os.fstat(stream.fileno()).st_size != ref["size"]:
                raise ValueError("Blob size mismatch")
            actual = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                actual.update(chunk)
        if actual.hexdigest() != sha:
            raise ValueError("Blob checksum mismatch")
        return path

    def put(self, raw, *, suffix, role="artifact"):
        suffix = ALIASES.get(suffix.lower(), suffix.lower())
        if suffix not in MEDIA_TYPES:
            raise ValueError("Unsupported blob format")
        sha = hashlib.sha256(raw).hexdigest()
        ref = dict(
            storage="sha256-blob-v1",
            sha256=sha,
            size=len(raw),
            suffix=suffix,
            media_type=MEDIA_TYPES[suffix],
            role=role,
        )
        validate_reference(ref)
        self._safe(self.root)
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        lock = self._safe(self.root / ".writer.lock")
        with lock.open("a") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX)
            folder = self._safe(self.root / "sha256" / sha[:2])
            folder.mkdir(parents=True, exist_ok=True, mode=0o700)
            existing = list(folder.glob(sha + ".*"))
            if existing:
                if len(existing) != 1:
                    raise ValueError("Ambiguous blob identity")
                # One byte sequence has one stored file, even for different input suffixes.
                ref.update(suffix=existing[0].suffix, media_type=MEDIA_TYPES.get(existing[0].suffix))
                self.resolve(ref)
                for directory in (folder, folder.parent, self.root, self.root.parent):
                    fsync_directory(directory)
                return ref
            path = self._safe(folder / (sha + suffix))
            fd, tmp = tempfile.mkstemp(dir=folder, prefix=".pending-")
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(raw)
                    stream.flush()
                    os.fchmod(stream.fileno(), 0o444)
                    os.fsync(stream.fileno())
                # Publish without replacing any existing inode.
                os.link(tmp, path)
                os.unlink(tmp)
                # Persist every newly created directory entry before MV2 may commit a reference.
                for directory in (folder, folder.parent, self.root, self.root.parent):
                    fsync_directory(directory)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
            return ref
