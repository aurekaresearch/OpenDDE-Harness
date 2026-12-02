"""Single-writer MV2 archive backed by the protea-mv2 native extension."""

from __future__ import annotations

import base64
import fcntl
import hashlib
import json
import logging
import os
import re
import threading
import time
import zlib
from pathlib import Path

from ..utils.constants import MV2_RECORD_MAX_BYTES
from .blobs import fsync_directory
from .serialization import canonical
from .serialization import digest as digest

# A just-committed frame can be briefly invisible to the reader that wrote it. Wait
# on a deadline; verification waits longer because a false "uncertain" latches writes.
FRAME_READ_SECONDS = 0.3
FRAME_VERIFY_SECONDS = 2.0
FRAME_VISIBILITY_DELAY = 0.02
INDEX_CACHE_NAME = ".index-cache.json"
INDEX_CACHE_VERSION = 1


def safe_id(value):
    if (
        not isinstance(value, str)
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:@-]{0,199}", value)
        or value in {".", ".."}
    ):
        raise ValueError("Invalid memory identifier")
    return value


class ArchiveWriteUncertain(RuntimeError):
    """Reopen the archive to determine which immutable frames survived."""


class ArchiveFrameNotVisible(RuntimeError):
    """A frame was committed but stays unreadable; distinguish from corrupt content."""


class ArchiveUnreadable(RuntimeError):
    """The native index cannot be enumerated; the archive needs repair, not a retry."""


class MV2Archive:
    schema = "protea-mv2-record-v1"
    searchable_kinds = frozenset({"memory"})

    def __init__(self, root, *, embedder):
        os.environ["MEMVID_TELEMETRY"] = "0"
        from memvid_sdk import create, use

        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self._lock = threading.RLock()
        self._lease = (self.root / ".writer.lock").open("a")
        self._memory = None
        self._failed = False
        self._rows = {}
        self._by_scope = {}
        self._by_kind = {}
        self._by_session = {}
        self._cache_rows = []
        self._cache_dirty = False
        try:
            fcntl.flock(self._lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            path = self.root / "memory.mv2"
            if path.is_symlink():
                raise ValueError("Archive must not be a symlink")
            self._memory = use("basic", str(path)) if path.exists() else create(str(path), enable_vec=True)
            self._load_index()
        except BaseException:
            try:
                self.close()
            except BaseException:
                logging.getLogger(__name__).exception("Archive cleanup failed during construction")
            raise

    def _cache_path(self):
        return self.root / INDEX_CACHE_NAME

    def _cache_stamp(self):
        """Identity of the native archive a cached index was built from."""
        stats = self._memory.stats()
        return dict(
            version=INDEX_CACHE_VERSION,
            frame_count=stats.get("frame_count"),
            seq_no=stats.get("seq_no"),
            size_bytes=stats.get("size_bytes"),
            embedding_model=self.embedder.model_name,
        )

    def _load_index(self):
        """Enumerate frames once; reuse a verified sidecar to skip per-frame decoding."""
        stamp = self._cache_stamp()
        if self._load_cache(stamp):
            # A cache says nothing about the native time index, and a corrupt one
            # silently drops every later commit; validate it on every load.
            self._timeline(1)
            return
        count = self._memory.stats()["frame_count"]
        for entry in self._timeline(count):
            uri = entry.get("uri", "")
            if not uri.startswith("mv2://protea/"):
                raise ValueError("Archive is not a Protea MV2 archive; migrate explicitly")
            envelope = self._read(uri)
            self._validate(envelope)
            key = self._key(envelope)
            if key in self._rows and self._rows[key] != envelope:
                raise ValueError("Conflicting immutable record")
            self._index_row(key, envelope)
        if len(self._rows) != count:
            raise ValueError("Archive enumeration incomplete; refusing partial recovery")
        self._write_cache(stamp)

    def _timeline(self, count):
        """Enumerate frames; a missing time index is repairable, not fatal."""
        try:
            return self._memory.timeline(limit=max(count, 1))
        except Exception:
            try:
                self._memory.rebuild_time_index()
                return self._memory.timeline(limit=max(count, 1))
            except Exception as rebuild:
                raise ArchiveUnreadable(
                    "Archive time index is missing or invalid and could not be rebuilt; "
                    "run `memvid doctor --rebuild-time-index <file>` before starting the service"
                ) from rebuild

    def _load_cache(self, stamp):
        path = self._cache_path()
        try:
            # A cache that is a symlink or not owner-private is not trustworthy.
            if path.is_symlink() or path.stat().st_mode & 0o077:
                return False
            cached = json.loads(path.read_text())
        except (OSError, ValueError):
            return False
        if not isinstance(cached, dict) or {k: cached.get(k) for k in stamp} != stamp:
            return False
        rows = cached.get("rows")
        if not isinstance(rows, list) or len(rows) != stamp["frame_count"]:
            return False
        if cached.get("rows_sha256") != digest(rows):
            return False
        try:
            for envelope in rows:
                self._validate(envelope)
                self._index_row(self._key(envelope), envelope)
        except (ValueError, KeyError, TypeError):
            self._rows, self._by_scope, self._by_kind, self._by_session = {}, {}, {}, {}
            self._cache_rows = []
            return False
        return True

    def _write_cache(self, stamp):
        path = self._cache_path()
        try:
            temporary = path.with_suffix(".tmp")
            with temporary.open("w", encoding="utf8") as stream:
                json.dump(
                    {**stamp, "rows_sha256": digest(self._cache_rows), "rows": self._cache_rows},
                    stream,
                    ensure_ascii=False,
                )
                stream.flush()
                os.fsync(stream.fileno())
            os.chmod(temporary, 0o600)
            os.replace(temporary, path)
            fsync_directory(self.root)
        except OSError:
            # A cache is an optimisation; never fail a verified load over it.
            logging.getLogger(__name__).warning("Could not write the MV2 index cache", exc_info=True)

    def repair(self):
        """Re-verify the archive from native frames and clear a write latch only if consistent."""
        with self._lock:
            if self._memory is None:
                raise RuntimeError("Archive is closed")
            try:
                # A fresh handle plus an offline index heal recovers from a track that
                # went bad; an archive that still fails verification keeps the latch.
                self._reopen_native()
            except BaseException:
                # Keep the latch set: an unverified archive must not accept writes.
                self._failed = True
                raise
            self._failed = False
            return dict(records=len(self._rows), write_blocked=False)

    @staticmethod
    def scope(owner_type, owner_id):
        if owner_type not in {"user", "agent"}:
            raise ValueError("owner_type must be user or agent")
        return owner_type, safe_id(owner_id)

    @staticmethod
    def _key(row):
        return row["owner_type"], row["owner_id"], row["kind"], row["id"]

    @staticmethod
    def _uri(key):
        return "mv2://protea/" + "/".join(key)

    def _read(self, uri, *, timeout=None):
        """Decode one frame. A missing frame may only be a visibility lag; a bad
        payload or checksum is real corruption and is never retried."""
        frame = self._frame(uri, timeout=FRAME_READ_SECONDS if timeout is None else timeout)
        extra = frame.get("extra_metadata", {})
        packed = json.loads(extra["protea_payload"])
        decoder = zlib.decompressobj()
        raw = decoder.decompress(base64.b64decode(packed, validate=True), MV2_RECORD_MAX_BYTES + 1)
        if len(raw) > MV2_RECORD_MAX_BYTES or not decoder.eof or decoder.unused_data:
            raise ValueError("Invalid or oversized MV2 payload")
        if hashlib.sha256(raw).hexdigest() != json.loads(extra["protea_sha256"]):
            raise ValueError("MV2 payload checksum mismatch")
        return json.loads(raw)

    def _frame(self, uri, *, timeout=FRAME_READ_SECONDS):
        """A just-committed frame can stay invisible for seconds on a slow mount, so
        the wait is a deadline, not an attempt count. Read-after-write verification
        waits longer: latching a completed commit as uncertain blocks every write."""
        from memvid_sdk import FrameNotFoundError

        deadline = time.monotonic() + timeout
        for attempt in range(1, 1000):
            try:
                return self._memory.frame(uri)
            except FrameNotFoundError as exc:
                if time.monotonic() >= deadline:
                    raise ArchiveFrameNotVisible(
                        f"Frame stayed invisible after {attempt} attempts in {timeout}s: {uri}"
                    ) from exc
                # Ask the engine to publish, then back off before re-reading. Never
                # from a read while a batch's outcome is still uncertain: that could
                # publish a partial batch.
                if not self._failed:
                    try:
                        self._memory.commit()
                    except Exception:
                        logging.getLogger(__name__).debug("Nudge commit failed during frame retry", exc_info=True)
                time.sleep(min(FRAME_VISIBILITY_DELAY * 2 ** (attempt - 1), 0.5))

    def _validate(self, row):
        if row.get("schema") != self.schema:
            raise ValueError("Unsupported Protea record schema")
        from .blobs import validate_reference

        for ref in row.get("record", {}).get("_artifacts", {}).values():
            validate_reference(ref)
        self.scope(row["owner_type"], row["owner_id"])
        safe_id(row["kind"])
        safe_id(row["id"])
        if row.get("embedding_model") != self.embedder.model_name:
            raise ValueError("Embedding identity differs; explicit index rebuild required")

    def _index_row(self, key, envelope):
        self._rows[key] = envelope
        self._by_scope.setdefault(key[:2], {})[key] = envelope
        self._by_kind.setdefault(key[:3], {})[key] = envelope
        session_id = envelope["record"].get("session_id")
        if isinstance(session_id, str):
            self._by_session.setdefault((*key[:3], session_id), {})[key] = envelope
        # Tracked incrementally so writing the cache never rescans the archive.
        self._cache_rows.append(envelope)

    def count(self, owner_type, owner_id, kind=None, *, where=None):
        """Count matching records without serializing them into Python objects."""
        scope = self.scope(owner_type, owner_id)
        with self._lock:
            rows = self._by_kind.get((*scope, safe_id(kind)), {}) if kind is not None else self._by_scope.get(scope, {})
            if where is None:
                return len(rows)
            return sum(1 for v in rows.values() if where(v["record"]))

    def records(
        self, owner_type, owner_id, kind=None, *, where=None, session_id=None, order_key=None, reverse=False, limit=None
    ):
        scope = self.scope(owner_type, owner_id)
        with self._lock:
            if session_id is not None:
                if kind is None:
                    raise ValueError("session_id lookup requires kind")
                rows = self._by_session.get((*scope, safe_id(kind), session_id), {})
            elif kind is not None:
                rows = self._by_kind.get((*scope, safe_id(kind)), {})
            else:
                rows = self._by_scope.get(scope, {})
            # Keep internal references under the archive lock; copy only returned records.
            selected = [(key, v["record"]) for key, v in rows.items() if where is None or where(v["record"])]
            selected = [row for _, row in sorted(selected, key=lambda item: item[0])]
            if order_key is not None:
                selected.sort(key=order_key, reverse=reverse)
            if limit is not None:
                if type(limit) is not int or limit < 0:
                    raise ValueError("limit must be a nonnegative integer")
                selected = selected[:limit]
            return [json.loads(canonical(row)) for row in selected]

    def record_ids(self, owner_type, owner_id, kind, *, where=None, order_key=None, reverse=False):
        """Build a lightweight ordered index without copying record payloads."""
        scope = self.scope(owner_type, owner_id)
        with self._lock:
            rows = self._by_kind.get((*scope, safe_id(kind)), {})
            selected = [v["record"] for _, v in sorted(rows.items()) if where is None or where(v["record"])]
            if order_key is not None:
                selected.sort(key=order_key, reverse=reverse)
            return tuple(row["id"] for row in selected)

    def _check_write(self, key, envelope):
        if self._memory is None:
            raise RuntimeError("Archive is closed")
        if self._failed:
            raise ArchiveWriteUncertain(
                "Previous commit outcome uncertain; call repair() or reopen the service before further writes"
            )
        old = self._rows.get(key)
        if old is not None and canonical(old) != canonical(envelope):
            raise ValueError("Immutable ID reused for different content")
        return old

    def get(self, owner_type, owner_id, kind, ident):
        key = (*self.scope(owner_type, owner_id), safe_id(kind), safe_id(ident))
        with self._lock:
            row = self._rows.get(key)
            return json.loads(canonical(row["record"])) if row else None

    def put(self, owner_type, owner_id, kind, ident, record, *, text):
        return self.put_batch(
            [dict(owner_type=owner_type, owner_id=owner_id, kind=kind, ident=ident, record=record, text=text)]
        )[0]

    def put_batch(self, entries):
        """Persist immutable records in one native commit, then verify every payload."""
        if not isinstance(entries, list) or len(entries) > 1000:
            raise ValueError("Expected a bounded record batch")
        prepared, seen = [], set()
        for entry in entries:
            key = (*self.scope(entry["owner_type"], entry["owner_id"]), safe_id(entry["kind"]), safe_id(entry["ident"]))
            if key in seen:
                raise ValueError("Duplicate record identity in batch")
            seen.add(key)
            envelope = json.loads(
                canonical(
                    dict(
                        schema=self.schema,
                        owner_type=key[0],
                        owner_id=key[1],
                        kind=key[2],
                        id=key[3],
                        embedding_model=self.embedder.model_name,
                        record=entry["record"],
                    )
                )
            )
            self._validate(envelope)
            encoded = canonical(envelope).encode()
            if len(encoded) > MV2_RECORD_MAX_BYTES:
                raise ValueError("Record exceeds 16 MB limit; split large attachments explicitly")
            prepared.append(
                dict(key=key, envelope=envelope, encoded=encoded, text=entry["text"] or canonical(envelope["record"]))
            )
        with self._lock:
            pending = [item for item in prepared if self._check_write(item["key"], item["envelope"]) is None]
        searchable = [item for item in pending if item["key"][2] in self.searchable_kinds]
        vectors = self.embedder.embed_documents([item["text"] for item in searchable]) if searchable else []
        by_key = {item["key"]: vector for item, vector in zip(searchable, vectors, strict=True)}
        for item in pending:
            item["vector"] = by_key.get(item["key"], [0.0] * self.embedder.dimension)
            item["document"] = dict(
                title=item["key"][3],
                label=item["key"][2],
                uri=self._uri(item["key"]),
                text=item["text"][:256],
                metadata={
                    "protea_payload": base64.b64encode(zlib.compress(item["encoded"], 9)).decode(),
                    "protea_sha256": hashlib.sha256(item["encoded"]).hexdigest(),
                },
            )
        with self._lock:
            # Recheck after embedding: another writer may have published an identical ID.
            pending = [item for item in pending if self._check_write(item["key"], item["envelope"]) is None]
            # A native handle can lose its time index mid-session; frames then vanish from
            # both commit and timeline with no error. One reopen repairs it and immutable
            # IDs make the retry safe. A second failure is real and keeps the latch.
            for attempt in (1, 2):
                if not pending:
                    break
                try:
                    self._memory.put_many(
                        [item["document"] for item in pending],
                        embeddings=[item["vector"] for item in pending],
                        embedding_identity=dict(
                            provider="protea-local",
                            model=self.embedder.model_name,
                            dimension=self.embedder.dimension,
                            normalized=True,
                        ),
                    )
                    self._memory.commit()
                    self._sync_archive()
                    for item in pending:
                        if self._read(self._uri(item["key"]), timeout=FRAME_VERIFY_SECONDS) != item["envelope"]:
                            raise ValueError("Committed record failed read-after-write verification")
                except ArchiveFrameNotVisible as invisible:
                    if attempt == 2:
                        raise
                    logging.getLogger(__name__).warning(
                        "MV2 time index lost frames (%s); healing and retrying the batch", invisible
                    )
                    self._reopen_native()
                    pending = [item for item in pending if self._check_write(item["key"], item["envelope"]) is None]
                    continue
                except BaseException as exc:
                    self._failed = True
                    logging.getLogger(__name__).exception("MV2 batch write failed (%s records)", len(pending))
                    if isinstance(exc, Exception):
                        raise ArchiveWriteUncertain(f"MV2 write outcome uncertain: {exc}") from exc
                    raise
                for item in pending:
                    self._index_row(item["key"], item["envelope"])
                # Rewriting the whole cache per commit would cost O(n); defer to close.
                self._cache_dirty = True
                break
        return [json.loads(canonical(item["envelope"]["record"])) for item in prepared]

    def _reopen_native(self):
        """Reopen the file with a fresh handle and heal a time index that went bad.

        The native `rebuild_time_index()` runs against the open handle and can leave
        the on-disk track invalid, so the repair is the offline doctor with the file
        closed. The in-memory index is then reloaded from verified native frames.
        """
        path = self._memory.path
        from memvid_sdk import _lib, use

        self._memory.close()
        self._memory = use("basic", path)
        try:
            self._memory.timeline(limit=1)
        except Exception:
            self._memory.close()
            _lib.doctor(
                str(path),
                rebuild_time_index=True,
                rebuild_lex_index=False,
                rebuild_vec_index=False,
                vacuum=False,
                dry_run=False,
                quiet=True,
            )
            self._memory = use("basic", path)
        self._rows, self._by_scope, self._by_kind, self._by_session = {}, {}, {}, {}
        self._cache_rows = []
        self._load_index()

    def _sync_archive(self):
        """Flush the committed archive to disk so a crash cannot keep the footer."""
        path = getattr(self._memory, "path", None)
        if not path:
            return
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError:
            logging.getLogger(__name__).warning("Could not fsync the MV2 archive", exc_info=True)
            return
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        fsync_directory(self.root)

    def search(
        self,
        owner_type,
        owner_id,
        query,
        *,
        kind="memory",
        top_k=10,
        target=None,
        protocol=None,
        predicate=None,
    ):
        scope = self.scope(owner_type, owner_id)
        kind = safe_id(kind)
        if not query.strip() or top_k <= 0:
            return []
        prefix = "mv2://protea/" + "/".join(scope) + "/" + kind + "/"
        with self._lock:
            if not self._by_kind.get((*scope, kind)):
                return []
        query_vector = self.embedder.embed_query(query)
        with self._lock:
            if self._memory is None:
                raise RuntimeError("Archive is closed")
            # Candidates are scoped by URI prefix, so only this kind's rows can match.
            scoped = self._by_kind.get((*scope, kind), {})
            if not scoped:
                return []
            # MV2 can truncate global vector neighbors before applying the URI scope.
            # Widen only when some scoped candidates are still missing.
            window = len(scoped)
            total = len(self._rows)
            while True:
                hits = self._memory.find(
                    query,
                    mode="auto",
                    query_embedding=query_vector,
                    k=window,
                    scope=prefix,
                    adaptive=False,
                )["hits"]
                if len(hits) >= len(scoped) or window >= total:
                    break
                window = min(total, 2 * window)
            result = []
            for hit in hits:
                # O(1) per hit instead of materializing every record of this kind first.
                row = self._rows.get((*scope, kind, hit["uri"][len(prefix) :]))
                if row is None:
                    continue
                record = row["record"]
                if (target is not None and record.get("target") != target) or (
                    protocol is not None and record.get("protocol") != protocol
                ):
                    continue
                # Deserialize lazily: an eligibility rule must not force a full JSON
                # round-trip for candidates the caller would reject anyway.
                if predicate is not None and not predicate(record):
                    continue
                result.append(
                    dict(
                        id=row["id"],
                        score=hit["score"],
                        record=json.loads(canonical(record)),
                    )
                )
                if len(result) >= top_k:
                    break
            return result

    def project_markdown(self, owner_type, owner_id, kind, ident, markdown):
        scope = self.scope(owner_type, owner_id)
        folder = self.root / ("users" if scope[0] == "user" else "agents") / scope[1]
        path = folder / ("skills" if kind == "skill" else ".cases") / safe_id(ident)
        path = path / "SKILL.md" if kind == "skill" else path.with_suffix(path.suffix + ".md")
        if not path.resolve().is_relative_to(self.root):
            raise ValueError("Markdown path escapes memory root")
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("x", encoding="utf8") as stream:
                stream.write(markdown)
                stream.flush()
                os.fsync(stream.fileno())
        except FileExistsError:
            if path.read_bytes() != markdown.encode():
                return dict(path=str(path), status="draft_preserved")
        return dict(path=str(path), status="synced")

    def stats(self):
        with self._lock:
            if self._memory is None:
                return dict(closed=True, schema=self.schema, records=len(self._rows), write_blocked=self._failed)
            return {
                **self._memory.stats(),
                "schema": self.schema,
                "records": len(self._rows),
                "embedding_model": self.embedder.model_name,
                "write_blocked": self._failed,
            }

    def close(self):
        with self._lock:
            if self._memory is not None:
                if self._cache_dirty and self._failed is False:
                    self._write_cache(self._cache_stamp())
                self._cache_dirty = False
                self._memory.close()
                self._memory = None
            # A failed native close retains the writer lease for explicit retry.
            if self._lease and not self._lease.closed:
                fcntl.flock(self._lease, fcntl.LOCK_UN)
                self._lease.close()
