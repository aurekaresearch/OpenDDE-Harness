"""CPU text embeddings shared by MV2 and the source-vendored EverAlgo clusterer.

No Laya requests or lexical/hash fallbacks. Model failures remain visible.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import shutil
import tempfile
import threading
from importlib.metadata import version
from pathlib import Path

from opendde_harness.memory_engine.protea.storage.serialization import canonical


def vector_norm(vector):
    """Validate the embedding contract before normalization or native algorithms."""
    if not vector:
        raise ValueError("Empty embedding")
    if any(isinstance(x, bool) or not math.isfinite(x) for x in vector):
        raise ValueError("Nonfinite embedding")
    norm = math.sqrt(sum(x * x for x in vector))
    if not norm:
        raise ValueError("Zero embedding")
    return norm


class TextEmbeddings:
    """Explicit local BGE provider; shares Memvid's external-embedder protocol.

    The installed Memvid wheel lacks native fastembed, so use its supported
    external-provider path. Bounded byte chunks prevent silent tail truncation.
    """

    base_model = "BAAI/bge-small-en-v1.5"
    model_name = base_model + "@utf8-400byte-mean-l2-v1"
    dimension = 384

    def __init__(self, *, cache_dir=None, model_dir=None):
        self.cache_dir = cache_dir
        self.model_dir = model_dir or os.environ.get("PROTEA_EMBEDDING_DIR") or self._provision(cache_dir)
        self._model = None
        self._load_lock = threading.Lock()
        if self.model_dir:
            self.model_dir = Path(self.model_dir).expanduser().resolve()
            manifest = json.loads((self.model_dir / "manifest.json").read_text())
            if manifest.get("model") != self.base_model:
                raise ValueError("Embedding model manifest mismatch")
            for name, expected in manifest["files"].items():
                path = (self.model_dir / name).resolve()
                if not path.is_relative_to(self.model_dir) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                    raise ValueError("Embedding model checksum mismatch")
            if not {"model_optimized.onnx", "tokenizer.json", "config.json"} <= set(manifest["files"]):
                raise ValueError("Incomplete embedding model manifest")
            fingerprint = hashlib.sha256(canonical(manifest).encode()).hexdigest()
            self.model_name = self.model_name + "@" + fingerprint

    @classmethod
    def _download(cls, cache):
        from fastembed.text.onnx_embedding import OnnxTextEmbedding

        offline = any(os.getenv(k, "").lower() in {"1", "true", "yes"} for k in ("HF_HUB_OFFLINE", "PROTEA_OFFLINE"))
        return OnnxTextEmbedding.download_model(
            OnnxTextEmbedding._get_model_description(cls.base_model),
            str(cache / "downloads"),
            local_files_only=offline,
        )

    @classmethod
    def _provision(cls, cache_dir):
        cache = (
            Path(cache_dir or os.getenv("PROTEA_EMBEDDING_CACHE") or Path.home() / ".cache" / "protea" / "embeddings")
            .expanduser()
            .resolve()
        )
        cache.mkdir(parents=True, exist_ok=True)
        target = cache / "bge-small-en-v1.5"
        with (cache / ".install.lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            if target.exists():
                return target  # Constructor verifies every file; never replace a corrupt pinned model.
            try:
                source = cls._download(cache)
                with tempfile.TemporaryDirectory(dir=cache, prefix=".install-") as temporary:
                    staged = Path(temporary) / "model"
                    shutil.copytree(
                        source, staged, ignore=shutil.ignore_patterns(".cache", ".git", "*.lock", "manifest.json")
                    )
                    files = {
                        str(p.relative_to(staged)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in staged.rglob("*")
                        if p.is_file() and p.name != "manifest.json"
                    }
                    if not {"model_optimized.onnx", "tokenizer.json", "config.json"} <= set(files):
                        raise ValueError("Downloaded embedding model is incomplete")
                    (staged / "manifest.json").write_text(
                        json.dumps({"model": cls.base_model, "files": files}, sort_keys=True)
                    )
                    staged.rename(target)
            except Exception as exc:
                raise RuntimeError(
                    "Embedding model setup failed. Check network/cache permissions or supply a verified "
                    "PROTEA_EMBEDDING_DIR. For offline use, populate the cache first."
                ) from exc
        return target

    def _load(self):
        with self._load_lock:
            if self._model is None:
                from fastembed import TextEmbedding

                self._model = TextEmbedding(
                    model_name=self.base_model,
                    cache_dir=self.cache_dir,
                    threads=2,
                    specific_model_path=str(self.model_dir),
                    local_files_only=True,
                    cuda=False,
                    providers=["CPUExecutionProvider"],
                )
            return self._model

    @property
    def identity(self):
        return dict(
            model=self.model_name,
            dimension=self.dimension,
            provider="fastembed",
            provider_version=version("fastembed"),
            pooling="utf8-400byte-chunks-mean-l2-v1",
        )

    @staticmethod
    def _chunks(text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Cannot embed empty text")
        if len(text.encode()) > 1_000_000:
            raise ValueError("Case text exceeds embedding input limit; no silent truncation")
        parts, part, size = [], [], 0
        for char in text:
            n = len(char.encode())
            if size + n > 400:
                parts.append("".join(part))
                part, size = [], 0
            part.append(char)
            size += n
        if part:
            parts.append("".join(part))
        return parts

    def embed_documents(self, texts):
        vectors = []
        for text in texts:
            chunks = self._chunks(text)
            encoded = list(self._load().embed(chunks, batch_size=32))
            if len(encoded) != len(chunks):
                raise ValueError("Embedding provider dropped chunks")
            if any(len(row) != self.dimension for row in encoded):
                raise ValueError("Unexpected embedding dimension")
            value = [sum(float(row[i]) for row in encoded) / len(encoded) for i in range(self.dimension)]
            norm = vector_norm(value)
            vectors.append([x / norm for x in value])
        return vectors

    def embed_query(self, text):
        return self.embed_documents([text])[0]
