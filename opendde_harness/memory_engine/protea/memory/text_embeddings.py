"""CPU text embeddings shared by MV2 and the source-vendored EverAlgo clusterer.

No Laya requests or lexical/hash fallbacks. Model failures remain visible.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import math
import os
import shutil
import tempfile
import threading
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path

from opendde_harness.memory_engine.protea.storage.serialization import canonical

logger = logging.getLogger(__name__)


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
    hf_repo = "Qdrant/bge-small-en-v1.5-onnx-Q"
    hf_revision = "aa8f8b060edb00e03bfdd08813a2949946c8ba55"
    modelscope_origin = "https://www.modelscope.cn"
    modelscope_revision = "3c06990b9e48f8ccf50f65db33954d506a432b1d"
    model_files: dict[str, tuple[int, str]] = {
        "config.json": (706, "13582bcf2effc85b7bf3d3f5532e686bc1c9ce86bb009d10f0ec33cbe92299dd"),
        "model_optimized.onnx": (66465124, "51f1bd0addd6e859e42c2c8021a5e5461385bb676a649f4b269aa445449f2431"),
        "special_tokens_map.json": (695, "5d5b662e421ea9fac075174bb0688ee0d9431699900b90662acd44b2a350503a"),
        "tokenizer.json": (711396, "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"),
        "tokenizer_config.json": (1242, "0b29c7bfc889e53b36d9dd3e686dd4300f6525110eaa98c76a5dafceb2029f53"),
    }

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
    def cache_root(cls, cache_dir=None) -> Path:
        return (
            Path(cache_dir or os.getenv("PROTEA_EMBEDDING_CACHE") or Path.home() / ".cache" / "protea" / "embeddings")
            .expanduser()
            .resolve()
        )

    @classmethod
    def is_ready(cls, *, cache_dir=None, model_dir=None) -> bool:
        target = (
            model_dir or os.environ.get("PROTEA_EMBEDDING_DIR") or (cls.cache_root(cache_dir) / "bge-small-en-v1.5")
        )
        resolved = Path(target).expanduser().resolve()
        if not (resolved / "manifest.json").is_file():
            return False
        try:
            cls(cache_dir=cache_dir, model_dir=resolved)
        except (OSError, ValueError):
            return False
        return True

    @classmethod
    def prepare(cls, *, cache_dir=None, model_dir=None, console=None) -> Path:
        explicit = model_dir or os.environ.get("PROTEA_EMBEDDING_DIR")
        target = Path(explicit).expanduser().resolve() if explicit else cls._provision(cache_dir, console=console)
        return cls(cache_dir=cache_dir, model_dir=target).model_dir

    @classmethod
    def _has_verified_files(cls, directory: Path) -> bool:
        for name, (size, sha256) in cls.model_files.items():
            path = directory / name
            if not path.is_file() or path.stat().st_size != size:
                return False
            if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
                return False
        return True

    @classmethod
    def _download_sources(cls, name: str, *, prefer_mirror: bool = False) -> list[str]:
        from opendde_harness.cli._download import HF_ORIGIN, with_mirrors

        hf_url = f"{HF_ORIGIN}/{cls.hf_repo}/resolve/{cls.hf_revision}/{name}"
        ms_url = f"{cls.modelscope_origin}/models/{cls.hf_repo}/resolve/{cls.modelscope_revision}/{name}"
        hf_candidates = with_mirrors([hf_url])
        if os.environ.get("HF_ENDPOINT"):
            ordered = [*hf_candidates[1:], ms_url, hf_candidates[0]]
        elif prefer_mirror:
            # ModelScope serves LFS blobs from domestic China CDN without redirecting to overseas XetHub.
            ordered = [ms_url, *hf_candidates[1:], hf_candidates[0]]
        else:
            ordered = [hf_candidates[0], ms_url, *hf_candidates[1:]]
        return list(dict.fromkeys(ordered))

    @classmethod
    def _download(cls, cache, *, console=None, bar=None):
        offline = any(os.getenv(k, "").lower() in {"1", "true", "yes"} for k in ("HF_HUB_OFFLINE", "PROTEA_OFFLINE"))
        staging = Path(cache) / "downloads" / cls.hf_revision
        if offline:
            if cls._has_verified_files(staging):
                return staging
            from fastembed.text.onnx_embedding import OnnxTextEmbedding

            return OnnxTextEmbedding.download_model(
                OnnxTextEmbedding._get_model_description(cls.base_model),
                str(Path(cache) / "downloads"),
                local_files_only=True,
            )

        from rich.console import Console

        from opendde_harness.cli import _download as dl

        staging.mkdir(parents=True, exist_ok=True)
        quiet = console is None and bar is None
        active_console = Console(quiet=True) if quiet else (console or Console())
        owned = dl.progress(active_console) if bar is None else nullcontext(bar)
        prefer_mirror = False
        base_report = logger.warning if quiet else dl.report

        def on_report(text: str) -> None:
            nonlocal prefer_mirror
            if dl.HF_ORIGIN in text:
                prefer_mirror = True
            base_report(text)

        with owned as active_bar:
            for name, (size, sha256) in sorted(cls.model_files.items()):
                destination = staging / name
                if (
                    destination.is_file()
                    and destination.stat().st_size == size
                    and hashlib.sha256(destination.read_bytes()).hexdigest() == sha256
                ):
                    continue
                partial = staging / f".{name}.{sha256[:12]}.part"
                if partial.is_symlink():
                    raise ValueError(f"Refusing a symlinked partial download: {partial}")
                dl.download_file(
                    cls._download_sources(name, prefer_mirror=prefer_mirror),
                    partial,
                    sha256=sha256,
                    size=size,
                    description=f"{cls.base_model}/{name}",
                    console=active_console,
                    bar=active_bar,
                    on_report=on_report,
                )
                partial.replace(destination)
        return staging

    @classmethod
    def _provision(cls, cache_dir, *, console=None, bar=None):
        cache = cls.cache_root(cache_dir)
        cache.mkdir(parents=True, exist_ok=True)
        target = cache / "bge-small-en-v1.5"
        with (cache / ".install.lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            if target.exists():
                return target  # Constructor verifies every file; never replace a corrupt pinned model.
            try:
                source = (
                    cls._download(cache)
                    if console is None and bar is None
                    else cls._download(cache, console=console, bar=bar)
                )
                with tempfile.TemporaryDirectory(dir=cache, prefix=".install-") as temporary:
                    staged = Path(temporary) / "model"
                    shutil.copytree(
                        source,
                        staged,
                        ignore=shutil.ignore_patterns(".cache", ".git", "*.lock", "manifest.json", "*.part"),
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
                    "Embedding model setup failed. Check network, HF_ENDPOINT, or cache permissions, or supply a "
                    f"verified PROTEA_EMBEDDING_DIR. For offline use, populate the cache first. ({exc})"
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
