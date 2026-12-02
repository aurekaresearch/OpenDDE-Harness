"""Resolve, probe, and auto-provision native MMseqs2 and Foldseek binaries for Protea."""

from __future__ import annotations

import fcntl
import logging
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BioToolSpec:
    name: str
    display_name: str
    env_var: str
    url_env_var: str
    archive_member: str
    url_prefix: str
    approx_size_mb: int


BIO_TOOLS: dict[str, BioToolSpec] = {
    "mmseqs": BioToolSpec(
        name="mmseqs",
        display_name="MMseqs2",
        env_var="PROTEA_MMSEQS",
        url_env_var="PROTEA_MMSEQS_URL",
        archive_member="mmseqs/bin/mmseqs",
        url_prefix="https://mmseqs.com/latest/mmseqs",
        approx_size_mb=19,
    ),
    "foldseek": BioToolSpec(
        name="foldseek",
        display_name="Foldseek",
        env_var="PROTEA_FOLDSEEK",
        url_env_var="PROTEA_FOLDSEEK_URL",
        archive_member="foldseek/bin/foldseek",
        url_prefix="https://mmseqs.com/foldseek/foldseek",
        approx_size_mb=12,
    ),
}


def bin_cache_dir(cache_dir: str | Path | None = None) -> Path:
    return (
        Path(cache_dir or os.getenv("PROTEA_BIN_CACHE") or Path.home() / ".cache" / "protea" / "bin")
        .expanduser()
        .resolve()
    )


def _linux_x86_64_variant() -> str:
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return "sse41"
    for line in cpuinfo.splitlines():
        if line.lower().startswith("flags") and " avx2 " in f" {line.split(':', 1)[-1].lower()} ":
            return "avx2"
    return "sse41"


def platform_suffix(*, system: str | None = None, machine: str | None = None) -> str:
    sys_name = (system or platform.system()).lower()
    arch = (machine or platform.machine()).lower()
    if sys_name == "darwin":
        return "osx-universal"
    if sys_name == "linux":
        if arch in {"x86_64", "amd64"}:
            return f"linux-{_linux_x86_64_variant()}"
        if arch in {"aarch64", "arm64"}:
            return "linux-arm64"
    raise RuntimeError(
        f"No prebuilt static archive for {sys_name}/{arch}; install MMseqs2/Foldseek manually or set "
        "PROTEA_MMSEQS / PROTEA_FOLDSEEK."
    )


def download_url(name: str, *, system: str | None = None, machine: str | None = None) -> str:
    spec = BIO_TOOLS[name]
    override = os.environ.get(spec.url_env_var, "").strip()
    if override:
        return override
    suffix = platform_suffix(system=system, machine=machine)
    return f"{spec.url_prefix}-{suffix}.tar.gz"


def resolve_tool(name: str, *, cache_dir: str | Path | None = None) -> str | None:
    """Return an executable path for ``name`` (mmseqs or foldseek), or ``None`` if unavailable."""
    spec = BIO_TOOLS[name]
    configured = os.environ.get(spec.env_var, "").strip()
    if configured:
        return shutil.which(configured)
    package_root = Path(__file__).resolve().parents[1]
    for candidate in (
        package_root / "_bin" / name,
        Path(sys.executable).parent / name,
        bin_cache_dir(cache_dir) / name,
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return shutil.which(name)


def probe_tool(name: str, *, cache_dir: str | Path | None = None) -> tuple[bool, str | None, str | None]:
    """Check whether ``name`` resolves to a usable binary matching Protea's runtime contract."""
    executable = resolve_tool(name, cache_dir=cache_dir)
    if executable is None:
        return False, None, "not found"
    try:
        if name == "foldseek":
            probe = subprocess.run(
                [executable, "easy-interfacesearch", "-h"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if probe.returncode or "easy-interfacesearch" not in (probe.stdout + probe.stderr):
                return False, executable, "missing easy-interfacesearch support"
            return True, executable, None
        probe = subprocess.run(
            [executable, "version"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if probe.returncode or not probe.stdout.strip():
            return False, executable, "version probe failed"
        return True, executable, None
    except (OSError, subprocess.SubprocessError) as exc:
        return False, executable, str(exc)


def _extract_member(archive_path: Path, member_name: str, destination: Path) -> None:
    with tarfile.open(archive_path, "r:gz") as tar:
        member = next((m for m in tar.getmembers() if m.name.lstrip("./") == member_name), None)
        if member is None or not member.isfile():
            raise ValueError(f"Archive is missing expected executable member: {member_name}")
        stream = tar.extractfile(member)
        if stream is None:
            raise ValueError(f"Unable to read archive member: {member_name}")
        with stream, destination.open("wb") as handle:
            shutil.copyfileobj(stream, handle)
    destination.chmod(0o755)


def prepare_tool(
    name: str,
    *,
    cache_dir: str | Path | None = None,
    console=None,
    bar=None,
) -> Path:
    """Ensure ``mmseqs`` or ``foldseek`` is available, downloading the official static binary if needed."""
    spec = BIO_TOOLS[name]
    ok, existing, _ = probe_tool(name, cache_dir=cache_dir)
    if ok and existing:
        return Path(existing)

    offline = any(os.getenv(k, "").lower() in {"1", "true", "yes"} for k in ("HF_HUB_OFFLINE", "PROTEA_OFFLINE"))
    if offline:
        raise RuntimeError(
            f"{spec.display_name} is not installed and offline mode is enabled. "
            f"Install `{name}` on PATH or set {spec.env_var}."
        )

    cache = bin_cache_dir(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / name

    with (cache / ".install.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        ok, existing, _ = probe_tool(name, cache_dir=cache)
        if ok and existing:
            return Path(existing)

        from rich.console import Console

        from opendde_harness.cli import _download as dl

        url = download_url(name)
        partial = cache / f".{name}.tar.gz.part"
        if partial.is_symlink():
            raise ValueError(f"Refusing a symlinked partial download: {partial}")

        quiet = console is None and bar is None
        active_console = Console(quiet=True) if quiet else (console or Console())
        owned = dl.progress(active_console) if bar is None else nullcontext(bar)
        on_report = logger.warning if quiet else dl.report

        with owned as active_bar:
            dl.download_file(
                [url],
                partial,
                description=f"{spec.display_name} ({Path(url).name})",
                console=active_console,
                bar=active_bar,
                max_bytes=256 * 1024 * 1024,
                deadline_s=900,
                on_report=on_report,
            )

        with tempfile.TemporaryDirectory(dir=cache, prefix=f".install-{name}-") as tmp:
            staged = Path(tmp) / name
            _extract_member(partial, spec.archive_member, staged)
            staged.replace(target)
        partial.unlink(missing_ok=True)

    ok, resolved, reason = probe_tool(name, cache_dir=cache)
    if not ok or not resolved:
        raise RuntimeError(
            f"Downloaded {spec.display_name} failed verification ({reason}). "
            f"Install `{name}` manually or set {spec.env_var}."
        )
    return Path(resolved)
