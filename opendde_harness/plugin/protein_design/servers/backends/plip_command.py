"""Locate and verify the same PLIP executable used by structure analysis."""

import os
import shutil
import subprocess


def resolve_plip_command() -> str:
    configured = os.environ.get("PLIP_COMMAND")
    candidates = (configured,) if configured else ("plipcmd.py", "plipcmd", "/usr/local/bin/plipcmd.py")
    for candidate in candidates:
        executable = shutil.which(candidate)
        if executable:
            return executable
    raise RuntimeError(f"PLIP executable not found or not executable: {', '.join(candidates)}")


def plip_health() -> dict[str, bool | str]:
    try:
        command = resolve_plip_command()
        result = subprocess.run([command, "--help"], capture_output=True, text=True, errors="replace", timeout=60)
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        return {"required": True, "ready": False, "reason": str(exc)}
    if result.returncode:
        detail = (result.stderr.strip() or result.stdout.strip())[-500:]
        return {"required": True, "ready": False, "reason": f"{command} --help exited {result.returncode}: {detail}"}
    return {"required": True, "ready": True}
