"""Optional Google Drive (gdrive) shard upload/download via rclone (SPEC 02 Section 2.3).

Security guarantees:
- Reads RCLONE_CONF strictly from Kaggle Secrets or environment variables.
- Stages credentials only to writable /tmp/rclone.conf with 0600 permissions so rclone can
  auto-refresh OAuth tokens.
- Never prints, logs, writes, or commits any OAuth token or config contents.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import NamedTemporaryFile
from typing import Any

RCLONE_UPLOAD_FLAGS: tuple[str, ...] = (
    "--transfers",
    "4",
    "--drive-chunk-size",
    "64M",
    "--tpslimit",
    "8",
    "--drive-stop-on-upload-limit",
)
DEFAULT_RCLONE_CONFIG_PATH = Path("/tmp/rclone.conf")
SECRET_CANDIDATE_NAMES: tuple[str, ...] = ("RCLONE_CONF", "rclone_conf")


def ensure_rclone_installed(dry_run: bool = False) -> str:
    """Ensure ``rclone`` binary is available, installing via apt-get only when missing."""
    if dry_run:
        return "rclone"
    existing = shutil.which("rclone")
    if existing:
        return existing
    subprocess.run(["apt-get", "-qq", "update"], check=True)
    subprocess.run(["apt-get", "-qq", "install", "-y", "rclone"], check=True)
    installed = shutil.which("rclone")
    if not installed:
        raise RuntimeError("rclone installation succeeded but binary was not found on PATH.")
    return installed


def _normalize_rclone_ini(conf_text: str) -> str:
    """Restore newlines when Kaggle Secrets flattens a multi-line INI config to one line."""
    lines = [ln for ln in conf_text.splitlines() if ln.strip()]
    if len(lines) != 1:
        return conf_text.strip() + "\n"
    single = lines[0].strip()
    if "[" not in single or "]" not in single:
        return single + "\n"
    # Insert newlines after section headers and before key = value assignments outside JSON braces.
    out: list[str] = []
    # Step 1: put each [section] header on its own line.
    single = re.sub(r"\s*(\[[^\]]+\])\s*", r"\n\1\n", single).strip()
    for part in single.splitlines():
        p = part.strip()
        if not p:
            continue
        if p.startswith("[") and p.endswith("]"):
            out.append(p)
            continue
        # Step 2: split space-separated `key =` tokens only when brace depth == 0.
        key_starts = [m.start() for m in re.finditer(r"(?:^|\s)([A-Za-z_][A-Za-z0-9_-]*\s*=)", p)]
        if not key_starts:
            out.append(p)
            continue
        split_pts: list[int] = []
        depth = 0
        pos = 0
        key_set = set(key_starts)
        while pos < len(p):
            ch = p[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth = max(0, depth - 1)
            if depth == 0 and pos in key_set:
                split_pts.append(pos)
            pos += 1
        for i, st in enumerate(split_pts):
            en = split_pts[i + 1] if i + 1 < len(split_pts) else len(p)
            seg = p[st:en].strip()
            if seg:
                out.append(seg)
    return "\n".join(out) + "\n"


def _maybe_decode_rclone_conf(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if "[" in cleaned:
        return _normalize_rclone_ini(cleaned)
    try:
        decoded = base64.b64decode(cleaned.encode("utf-8"), validate=True).decode("utf-8").strip()
        if "[" in decoded:
            return _normalize_rclone_ini(decoded)
    except Exception:
        pass
    return cleaned + "\n"


def load_rclone_conf_text() -> tuple[str, str]:
    """Load RCLONE_CONF from Kaggle Secrets first, falling back to environment variables."""
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        client = UserSecretsClient()
        for name in SECRET_CANDIDATE_NAMES:
            try:
                val = client.get_secret(name)
                if val and str(val).strip():
                    return _maybe_decode_rclone_conf(str(val)), f"kaggle_secret:{name}"
            except Exception:
                continue
    except Exception:
        pass

    for name in SECRET_CANDIDATE_NAMES:
        val = os.environ.get(name, "")
        if val and val.strip():
            return _maybe_decode_rclone_conf(val), f"env:{name}"

    raise RuntimeError("RCLONE_CONF secret not found in Kaggle Secrets or environment.")


def stage_rclone_config(config_path: Path = DEFAULT_RCLONE_CONFIG_PATH) -> Path:
    """Write RCLONE_CONF atomically to a writable temp path with mode 0600."""
    conf_text, source_label = load_rclone_conf_text()
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=config_path.parent,
        prefix=".rclone_",
        suffix=".tmp",
        delete=False,
    ) as tf:
        tmp_path = Path(tf.name)
        tf.write(conf_text)
    try:
        try:
            os.chmod(tmp_path, 0o600)
        except OSError:
            pass
        os.replace(tmp_path, config_path)
        try:
            os.chmod(config_path, 0o600)
        except OSError:
            pass
    finally:
        tmp_path.unlink(missing_ok=True)
    print(f"Staged rclone config from {source_label} to {config_path} ({len(conf_text)} bytes)", flush=True)
    return config_path


def verify_remote_file(
    local_path: Path,
    remote_dir: str,
    config_path: Path = DEFAULT_RCLONE_CONFIG_PATH,
    rclone_bin: str = "rclone",
) -> bool:
    """Confirm that ``local_path`` exists in ``remote_dir`` with matching byte size."""
    expected_name = local_path.name
    expected_size = int(local_path.stat().st_size)
    cmd = [rclone_bin, "--config", str(config_path), "lsjson", remote_dir]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    entries = json.loads(proc.stdout or "[]")
    for entry in entries:
        if entry.get("Name") == expected_name and int(entry.get("Size", -1)) == expected_size:
            return True
    return False


def upload_tar_to_drive(
    local_tar_path: Path,
    remote_dir: str | None,
    *,
    config_path: Path = DEFAULT_RCLONE_CONFIG_PATH,
    delete_local_after_verify: bool = False,
    dry_run: bool = False,
    rclone_bin: str | None = None,
) -> dict[str, Any]:
    """Upload a bundled ``.tar`` archive to Google Drive via rclone and optionally clean /tmp/."""
    if remote_dir is None or not str(remote_dir).strip():
        return {"uploaded": False, "skipped": True, "reason": "no_remote_configured"}
    remote_dir_clean = str(remote_dir).strip()
    if dry_run:
        return {
            "uploaded": False,
            "skipped": True,
            "reason": "dry_run",
            "remote_dir": remote_dir_clean,
        }
    local_path = Path(local_tar_path)
    if not local_path.is_file():
        raise FileNotFoundError(f"Local archive not found for rclone upload: {local_path}")

    resolved_bin = rclone_bin or ensure_rclone_installed(dry_run=False)
    staged_cfg = stage_rclone_config(Path(config_path))
    cmd = [
        resolved_bin,
        "--config",
        str(staged_cfg),
        "copy",
        str(local_path),
        remote_dir_clean,
        *RCLONE_UPLOAD_FLAGS,
    ]
    subprocess.run(cmd, check=True)

    verified = verify_remote_file(local_path, remote_dir_clean, staged_cfg, rclone_bin=resolved_bin)
    if not verified:
        raise RuntimeError(f"rclone upload verification failed for {local_path.name} in {remote_dir_clean}")

    size_bytes = int(local_path.stat().st_size)
    local_deleted = False
    if delete_local_after_verify:
        local_path.unlink()
        local_deleted = True

    return {
        "uploaded": True,
        "verified": True,
        "skipped": False,
        "remote_dir": remote_dir_clean,
        "filename": local_path.name,
        "size_bytes": size_bytes,
        "local_deleted": local_deleted,
    }


def download_tar_from_drive(
    remote_path: str,
    local_dir: Path,
    *,
    config_path: Path = DEFAULT_RCLONE_CONFIG_PATH,
    dry_run: bool = False,
    rclone_bin: str | None = None,
) -> dict[str, Any]:
    """Download a remote ``.tar`` shard from Google Drive via rclone."""
    if not remote_path or not str(remote_path).strip():
        return {"downloaded": False, "skipped": True, "reason": "no_remote_configured"}
    remote_clean = str(remote_path).strip()
    if dry_run:
        return {
            "downloaded": False,
            "skipped": True,
            "reason": "dry_run",
            "remote_path": remote_clean,
        }
    local_dir = Path(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    resolved_bin = rclone_bin or ensure_rclone_installed(dry_run=False)
    staged_cfg = stage_rclone_config(Path(config_path))
    cmd = [
        resolved_bin,
        "--config",
        str(staged_cfg),
        "copy",
        remote_clean,
        str(local_dir),
        *RCLONE_UPLOAD_FLAGS,
    ]
    subprocess.run(cmd, check=True)
    return {
        "downloaded": True,
        "skipped": False,
        "remote_path": remote_clean,
        "local_dir": str(local_dir),
    }


__all__ = [
    "RCLONE_UPLOAD_FLAGS",
    "DEFAULT_RCLONE_CONFIG_PATH",
    "ensure_rclone_installed",
    "load_rclone_conf_text",
    "stage_rclone_config",
    "verify_remote_file",
    "upload_tar_to_drive",
    "download_tar_from_drive",
]
