"""Gate 2 two-stage AIxSuture extractor: 5 FPS OD-1 tracking + Pass-2 SurgMotion pooling.

Stage A (`track`):
- Runs locked OD-1 tracker (`sam2_tiny_512` + `GroundingDINO-tiny`) @ 5 FPS (CLI-overridable)
  on all 314 AIxSuture videos across GPU T4 x2 spawn workers with resume, hourly Google Drive
  checkpoints via `rclone`, and a shared 11 h graceful cap.
- Bundles compact `.npz` primitives into `aixsuture_314_primitives_5fps.tar`.

Stage B (`pass2`):
- Runs frozen `SurgMotion-vitl` (16 s @ 1 FPS / 224x224, 8 s stride) ONCE per video.
- Pools dense `[8, 14, 14, 1024]` patch tokens strictly ON THE FLY into `float16` vectors:
  `z_glob`, `z_r0`, `z_r1`, `z_r2`, falling back cleanly to `z_glob` whenever the dilated
  tubelet mask is empty or below `min_coverage` (default `0.02` = 2%).
- Bundles shards into `aixsuture_314_pass2_embeddings.tar`.

Credential safety:
- Preflight fails FATAL at t=0s if `RCLONE_CONF` is off/missing (or `HF_TOKEN` when Pass-2
  is requested).
- Never prints, logs, writes, or commits any credential or token value.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import subprocess
import time
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.v8_gate0.extract_surgmotion_global import (
    _ensure_surgmotion_staged,
    _load_real_encoder,
    _save_npz_atomic,
    decode_video_windows,
    resolve_devices,
)
from src.v8_gate1a.prompters import prestage_prompter_weights
from src.v8_gate1a.rclone_utils import (
    download_tar_from_drive,
    ensure_rclone_installed,
    stage_rclone_config,
    upload_tar_to_drive,
)
from src.v8_gate1a.trackers import (
    create_tracker,
    dilate_14x14_masks,
    prestage_tracker_weights,
    unpack_binary_masks,
)
from src.v8_gate1b.extract_jigsaws_pass2 import (
    _bundle_shards_tar,
    _mock_tubelet_tokens,
    _reshape_surgmotion_tokens,
    _save_primitives_npz,
    unpack_primitives_source,
)
from src.v8_gate2 import (
    CROP_SIZE,
    DEFAULT_CHECKPOINT_INTERVAL_MIN,
    DEFAULT_MAX_RUNTIME_HOURS,
    DEFAULT_MIN_MASK_COVERAGE,
    DEFAULT_TRACK_FPS,
    GRID_SIZE,
    STRIDE_S,
    TUBELET_T,
    WINDOW_FRAMES,
    WINDOW_S,
    seed_everything,
)

_HF_SECRET_CANDIDATES: tuple[str, ...] = (
    "HF_TOKEN",
    "hf_token",
    "HUGGINGFACE_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
)


@dataclass(frozen=True)
class AixSutureVideo:
    video_id: str
    student_id: str
    session: str
    video_path: str


def primitives_tar_name(fps: float) -> str:
    fps_tag = int(round(float(fps))) if abs(float(fps) - round(float(fps))) < 1e-6 else str(fps).replace(".", "p")
    return f"aixsuture_314_primitives_{fps_tag}fps.tar"


def discover_aixsuture_excel(archive_dir: Path, excel_path: str | Path | None = None) -> Path:
    """Resolve `OSATS.xlsx` explicitly or by searching `archive_dir`."""
    if excel_path is not None and str(excel_path).strip() and str(excel_path).strip().lower() != "auto":
        explicit = Path(excel_path)
        if not explicit.is_file():
            raise FileNotFoundError(f"AIxSuture spreadsheet not found: {explicit}")
        return explicit

    root = Path(archive_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"AIxSuture archive directory not found: {root}")

    candidates = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".xlsx", ".xlsm", ".csv"})
    for p in candidates:
        if p.name.lower() == "osats.xlsx":
            return p
    for p in candidates:
        if "osats" in p.name.lower():
            return p
    if candidates:
        return candidates[0]
    raise FileNotFoundError(f"No .xlsx/.csv metadata spreadsheet found under {root}")


def load_aixsuture_videos(
    manifest_csv: Path,
    *,
    max_videos: int | None = None,
    seed: int = 42,
) -> list[AixSutureVideo]:
    """Load matched AIxSuture videos from the Phase 0 audit manifest CSV."""
    df = pd.read_csv(manifest_csv)
    videos: list[AixSutureVideo] = []
    for _, row in df.iterrows():
        vp = str(row.get("video_path", "") or "").strip()
        if not vp or vp.lower() == "nan" or not Path(vp).is_file():
            continue
        videos.append(
            AixSutureVideo(
                video_id=str(row["video_id"]).strip(),
                student_id=str(row["student_id"]).strip(),
                session=str(row.get("session", "unknown")).strip(),
                video_path=vp,
            )
        )
    videos.sort(key=lambda v: v.video_id)
    if max_videos is not None and max_videos > 0 and len(videos) > max_videos:
        # Deterministic subset keeping pairs together when possible.
        rng = np.random.default_rng(seed)
        students = sorted({v.student_id for v in videos})
        order = rng.permutation(students).tolist()
        picked: list[AixSutureVideo] = []
        by_s: dict[str, list[AixSutureVideo]] = {}
        for v in videos:
            by_s.setdefault(v.student_id, []).append(v)
        for sid in order:
            for v in by_s[sid]:
                picked.append(v)
                if len(picked) >= max_videos:
                    return sorted(picked, key=lambda x: x.video_id)
        return sorted(picked, key=lambda x: x.video_id)
    return videos


def _has_hf_token() -> bool:
    for env_name in _HF_SECRET_CANDIDATES:
        val = os.environ.get(env_name, "").strip().strip('"').strip("'")
        if val:
            return True
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        client = UserSecretsClient()
        for name in _HF_SECRET_CANDIDATES:
            try:
                val = (client.get_secret(name) or "").strip().strip('"').strip("'")
                if val:
                    return True
            except Exception:
                continue
    except Exception:
        pass
    return False


def preflight_rclone_and_hf(
    rclone_remote: str | None,
    *,
    require_hf: bool,
    mock: bool = False,
    dry_run: bool = False,
) -> None:
    """Fail FAST at t=0s if RCLONE_CONF (or HF_TOKEN when required) is missing or broken."""
    if mock or dry_run:
        return
    if not rclone_remote or str(rclone_remote).strip().lower() == "none":
        raise RuntimeError(
            "FATAL: --rclone-remote is required for Gate 2. Set RCLONE_REMOTE='gdrive:ssa_cache/gate2' "
            "and toggle RCLONE_CONF ON in Kaggle Secrets."
        )
    remote_clean = str(rclone_remote).strip()
    rclone_bin = ensure_rclone_installed(dry_run=False)
    cfg_path = stage_rclone_config()
    proc = subprocess.run(
        [rclone_bin, "--config", str(cfg_path), "mkdir", remote_clean],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"FATAL: rclone preflight mkdir failed for '{remote_clean}': {err}")
    print(f"[gate2:preflight] rclone OK -> {remote_clean}", flush=True)

    if require_hf:
        if not _has_hf_token():
            raise RuntimeError(
                "FATAL: HF_TOKEN secret is required for SurgMotion-vitl Pass-2. "
                "Toggle HF_TOKEN ON in Kaggle Add-ons -> Secrets."
            )
        print("[gate2:preflight] HF_TOKEN detected.", flush=True)


def pool_tubelet_tokens_guarded(
    tokens_thd: np.ndarray,
    tubelet_mask_thw: np.ndarray,
    radii: tuple[int, ...] = (0, 1, 2),
    min_coverage: float = DEFAULT_MIN_MASK_COVERAGE,
) -> dict[str, Any]:
    """Pool dense ``[T', H, W, D]`` patch tokens with dilated ``[T', H, W]`` masks.

    Falls back cleanly to ``z_glob`` (so ``z_ring - z_glob == 0``) whenever a dilated mask
    is empty OR covers strictly less than ``min_coverage`` (default 2%) of the tubelet.
    """
    toks = np.asarray(tokens_thd, dtype=np.float32)
    mask = (np.asarray(tubelet_mask_thw) > 0).astype(np.uint8)
    if toks.ndim != 4:
        raise ValueError(f"Expected tokens [T', H, W, D], got {toks.shape}")
    if mask.shape != toks.shape[:3]:
        raise ValueError(f"Mask shape {mask.shape} does not match token spatial dims {toks.shape[:3]}")

    d_dim = toks.shape[-1]
    z_glob = toks.reshape(-1, d_dim).mean(axis=0).astype(np.float32)
    out: dict[str, Any] = {"z_glob": z_glob}
    thr = float(min_coverage)
    for r in radii:
        dil, _ = dilate_14x14_masks(mask, r_dil=int(r))
        sel = dil > 0
        cov = float(sel.mean())
        out[f"coverage_r{r}"] = cov
        if (not sel.any()) or (cov < thr):
            out[f"z_r{r}"] = z_glob.copy()
            out[f"fallback_r{r}"] = True
        else:
            out[f"z_r{r}"] = toks[sel].mean(axis=0).astype(np.float32)
            out[f"fallback_r{r}"] = False
    return out


def _find_local_stage_source(
    tar_name: str,
    work_dir: Path,
    *,
    stage_tag: str,
    search_roots: tuple[Path, ...] = (Path("/kaggle/input"),),
) -> Path | None:
    local_tar = Path(work_dir) / tar_name
    if local_tar.is_file():
        return local_tar
    existing = [Path(r) for r in search_roots if Path(r).is_dir()]
    for root in existing:
        for match in sorted(root.rglob(tar_name)):
            if match.is_file():
                return match
    for root in existing:
        for manifest_path in sorted(root.rglob("manifest.json")):
            shards_dir = manifest_path.parent / "shards"
            if not (shards_dir.is_dir() and any(shards_dir.glob("*.npz"))):
                continue
            try:
                meta = json.loads(manifest_path.read_text(encoding="utf-8"))
                if meta.get("stage") == stage_tag:
                    return manifest_path.parent
            except Exception:
                continue
    return None


def hydrate_stage_shards(
    tar_name: str,
    dest_dir: Path,
    work_dir: Path,
    *,
    stage_tag: str,
    explicit_source: str | None = None,
    rclone_remote: str | None = None,
    search_roots: tuple[Path, ...] = (Path("/kaggle/input"),),
    dry_run: bool = False,
) -> int:
    """Hydrate existing `.npz` shards from explicit path, `/kaggle/working`, `/kaggle/input`, or Drive."""
    src_path: Path | None = None
    if explicit_source is not None and str(explicit_source).strip() and str(explicit_source).strip().lower() != "auto":
        cand = Path(explicit_source)
        if not cand.exists():
            raise FileNotFoundError(f"Explicit resume source not found: {cand}")
        src_path = cand
    else:
        src_path = _find_local_stage_source(tar_name, work_dir, stage_tag=stage_tag, search_roots=search_roots)

    if src_path is None and rclone_remote and not dry_run:
        resume_dir = Path(work_dir) / "_drive_resume"
        remote_file = f"{str(rclone_remote).rstrip('/')}/{tar_name}"
        try:
            download_tar_from_drive(remote_file, resume_dir, dry_run=False)
            dl_tar = resume_dir / tar_name
            if dl_tar.is_file():
                src_path = dl_tar
        except subprocess.CalledProcessError:
            print(f"[gate2:resume] No existing remote archive at {remote_file} (starting fresh).", flush=True)

    if src_path is None:
        return 0
    count = unpack_primitives_source(src_path, dest_dir)
    print(f"[gate2:resume] Hydrated {count} shard(s) into {dest_dir} from {src_path}", flush=True)
    return count


def _flush_gate2_checkpoint(
    shard_paths: list[Path],
    out_tar: Path,
    manifest: dict[str, Any],
    rclone_remote: str | None,
    *,
    is_intermediate: bool,
    dry_run: bool,
    fatal_rclone: bool = True,
) -> dict[str, Any]:
    """Bundle local `.tar` and upload to Google Drive. Raises on upload failure when `fatal_rclone=True`."""
    _bundle_shards_tar(shard_paths, out_tar, manifest)
    tar_mb = out_tar.stat().st_size / (1024 * 1024)
    tag = "CHECKPOINT" if is_intermediate else "FINAL"
    try:
        rc = upload_tar_to_drive(out_tar, rclone_remote, delete_local_after_verify=False, dry_run=dry_run)
    except Exception as exc:
        print(
            f"[gate2:{tag}] ERROR: rclone upload failed (local tar at {out_tar}): "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )
        if fatal_rclone:
            raise
        rc = {"uploaded": False, "error": f"{type(exc).__name__}: {exc}"}
    print(
        f"[gate2:{tag}] shards={len(shard_paths)} | tar={out_tar.name} ({tar_mb:.2f} MB) | "
        f"uploaded={rc.get('uploaded', False)}",
        flush=True,
    )
    return rc


def _track_worker_loop(
    device_str: str,
    task_q: Any,
    result_q: Any,
    stop_event: Any,
    tracker_name: str,
    prompter_mode: str,
    ckpt_path: Path | None,
    weights_dir: Path,
    tmp_dir: Path,
    fps: float,
    max_frames: int | None,
    seed: int,
) -> None:
    seed_everything(seed)
    tracker = create_tracker(
        tracker_name,
        device=device_str,
        ckpt_path=ckpt_path,
        weights_dir=weights_dir,
        prompter_mode=prompter_mode,
        seed=seed,
    )
    while not stop_event.is_set():
        try:
            vid = task_q.get(timeout=1.0)
        except queue.Empty:
            if task_q.empty():
                break
            continue
        if vid is None or stop_event.is_set():
            break
        shard_path = tmp_dir / f"{vid.video_id}.npz"
        if shard_path.is_file():
            result_q.put(("ok", vid.video_id, str(shard_path), True, 0.0))
            continue
        t0 = time.monotonic()
        try:
            prim = tracker.track_video(
                Path(vid.video_path),
                fps=fps,
                max_frames=max_frames,
                domain="aixsuture",
            )
            if prim.get("skipped"):
                result_q.put(("err", vid.video_id, f"skipped: {prim.get('compatibility')}", False, 0.0))
                continue
            _save_primitives_npz(shard_path, prim)
            elapsed = time.monotonic() - t0
            print(
                f"[gate2:track:{device_str}] {vid.video_id} | frames={prim['num_frames']} | "
                f"fps={prim['fps_measured']:.2f} | {elapsed:.1f}s",
                flush=True,
            )
            result_q.put(("ok", vid.video_id, str(shard_path), False, elapsed))
        except Exception as exc:
            print(f"[gate2:track:{device_str}] ERROR {vid.video_id}: {type(exc).__name__}: {exc}", flush=True)
            result_q.put(("err", vid.video_id, f"{type(exc).__name__}: {exc}", False, 0.0))
        finally:
            gc.collect()
            if device_str.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
    result_q.put(("done", device_str))


def run_aixsuture_tracking(
    videos: list[AixSutureVideo],
    *,
    tracker_name: str = "sam2_tiny_512",
    prompter_mode: str = "grounding_dino",
    ckpt_path: Path | None = None,
    weights_dir: Path = Path("/tmp/gate2_weights"),
    tmp_dir: Path = Path("/tmp/gate2/primitives"),
    out_tar: Path | None = None,
    fps: float = DEFAULT_TRACK_FPS,
    max_frames: int | None = None,
    num_gpus: int | None = None,
    rclone_remote: str | None = None,
    max_runtime_hours: float = DEFAULT_MAX_RUNTIME_HOURS,
    deadline_monotonic: float | None = None,
    checkpoint_interval_min: float = DEFAULT_CHECKPOINT_INTERVAL_MIN,
    fatal_rclone: bool = True,
    mock: bool = False,
    dry_run: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Stage A: Track all AIxSuture videos (default 5 FPS) with hourly Drive commits & resume."""
    eff_tracker = "mock" if mock else tracker_name
    eff_prompter = "auto_salience" if mock else prompter_mode
    tmp_dir = Path(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    if out_tar is None:
        out_tar = Path("/kaggle/working") / primitives_tar_name(fps)
    out_tar = Path(out_tar)

    devices = ["cpu"] if mock and (num_gpus is None or num_gpus == 0) else resolve_devices(num_gpus)
    n_workers = min(len(devices), max(1, len(videos)))
    devices = devices[:n_workers]

    staged_ckpt = prestage_tracker_weights(eff_tracker, weights_dir, ckpt_path)
    prestage_prompter_weights(eff_prompter, weights_dir)

    t_start = time.monotonic()
    eff_deadline = (
        float(deadline_monotonic)
        if deadline_monotonic is not None
        else (t_start + float(max_runtime_hours) * 3600.0 if max_runtime_hours > 0 else float("inf"))
    )
    ckpt_interval_s = float(checkpoint_interval_min) * 60.0 if checkpoint_interval_min > 0 else float("inf")
    last_ckpt_t = t_start
    completed_since_ckpt = 0
    checkpoints_flushed = 0
    stopped_due_to_time_limit = False

    shard_paths: list[Path] = []
    errors: list[dict[str, str]] = []

    def _manifest(is_inter: bool) -> dict[str, Any]:
        return {
            "stage": "gate2_track",
            "tracker": eff_tracker,
            "prompter": eff_prompter,
            "fps": float(fps),
            "num_videos_requested": len(videos),
            "num_videos_completed": len(shard_paths),
            "is_intermediate_checkpoint": is_inter,
            "stopped_due_to_time_limit": stopped_due_to_time_limit,
            "checkpoints_flushed": checkpoints_flushed,
            "errors": errors,
        }

    def _maybe_flush(now_t: float) -> None:
        nonlocal last_ckpt_t, checkpoints_flushed, completed_since_ckpt
        if completed_since_ckpt <= 0 or (now_t - last_ckpt_t) < ckpt_interval_s:
            return
        checkpoints_flushed += 1
        _flush_gate2_checkpoint(
            shard_paths,
            out_tar,
            _manifest(True),
            rclone_remote,
            is_intermediate=True,
            dry_run=dry_run,
            fatal_rclone=fatal_rclone,
        )
        last_ckpt_t = now_t
        completed_since_ckpt = 0

    if n_workers == 1:
        seed_everything(seed)
        tracker = create_tracker(
            eff_tracker,
            device=devices[0],
            ckpt_path=staged_ckpt,
            weights_dir=weights_dir,
            prompter_mode=eff_prompter,
            seed=seed,
        )
        for vid in videos:
            if time.monotonic() >= eff_deadline:
                stopped_due_to_time_limit = True
                break
            sp = tmp_dir / f"{vid.video_id}.npz"
            if sp.is_file():
                shard_paths.append(sp)
                continue
            prim = tracker.track_video(Path(vid.video_path), fps=fps, max_frames=max_frames, domain="aixsuture")
            if prim.get("skipped"):
                errors.append({"video_id": vid.video_id, "error": "skipped"})
                continue
            _save_primitives_npz(sp, prim)
            shard_paths.append(sp)
            completed_since_ckpt += 1
            _maybe_flush(time.monotonic())
    else:
        ctx = mp.get_context("spawn")
        task_q = ctx.Queue()
        result_q = ctx.Queue()
        stop_event = ctx.Event()
        for vid in videos:
            task_q.put(vid)
        for _ in range(n_workers):
            task_q.put(None)
        procs = [
            ctx.Process(
                target=_track_worker_loop,
                args=(
                    dev,
                    task_q,
                    result_q,
                    stop_event,
                    eff_tracker,
                    eff_prompter,
                    staged_ckpt,
                    weights_dir,
                    tmp_dir,
                    fps,
                    max_frames,
                    seed + i,
                ),
            )
            for i, dev in enumerate(devices)
        ]
        for p in procs:
            p.start()
        done_cnt = 0
        try:
            while done_cnt < n_workers:
                if not stopped_due_to_time_limit and time.monotonic() >= eff_deadline:
                    stopped_due_to_time_limit = True
                    stop_event.set()
                try:
                    msg = result_q.get(timeout=5.0)
                except queue.Empty:
                    _maybe_flush(time.monotonic())
                    if all(not p.is_alive() for p in procs):
                        break
                    continue
                if msg[0] == "done":
                    done_cnt += 1
                elif msg[0] == "ok":
                    shard_paths.append(Path(msg[2]))
                    if not msg[3]:
                        completed_since_ckpt += 1
                elif msg[0] == "err":
                    errors.append({"video_id": msg[1], "error": msg[2]})
                _maybe_flush(time.monotonic())
        finally:
            stop_event.set()
            for p in procs:
                p.join(timeout=30.0)

    rc = _flush_gate2_checkpoint(
        shard_paths,
        out_tar,
        _manifest(False),
        rclone_remote,
        is_intermediate=False,
        dry_run=dry_run,
        fatal_rclone=fatal_rclone,
    )
    return {**_manifest(False), "out_tar": str(out_tar), "elapsed_s": round(time.monotonic() - t_start, 2), "rclone": rc}


def _load_tubelet_masks(prim_path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    with np.load(prim_path, allow_pickle=False) as d:
        t_shape = tuple(int(v) for v in d["window_masks_8x14x14_shape"])
        tubelets = unpack_binary_masks(d["window_masks_8x14x14_packed"], grid_size=GRID_SIZE).reshape(t_shape)
        bounds = np.asarray(d["window_bounds"], dtype=np.float32)
        dur = float(d["duration_s"])
    return tubelets, bounds, dur


def _encode_video_pass2(
    video: AixSutureVideo,
    prim_path: Path,
    encoder: Any,
    min_coverage: float,
    mock: bool,
    seed: int,
) -> dict[str, Any]:
    tubelets, prim_bounds, prim_dur = _load_tubelet_masks(prim_path)
    clips, win_bounds, vid_dur = decode_video_windows(
        Path(video.video_path),
        window_s=WINDOW_S,
        stride_s=STRIDE_S,
        num_frames=WINDOW_FRAMES,
        crop_size=CROP_SIZE,
    )
    n_win = min(len(clips), tubelets.shape[0])
    if n_win == 0:
        raise RuntimeError(f"Zero aligned windows for {video.video_id} (clips={len(clips)}, tubelets={tubelets.shape[0]})")

    z_glob_list, z_r0_list, z_r1_list, z_r2_list = [], [], [], []
    fb_r0 = fb_r1 = fb_r2 = 0
    for w_idx in range(n_win):
        clip = clips[w_idx]
        if mock:
            toks = _mock_tubelet_tokens(clip, video.video_id, w_idx, seed=seed)
        else:
            dev = encoder.device
            with torch.inference_mode(), torch.autocast(dev.type, enabled=dev.type == "cuda"):
                tensor = torch.from_numpy(clip).to(dev, dtype=torch.float32)
                mean = tensor.new_tensor((0.485, 0.456, 0.406))
                std = tensor.new_tensor((0.229, 0.224, 0.225))
                x = ((tensor / 255.0 - mean) / std).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
                raw = encoder.model([[x]], clip_indices=None)[0]
            toks = _reshape_surgmotion_tokens(raw, tubelet_t=TUBELET_T, grid_size=GRID_SIZE)

        pooled = pool_tubelet_tokens_guarded(toks, tubelets[w_idx], radii=(0, 1, 2), min_coverage=min_coverage)
        z_glob_list.append(pooled["z_glob"].astype(np.float16))
        z_r0_list.append(pooled["z_r0"].astype(np.float16))
        z_r1_list.append(pooled["z_r1"].astype(np.float16))
        z_r2_list.append(pooled["z_r2"].astype(np.float16))
        fb_r0 += int(pooled["fallback_r0"])
        fb_r1 += int(pooled["fallback_r1"])
        fb_r2 += int(pooled["fallback_r2"])

    denom = float(max(n_win, 1))
    return {
        "z_glob": np.stack(z_glob_list, axis=0),
        "z_r0": np.stack(z_r0_list, axis=0),
        "z_r1": np.stack(z_r1_list, axis=0),
        "z_r2": np.stack(z_r2_list, axis=0),
        "window_bounds": win_bounds[:n_win].astype(np.float32) if win_bounds.shape[0] >= n_win else prim_bounds[:n_win],
        "duration_s": np.float32(prim_dur if np.isfinite(prim_dur) and prim_dur > 0 else vid_dur),
        "fallback_rates": np.array([fb_r0 / denom, fb_r1 / denom, fb_r2 / denom], dtype=np.float32),
    }


def _pass2_worker_loop(
    device_str: str,
    task_q: Any,
    result_q: Any,
    stop_event: Any,
    prim_dir: Path,
    out_dir: Path,
    ckpt_path: Path | None,
    upstream_dir: Path,
    min_coverage: float,
    mock: bool,
    seed: int,
) -> None:
    seed_everything(seed)
    encoder = None if mock else _load_real_encoder(device_str, ckpt_path, upstream_dir)
    while not stop_event.is_set():
        try:
            vid = task_q.get(timeout=1.0)
        except queue.Empty:
            if task_q.empty():
                break
            continue
        if vid is None or stop_event.is_set():
            break
        out_path = out_dir / f"{vid.video_id}.npz"
        if out_path.is_file():
            result_q.put(("ok", vid.video_id, str(out_path), True))
            continue
        prim_path = prim_dir / f"{vid.video_id}.npz"
        if not prim_path.is_file():
            result_q.put(("err", vid.video_id, f"missing_primitives: {prim_path}"))
            continue
        t0 = time.monotonic()
        try:
            arrays = _encode_video_pass2(vid, prim_path, encoder, min_coverage=min_coverage, mock=mock, seed=seed)
            _save_npz_atomic(out_path, **arrays)
            elapsed = time.monotonic() - t0
            print(
                f"[gate2:pass2:{device_str}] {vid.video_id} | windows={arrays['z_glob'].shape[0]} | "
                f"fb_r1={float(arrays['fallback_rates'][1]):.3f} | {elapsed:.1f}s",
                flush=True,
            )
            result_q.put(("ok", vid.video_id, str(out_path), False))
        except Exception as exc:
            print(f"[gate2:pass2:{device_str}] ERROR {vid.video_id}: {type(exc).__name__}: {exc}", flush=True)
            result_q.put(("err", vid.video_id, f"{type(exc).__name__}: {exc}"))
        finally:
            gc.collect()
            if device_str.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
    result_q.put(("done", device_str))


def run_aixsuture_pass2_pooling(
    videos: list[AixSutureVideo],
    *,
    prim_dir: Path = Path("/tmp/gate2/primitives"),
    out_dir: Path = Path("/tmp/gate2/pass2"),
    out_tar: Path = Path("/kaggle/working/aixsuture_314_pass2_embeddings.tar"),
    upstream_dir: Path = Path("/tmp/gate2_upstream"),
    surgmotion_ckpt: Path | None = None,
    min_coverage: float = DEFAULT_MIN_MASK_COVERAGE,
    num_gpus: int | None = None,
    rclone_remote: str | None = None,
    max_runtime_hours: float = DEFAULT_MAX_RUNTIME_HOURS,
    deadline_monotonic: float | None = None,
    checkpoint_interval_min: float = DEFAULT_CHECKPOINT_INTERVAL_MIN,
    fatal_rclone: bool = True,
    mock: bool = False,
    dry_run: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Stage B: Single-pass frozen SurgMotion-vitl pooling (`z_glob/r0/r1/r2`) with 2% fallback."""
    prim_dir = Path(prim_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_tar = Path(out_tar)
    devices = ["cpu"] if mock and (num_gpus is None or num_gpus == 0) else resolve_devices(num_gpus)
    n_workers = min(len(devices), max(1, len(videos)))
    devices = devices[:n_workers]

    staged_ckpt = None if mock else _ensure_surgmotion_staged(upstream_dir, surgmotion_ckpt)
    t_start = time.monotonic()
    eff_deadline = (
        float(deadline_monotonic)
        if deadline_monotonic is not None
        else (t_start + float(max_runtime_hours) * 3600.0 if max_runtime_hours > 0 else float("inf"))
    )
    ckpt_interval_s = float(checkpoint_interval_min) * 60.0 if checkpoint_interval_min > 0 else float("inf")
    last_ckpt_t = t_start
    completed_since_ckpt = 0
    checkpoints_flushed = 0
    stopped_due_to_time_limit = False

    shard_paths: list[Path] = []
    errors: list[dict[str, str]] = []

    def _manifest(is_inter: bool) -> dict[str, Any]:
        return {
            "stage": "gate2_pass2",
            "backbone": "mock" if mock else "surgmotion_vitl",
            "min_mask_coverage": float(min_coverage),
            "num_videos_requested": len(videos),
            "num_videos_completed": len(shard_paths),
            "is_intermediate_checkpoint": is_inter,
            "stopped_due_to_time_limit": stopped_due_to_time_limit,
            "checkpoints_flushed": checkpoints_flushed,
            "errors": errors,
        }

    def _maybe_flush(now_t: float) -> None:
        nonlocal last_ckpt_t, checkpoints_flushed, completed_since_ckpt
        if completed_since_ckpt <= 0 or (now_t - last_ckpt_t) < ckpt_interval_s:
            return
        checkpoints_flushed += 1
        _flush_gate2_checkpoint(
            shard_paths,
            out_tar,
            _manifest(True),
            rclone_remote,
            is_intermediate=True,
            dry_run=dry_run,
            fatal_rclone=fatal_rclone,
        )
        last_ckpt_t = now_t
        completed_since_ckpt = 0

    if n_workers == 1:
        seed_everything(seed)
        encoder = None if mock else _load_real_encoder(devices[0], staged_ckpt, upstream_dir)
        for vid in videos:
            if time.monotonic() >= eff_deadline:
                stopped_due_to_time_limit = True
                break
            out_path = out_dir / f"{vid.video_id}.npz"
            if out_path.is_file():
                shard_paths.append(out_path)
                continue
            prim_path = prim_dir / f"{vid.video_id}.npz"
            if not prim_path.is_file():
                errors.append({"video_id": vid.video_id, "error": f"missing_primitives: {prim_path}"})
                continue
            arrays = _encode_video_pass2(vid, prim_path, encoder, min_coverage=min_coverage, mock=mock, seed=seed)
            _save_npz_atomic(out_path, **arrays)
            shard_paths.append(out_path)
            completed_since_ckpt += 1
            _maybe_flush(time.monotonic())
    else:
        ctx = mp.get_context("spawn")
        task_q = ctx.Queue()
        result_q = ctx.Queue()
        stop_event = ctx.Event()
        for vid in videos:
            task_q.put(vid)
        for _ in range(n_workers):
            task_q.put(None)
        procs = [
            ctx.Process(
                target=_pass2_worker_loop,
                args=(
                    dev,
                    task_q,
                    result_q,
                    stop_event,
                    prim_dir,
                    out_dir,
                    staged_ckpt,
                    upstream_dir,
                    min_coverage,
                    mock,
                    seed + i,
                ),
            )
            for i, dev in enumerate(devices)
        ]
        for p in procs:
            p.start()
        done_cnt = 0
        try:
            while done_cnt < n_workers:
                if not stopped_due_to_time_limit and time.monotonic() >= eff_deadline:
                    stopped_due_to_time_limit = True
                    stop_event.set()
                try:
                    msg = result_q.get(timeout=5.0)
                except queue.Empty:
                    _maybe_flush(time.monotonic())
                    if all(not p.is_alive() for p in procs):
                        break
                    continue
                if msg[0] == "done":
                    done_cnt += 1
                elif msg[0] == "ok":
                    shard_paths.append(Path(msg[2]))
                    if not msg[3]:
                        completed_since_ckpt += 1
                elif msg[0] == "err":
                    errors.append({"video_id": msg[1], "error": msg[2]})
                _maybe_flush(time.monotonic())
        finally:
            stop_event.set()
            for p in procs:
                p.join(timeout=30.0)

    rc = _flush_gate2_checkpoint(
        shard_paths,
        out_tar,
        _manifest(False),
        rclone_remote,
        is_intermediate=False,
        dry_run=dry_run,
        fatal_rclone=fatal_rclone,
    )
    return {**_manifest(False), "out_tar": str(out_tar), "elapsed_s": round(time.monotonic() - t_start, 2), "rclone": rc}


__all__ = [
    "AixSutureVideo",
    "discover_aixsuture_excel",
    "hydrate_stage_shards",
    "load_aixsuture_videos",
    "pool_tubelet_tokens_guarded",
    "preflight_rclone_and_hf",
    "primitives_tar_name",
    "run_aixsuture_pass2_pooling",
    "run_aixsuture_tracking",
]
