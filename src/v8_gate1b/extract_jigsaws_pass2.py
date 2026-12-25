"""Gate 1B two-stage JIGSAWS extractor: 15 FPS OD-1 tracking + Pass-2 SurgMotion pooling.

Stage A (`track`):
- Runs locked OD-1 tracker (`sam2_tiny_512` + `GroundingDINO-tiny`) @ 15 FPS on all
  103 JIGSAWS capture1 trials across GPU T4 x2 spawn workers with resume, hourly
  rclone checkpoints, and an 11 h graceful cap.
- Bundles compact `.npz` primitives into `jigsaws_103_primitives.tar` (< 40 MB).

Stage B (`pass2`):
- Runs frozen `SurgMotion-vitl` (16 s @ 1 FPS / 224x224, 8 s stride) ONCE per trial.
- Pools dense `[8, 14, 14, 1024]` patch tokens strictly ON THE FLY (never caching 3 MB
  token maps) into `float16` vectors: `z_glob`, `z_r0`, `z_r1`, `z_r2`, automatically
  falling back to `z_glob` on empty tubelet slices.
- Bundles shards into `jigsaws_103_pass2_embeddings.tar` (< 120 MB).
"""

from __future__ import annotations

import gc
import hashlib
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import shutil
import tarfile
from tempfile import NamedTemporaryFile
import time
from typing import Any

import numpy as np
import torch

from src.v8_gate0.extract_surgmotion_global import (
    _ensure_surgmotion_staged,
    _load_real_encoder,
    _save_npz_atomic,
    decode_video_windows,
    resolve_devices,
)
from src.v8_gate1a.rclone_utils import upload_tar_to_drive
from src.v8_gate1a.trackers import (
    create_tracker,
    dilate_14x14_masks,
    prestage_tracker_weights,
    unpack_binary_masks,
)
from src.v8_gate1a.prompters import prestage_prompter_weights
from src.v8_gate1b import (
    CROP_SIZE,
    FEATURE_DIM,
    GRID_SIZE,
    STRIDE_S,
    TARGET_FPS,
    TUBELET_T,
    WINDOW_FRAMES,
    WINDOW_S,
    seed_everything,
)
from src.v8_gate1b.jigsaws_io import JigsawsTrial


# ---------------------------------------------------------------------------
# On-the-fly dilated peritool-ring token pooling (zero token-map disk cache)
# ---------------------------------------------------------------------------


def pool_tubelet_tokens(
    tokens_thd: np.ndarray,
    tubelet_mask_thw: np.ndarray,
    radii: tuple[int, ...] = (0, 1, 2),
) -> dict[str, Any]:
    """Pool dense ``[T', H, W, D]`` patch tokens with dilated ``[T', H, W]`` masks.

    Automatically falls back to ``z_glob`` when a dilated mask is empty so no NaN
    or zero-vector ever enters downstream MIL heads.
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
    for r in radii:
        dil, _ = dilate_14x14_masks(mask, r_dil=int(r))
        sel = dil > 0
        if sel.any():
            out[f"z_r{r}"] = toks[sel].mean(axis=0).astype(np.float32)
            out[f"empty_r{r}"] = False
        else:
            out[f"z_r{r}"] = z_glob.copy()
            out[f"empty_r{r}"] = True
    return out


def _reshape_surgmotion_tokens(
    raw_out: torch.Tensor,
    tubelet_t: int = TUBELET_T,
    grid_size: int = GRID_SIZE,
) -> np.ndarray:
    """Reshape SurgMotion encoder output to ``[8, 14, 14, D]`` float32 array."""
    t = raw_out.detach().float()
    if t.ndim == 3 and t.shape[0] == 1:
        t = t[0]
    if t.ndim == 4:
        # [T', H, W, D]
        if t.shape[:3] == (tubelet_t, grid_size, grid_size):
            return t.cpu().numpy()
        raise ValueError(f"Unexpected 4D SurgMotion token shape: {tuple(t.shape)}")
    expected_n = tubelet_t * grid_size * grid_size
    if t.ndim == 2 and t.shape[0] == expected_n:
        return t.reshape(tubelet_t, grid_size, grid_size, t.shape[1]).cpu().numpy()
    raise ValueError(
        f"Expected SurgMotion token count {expected_n} ({tubelet_t}x{grid_size}x{grid_size}), got shape {tuple(t.shape)}"
    )


def _mock_tubelet_tokens(clip_thwc: np.ndarray, trial_id: str, win_idx: int, seed: int = 42) -> np.ndarray:
    """Deterministic stub matching SurgMotion dense token tensor ``[8, 14, 14, 1024]``."""
    digest = hashlib.sha256(f"{seed}:{trial_id}:{win_idx}".encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:4], "little"))
    # Compute coarse brightness signal per tubelet/grid cell so masked vs global pooling genuinely differ.
    small = clip_thwc.reshape(TUBELET_T, 2, CROP_SIZE, CROP_SIZE, 3).mean(axis=(1, 4))  # [8, 224, 224]
    cell = small.reshape(TUBELET_T, GRID_SIZE, 16, GRID_SIZE, 16).mean(axis=(2, 4)) / 255.0  # [8, 14, 14]
    noise = rng.normal(0.0, 0.15, size=(TUBELET_T, GRID_SIZE, GRID_SIZE, FEATURE_DIM)).astype(np.float32)
    return noise + cell[:, :, :, None].astype(np.float32) * 0.5


def _bundle_shards_tar(shard_paths: list[Path], out_tar: Path, manifest: dict[str, Any]) -> Path:
    manifest_bytes = json.dumps(manifest, indent=2).encode("utf-8")
    out_tar = Path(out_tar)
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out_tar.parent, suffix=".tmp.tar", delete=False) as tf:
        tmp_tar = Path(tf.name)
    try:
        with tarfile.open(tmp_tar, "w") as tar:
            info = tarfile.TarInfo(name="manifest.json")
            info.size = len(manifest_bytes)
            tar.addfile(info, io.BytesIO(manifest_bytes))
            for sp in sorted(shard_paths):
                if sp.is_file():
                    tar.add(sp, arcname=f"shards/{sp.name}")
        os.replace(tmp_tar, out_tar)
    finally:
        tmp_tar.unlink(missing_ok=True)
    return out_tar


def unpack_primitives_source(source: Path, dest_dir: Path) -> int:
    """Hydrate primitive ``.npz`` shards from a ``.tar`` archive or directory into ``dest_dir``.

    Flattens archive members like ``shards/<trial_id>.npz`` or directory files under
    ``shards/*.npz`` / ``*.npz`` into ``dest_dir/<trial_id>.npz`` using basename-only paths
    (no path traversal) and skips files that already exist in ``dest_dir``.
    Returns the number of ``.npz`` shard files present in ``dest_dir`` from ``source``.
    """
    src = Path(source)
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        raise FileNotFoundError(f"Primitives source not found: {src}")

    hydrated = 0
    if src.is_file():
        with tarfile.open(src, "r:*") as tar:
            for member in tar.getmembers():
                if not member.isfile():
                    continue
                name = Path(member.name).name
                if not name.endswith(".npz"):
                    continue
                target = dest / name
                if target.is_file():
                    hydrated += 1
                    continue
                extracted = tar.extractfile(member)
                if extracted is None:
                    continue
                with NamedTemporaryFile(dir=dest, suffix=".tmp.npz", delete=False) as tf:
                    tmp_path = Path(tf.name)
                    shutil.copyfileobj(extracted, tf)
                os.replace(tmp_path, target)
                hydrated += 1
    elif src.is_dir():
        candidates = sorted(src.glob("shards/*.npz")) + sorted(src.glob("*.npz"))
        seen: set[str] = set()
        for fp in candidates:
            if not fp.is_file() or fp.name in seen:
                continue
            seen.add(fp.name)
            target = dest / fp.name
            if not target.is_file():
                shutil.copy2(fp, target)
            hydrated += 1
    else:
        raise ValueError(f"Unsupported primitives source: {src}")
    return hydrated


def discover_primitives_source(
    work_dir: Path,
    search_roots: tuple[Path, ...] = (Path("/kaggle/input"),),
) -> Path | None:
    """Locate ``jigsaws_103_primitives.tar`` or an extracted primitives folder."""
    local_tar = Path(work_dir) / "jigsaws_103_primitives.tar"
    if local_tar.is_file():
        return local_tar

    existing_roots = [Path(r) for r in search_roots if Path(r).is_dir()]
    for root in existing_roots:
        for match in sorted(root.rglob("jigsaws_103_primitives.tar")):
            if match.is_file():
                return match

    for root in existing_roots:
        for manifest_path in sorted(root.rglob("manifest.json")):
            shards_dir = manifest_path.parent / "shards"
            if shards_dir.is_dir() and any(shards_dir.glob("*.npz")):
                return manifest_path.parent

    for root in existing_roots:
        for d in sorted(root.rglob("*")):
            if not d.is_dir():
                continue
            low = d.name.lower()
            if "jigsaws" in low and "primitives" in low:
                if any(d.glob("*.npz")) or ((d / "shards").is_dir() and any((d / "shards").glob("*.npz"))):
                    return d
    return None


def _flush_stage_checkpoint(
    shard_paths: list[Path],
    out_tar: Path,
    manifest: dict[str, Any],
    rclone_remote: str | None,
    *,
    is_intermediate: bool,
    dry_run: bool,
) -> dict[str, Any]:
    _bundle_shards_tar(shard_paths, out_tar, manifest)
    tar_mb = out_tar.stat().st_size / (1024 * 1024)
    tag = "CHECKPOINT" if is_intermediate else "FINAL"
    try:
        rc = upload_tar_to_drive(out_tar, rclone_remote, delete_local_after_verify=False, dry_run=dry_run)
    except Exception as exc:
        print(
            f"[gate1b:{tag}] WARNING: rclone upload failed (local tar preserved at {out_tar}): "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )
        rc = {"uploaded": False, "error": f"{type(exc).__name__}: {exc}"}
    print(f"[gate1b:{tag}] shards={len(shard_paths)} | tar={out_tar.name} ({tar_mb:.2f} MB) | uploaded={rc.get('uploaded', False)}", flush=True)
    return rc


def _save_primitives_npz(path: Path, prim: dict[str, Any]) -> None:
    centroids = np.asarray(prim["centroids"], dtype=np.float32)
    occ = np.asarray(prim["occlusion_flags"], dtype=bool)
    _save_npz_atomic(
        path,
        timestamps_s=np.asarray(prim["timestamps_s"], dtype=np.float32),
        masks_14x14_packed=np.asarray(prim["masks_14x14_packed"], dtype=np.uint8),
        masks_14x14_shape=np.asarray(prim["masks_14x14_shape"], dtype=np.int32),
        window_masks_8x14x14_packed=np.asarray(prim["window_masks_8x14x14_packed"], dtype=np.uint8),
        window_masks_8x14x14_shape=np.asarray(prim["window_masks_8x14x14_shape"], dtype=np.int32),
        window_bounds=np.asarray(prim["window_bounds"], dtype=np.float32),
        centroids=centroids,
        tip_points=np.asarray(prim.get("tip_points", centroids), dtype=np.float32),
        boxes=np.asarray(prim["boxes"], dtype=np.float32),
        areas=np.asarray(prim["areas"], dtype=np.float32),
        angles=np.asarray(prim["angles"], dtype=np.float32),
        confidences=np.asarray(prim["confidences"], dtype=np.float32),
        occlusion_flags=occ,
        flood_flags=np.asarray(prim.get("flood_flags", np.zeros_like(occ, dtype=bool)), dtype=bool),
        duration_s=np.float32(prim["duration_s"]),
        fps_measured=np.float32(prim["fps_measured"]),
    )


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
            trial = task_q.get(timeout=1.0)
        except queue.Empty:
            if task_q.empty():
                break
            continue
        if trial is None or stop_event.is_set():
            break
        shard_path = tmp_dir / f"{trial.trial_id}.npz"
        if shard_path.is_file():
            result_q.put(("ok", trial.trial_id, str(shard_path), True, 0.0))
            continue
        t0 = time.monotonic()
        try:
            prim = tracker.track_video(
                Path(trial.video_path),
                fps=fps,
                max_frames=max_frames,
                domain="jigsaws",
            )
            if prim.get("skipped"):
                result_q.put(("err", trial.trial_id, f"skipped: {prim.get('compatibility')}", False, 0.0))
                continue
            _save_primitives_npz(shard_path, prim)
            elapsed = time.monotonic() - t0
            print(
                f"[track:{device_str}] {trial.trial_id} | frames={prim['num_frames']} | "
                f"fps={prim['fps_measured']:.2f} | {elapsed:.1f}s",
                flush=True,
            )
            result_q.put(("ok", trial.trial_id, str(shard_path), False, elapsed))
        except Exception as exc:
            print(f"[track:{device_str}] ERROR {trial.trial_id}: {type(exc).__name__}: {exc}", flush=True)
            result_q.put(("err", trial.trial_id, f"{type(exc).__name__}: {exc}", False, 0.0))
        finally:
            gc.collect()
            if device_str.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
    result_q.put(("done", device_str))


def run_jigsaws_tracking(
    trials: list[JigsawsTrial],
    *,
    tracker_name: str = "sam2_tiny_512",
    prompter_mode: str = "grounding_dino",
    ckpt_path: Path | None = None,
    weights_dir: Path = Path("/tmp/gate1b_weights"),
    tmp_dir: Path = Path("/tmp/gate1b_primitives"),
    out_tar: Path = Path("/kaggle/working/jigsaws_103_primitives.tar"),
    fps: float = TARGET_FPS,
    max_frames: int | None = None,
    num_gpus: int | None = None,
    rclone_remote: str | None = None,
    max_runtime_hours: float = 11.0,
    checkpoint_interval_min: float = 60.0,
    mock: bool = False,
    dry_run: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Stage A: Track all JIGSAWS trials @ 15 FPS and bundle `.npz` primitives."""
    eff_tracker = "mock" if mock else tracker_name
    eff_prompter = "auto_salience" if mock else prompter_mode
    tmp_dir = Path(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    devices = ["cpu"] if mock and (num_gpus is None or num_gpus == 0) else resolve_devices(num_gpus)
    n_workers = min(len(devices), max(1, len(trials)))
    devices = devices[:n_workers]

    staged_ckpt = prestage_tracker_weights(eff_tracker, weights_dir, ckpt_path)
    prestage_prompter_weights(eff_prompter, weights_dir)

    t_start = time.monotonic()
    deadline_s = float(max_runtime_hours) * 3600.0 if max_runtime_hours > 0 else float("inf")
    ckpt_interval_s = float(checkpoint_interval_min) * 60.0 if checkpoint_interval_min > 0 else float("inf")
    last_ckpt_t = t_start
    completed_since_ckpt = 0
    checkpoints_flushed = 0
    stopped_due_to_time_limit = False

    shard_paths: list[Path] = []
    errors: list[dict[str, str]] = []

    def _manifest(is_inter: bool) -> dict[str, Any]:
        return {
            "stage": "gate1b_track",
            "tracker": eff_tracker,
            "prompter": eff_prompter,
            "num_trials_requested": len(trials),
            "num_trials_completed": len(shard_paths),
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
        _flush_stage_checkpoint(shard_paths, out_tar, _manifest(True), rclone_remote, is_intermediate=True, dry_run=dry_run)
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
        for tr in trials:
            if (time.monotonic() - t_start) >= deadline_s:
                stopped_due_to_time_limit = True
                break
            sp = tmp_dir / f"{tr.trial_id}.npz"
            if sp.is_file():
                shard_paths.append(sp)
                continue
            prim = tracker.track_video(Path(tr.video_path), fps=fps, max_frames=max_frames, domain="jigsaws")
            if prim.get("skipped"):
                errors.append({"trial_id": tr.trial_id, "error": "skipped"})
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
        for tr in trials:
            task_q.put(tr)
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
                if not stopped_due_to_time_limit and (time.monotonic() - t_start) >= deadline_s:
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
                    errors.append({"trial_id": msg[1], "error": msg[2]})
                _maybe_flush(time.monotonic())
        finally:
            stop_event.set()
            for p in procs:
                p.join(timeout=30.0)

    rc = _flush_stage_checkpoint(shard_paths, out_tar, _manifest(False), rclone_remote, is_intermediate=False, dry_run=dry_run)
    return {**_manifest(False), "out_tar": str(out_tar), "elapsed_s": round(time.monotonic() - t_start, 2), "rclone": rc}


def _load_tubelet_masks_for_trial(prim_path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    with np.load(prim_path, allow_pickle=False) as d:
        t_shape = tuple(int(v) for v in d["window_masks_8x14x14_shape"])
        tubelets = unpack_binary_masks(d["window_masks_8x14x14_packed"], grid_size=GRID_SIZE).reshape(t_shape)
        bounds = np.asarray(d["window_bounds"], dtype=np.float32)
        dur = float(d["duration_s"])
    return tubelets, bounds, dur


def _encode_trial_pass2(
    trial: JigsawsTrial,
    prim_path: Path,
    encoder: Any,
    mock: bool,
    seed: int,
) -> dict[str, Any]:
    tubelets, prim_bounds, prim_dur = _load_tubelet_masks_for_trial(prim_path)
    clips, win_bounds, vid_dur = decode_video_windows(
        Path(trial.video_path),
        window_s=WINDOW_S,
        stride_s=STRIDE_S,
        num_frames=WINDOW_FRAMES,
        crop_size=CROP_SIZE,
    )
    n_win = min(len(clips), tubelets.shape[0])
    z_glob_list, z_r0_list, z_r1_list, z_r2_list = [], [], [], []
    emp_r0 = emp_r1 = emp_r2 = 0

    for w_idx in range(n_win):
        clip = clips[w_idx]
        if mock:
            toks = _mock_tubelet_tokens(clip, trial.trial_id, w_idx, seed=seed)
        else:
            dev = encoder.device
            with torch.inference_mode(), torch.autocast(dev.type, enabled=dev.type == "cuda"):
                tensor = torch.from_numpy(clip).to(dev, dtype=torch.float32)
                mean = tensor.new_tensor((0.485, 0.456, 0.406))
                std = tensor.new_tensor((0.229, 0.224, 0.225))
                x = ((tensor / 255.0 - mean) / std).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
                raw = encoder.model([[x]], clip_indices=None)[0]
            toks = _reshape_surgmotion_tokens(raw, tubelet_t=TUBELET_T, grid_size=GRID_SIZE)

        pooled = pool_tubelet_tokens(toks, tubelets[w_idx], radii=(0, 1, 2))
        z_glob_list.append(pooled["z_glob"].astype(np.float16))
        z_r0_list.append(pooled["z_r0"].astype(np.float16))
        z_r1_list.append(pooled["z_r1"].astype(np.float16))
        z_r2_list.append(pooled["z_r2"].astype(np.float16))
        emp_r0 += int(pooled["empty_r0"])
        emp_r1 += int(pooled["empty_r1"])
        emp_r2 += int(pooled["empty_r2"])

    denom = float(max(n_win, 1))
    return {
        "z_glob": np.stack(z_glob_list, axis=0),
        "z_r0": np.stack(z_r0_list, axis=0),
        "z_r1": np.stack(z_r1_list, axis=0),
        "z_r2": np.stack(z_r2_list, axis=0),
        "window_bounds": win_bounds[:n_win].astype(np.float32) if win_bounds.shape[0] >= n_win else prim_bounds[:n_win],
        "duration_s": np.float32(prim_dur if np.isfinite(prim_dur) and prim_dur > 0 else vid_dur),
        "empty_fallback_rates": np.array([emp_r0 / denom, emp_r1 / denom, emp_r2 / denom], dtype=np.float32),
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
    mock: bool,
    seed: int,
) -> None:
    seed_everything(seed)
    encoder = None if mock else _load_real_encoder(device_str, ckpt_path, upstream_dir)
    while not stop_event.is_set():
        try:
            trial = task_q.get(timeout=1.0)
        except queue.Empty:
            if task_q.empty():
                break
            continue
        if trial is None or stop_event.is_set():
            break
        out_path = out_dir / f"{trial.trial_id}.npz"
        if out_path.is_file():
            result_q.put(("ok", trial.trial_id, str(out_path), True))
            continue
        prim_path = prim_dir / f"{trial.trial_id}.npz"
        if not prim_path.is_file():
            result_q.put(("err", trial.trial_id, f"missing_primitives: {prim_path}"))
            continue
        t0 = time.monotonic()
        try:
            arrays = _encode_trial_pass2(trial, prim_path, encoder, mock=mock, seed=seed)
            _save_npz_atomic(out_path, **arrays)
            elapsed = time.monotonic() - t0
            print(
                f"[pass2:{device_str}] {trial.trial_id} | windows={arrays['z_glob'].shape[0]} | "
                f"emp_r1={float(arrays['empty_fallback_rates'][1]):.3f} | {elapsed:.1f}s",
                flush=True,
            )
            result_q.put(("ok", trial.trial_id, str(out_path), False))
        except Exception as exc:
            print(f"[pass2:{device_str}] ERROR {trial.trial_id}: {type(exc).__name__}: {exc}", flush=True)
            result_q.put(("err", trial.trial_id, f"{type(exc).__name__}: {exc}"))
        finally:
            gc.collect()
            if device_str.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
    result_q.put(("done", device_str))


def run_jigsaws_pass2_pooling(
    trials: list[JigsawsTrial],
    *,
    prim_dir: Path = Path("/tmp/gate1b_primitives"),
    out_dir: Path = Path("/tmp/gate1b_pass2"),
    out_tar: Path = Path("/kaggle/working/jigsaws_103_pass2_embeddings.tar"),
    upstream_dir: Path = Path("/tmp/gate1b_upstream"),
    surgmotion_ckpt: Path | None = None,
    num_gpus: int | None = None,
    rclone_remote: str | None = None,
    max_runtime_hours: float = 11.0,
    checkpoint_interval_min: float = 60.0,
    mock: bool = False,
    dry_run: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Stage B: Single-pass frozen SurgMotion-vitl on-the-fly ring pooling (`r0/r1/r2`)."""
    prim_dir = Path(prim_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    devices = ["cpu"] if mock and (num_gpus is None or num_gpus == 0) else resolve_devices(num_gpus)
    n_workers = min(len(devices), max(1, len(trials)))
    devices = devices[:n_workers]

    staged_ckpt = None if mock else _ensure_surgmotion_staged(upstream_dir, surgmotion_ckpt)
    t_start = time.monotonic()
    deadline_s = float(max_runtime_hours) * 3600.0 if max_runtime_hours > 0 else float("inf")
    ckpt_interval_s = float(checkpoint_interval_min) * 60.0 if checkpoint_interval_min > 0 else float("inf")
    last_ckpt_t = t_start
    completed_since_ckpt = 0
    checkpoints_flushed = 0
    stopped_due_to_time_limit = False

    shard_paths: list[Path] = []
    errors: list[dict[str, str]] = []

    def _manifest(is_inter: bool) -> dict[str, Any]:
        return {
            "stage": "gate1b_pass2",
            "backbone": "mock" if mock else "surgmotion_vitl",
            "num_trials_requested": len(trials),
            "num_trials_completed": len(shard_paths),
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
        _flush_stage_checkpoint(shard_paths, out_tar, _manifest(True), rclone_remote, is_intermediate=True, dry_run=dry_run)
        last_ckpt_t = now_t
        completed_since_ckpt = 0

    if n_workers == 1:
        seed_everything(seed)
        encoder = None if mock else _load_real_encoder(devices[0], staged_ckpt, upstream_dir)
        for tr in trials:
            if (time.monotonic() - t_start) >= deadline_s:
                stopped_due_to_time_limit = True
                break
            out_path = out_dir / f"{tr.trial_id}.npz"
            if out_path.is_file():
                shard_paths.append(out_path)
                continue
            prim_path = prim_dir / f"{tr.trial_id}.npz"
            if not prim_path.is_file():
                errors.append({"trial_id": tr.trial_id, "error": f"missing_primitives: {prim_path}"})
                continue
            arrays = _encode_trial_pass2(tr, prim_path, encoder, mock=mock, seed=seed)
            _save_npz_atomic(out_path, **arrays)
            shard_paths.append(out_path)
            completed_since_ckpt += 1
            _maybe_flush(time.monotonic())
    else:
        ctx = mp.get_context("spawn")
        task_q = ctx.Queue()
        result_q = ctx.Queue()
        stop_event = ctx.Event()
        for tr in trials:
            task_q.put(tr)
        for _ in range(n_workers):
            task_q.put(None)
        procs = [
            ctx.Process(
                target=_pass2_worker_loop,
                args=(dev, task_q, result_q, stop_event, prim_dir, out_dir, staged_ckpt, upstream_dir, mock, seed + i),
            )
            for i, dev in enumerate(devices)
        ]
        for p in procs:
            p.start()
        done_cnt = 0
        try:
            while done_cnt < n_workers:
                if not stopped_due_to_time_limit and (time.monotonic() - t_start) >= deadline_s:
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
                    errors.append({"trial_id": msg[1], "error": msg[2]})
                _maybe_flush(time.monotonic())
        finally:
            stop_event.set()
            for p in procs:
                p.join(timeout=30.0)

    rc = _flush_stage_checkpoint(shard_paths, out_tar, _manifest(False), rclone_remote, is_intermediate=False, dry_run=dry_run)
    return {**_manifest(False), "out_tar": str(out_tar), "elapsed_s": round(time.monotonic() - t_start, 2), "rclone": rc}


__all__ = [
    "discover_primitives_source",
    "pool_tubelet_tokens",
    "run_jigsaws_tracking",
    "run_jigsaws_pass2_pooling",
    "unpack_primitives_source",
]
