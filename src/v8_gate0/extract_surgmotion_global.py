"""Pass-1 frozen SurgMotion-vitl global window feature extractor (SPEC 01 Section 2.2).

Key guarantees:
- On-the-fly video decoding (decord with cv2 fallback); zero PNG/JPG writes.
- Exact 16 s @ 1 FPS / 224x224 windows with 8 s stride (tail window covered cleanly).
- Auto-sharded 2-GPU extraction default on Kaggle `GPU T4 x2` with graceful 1-GPU/CPU fallback.
- Resumable per-video `.npz` shards staged in `--tmp-dir` (/tmp/) and bundled into one `.tar`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import tarfile
from tempfile import NamedTemporaryFile
import time
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch

from src.v8_gate0 import seed_everything

WINDOW_S = 16.0
STRIDE_S = 8.0
WINDOW_FRAMES = 16
CROP_SIZE = 224
FEATURE_DIM = 1024
VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov"}


@dataclass(frozen=True)
class VideoItem:
    video_id: str
    video_path: str
    split: str = "all"


def compute_window_bounds(
    duration_s: float,
    window_s: float = WINDOW_S,
    stride_s: float = STRIDE_S,
) -> np.ndarray:
    """Partition video duration into overlapping [start_s, end_s] windows covering the tail.

    Short clips (``duration_s <= window_s``) produce exactly one window ``[0.0, duration_s]``
    so no clip is ever dropped.
    """
    dur = float(duration_s)
    if not np.isfinite(dur) or dur <= 0.0:
        raise ValueError(f"Video duration_s must be finite and positive, got {duration_s}")
    if dur <= window_s + 1e-6:
        return np.array([[0.0, dur]], dtype=np.float32)

    starts: list[float] = []
    pos = 0.0
    last_start = dur - window_s
    while pos < last_start - 1e-6:
        starts.append(pos)
        pos += stride_s
    if not starts or abs(starts[-1] - last_start) > 1e-3:
        starts.append(last_start)
    return np.array([[s, min(dur, s + window_s)] for s in starts], dtype=np.float32)


def _resize_and_center_crop(frame_rgb: np.ndarray, side: int = CROP_SIZE) -> np.ndarray:
    h, w = frame_rgb.shape[:2]
    if h < 1 or w < 1:
        raise ValueError(f"Invalid frame shape: {frame_rgb.shape}")
    scale = side / float(min(h, w))
    new_w = max(side, int(round(w * scale)))
    new_h = max(side, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame_rgb, (new_w, new_h), interpolation=interp)
    left = (new_w - side) // 2
    top = (new_h - side) // 2
    return resized[top : top + side, left : left + side]


def sample_window_indices(
    total_frames: int,
    fps: float,
    start_s: float,
    end_s: float,
    num_frames: int = WINDOW_FRAMES,
) -> np.ndarray:
    """Uniformly sample ``num_frames`` valid frame indices inside ``[start_s, end_s]``."""
    if total_frames < 1 or not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"Invalid video metadata: frames={total_frames}, fps={fps}")
    first = int(np.clip(round(start_s * fps), 0, total_frames - 1))
    last = int(np.clip(round(end_s * fps) - 1, first, total_frames - 1))
    return np.rint(np.linspace(first, last, num_frames)).astype(np.int64)


def decode_video_windows(
    video_path: Path,
    window_s: float = WINDOW_S,
    stride_s: float = STRIDE_S,
    num_frames: int = WINDOW_FRAMES,
    crop_size: int = CROP_SIZE,
) -> tuple[list[np.ndarray], np.ndarray, float]:
    """Decode video clips on the fly (zero PNG writes) using decord with cv2 fallback.

    Returns:
        clips: List of ``uint8`` RGB arrays of shape ``[num_frames, crop_size, crop_size, 3]``.
        bounds: ``float32`` array of shape ``[T_i, 2]`` with ``[start_s, end_s]``.
        duration_s: Video duration in seconds.
    """
    try:
        import decord  # type: ignore

        vr = decord.VideoReader(str(video_path), ctx=decord.cpu(0))
        total_frames = len(vr)
        fps = float(vr.get_avg_fps())
        if total_frames > 0 and np.isfinite(fps) and fps > 0:
            duration_s = float(total_frames / fps)
            bounds = compute_window_bounds(duration_s, window_s=window_s, stride_s=stride_s)
            clips: list[np.ndarray] = []
            for s_t, e_t in bounds:
                idxs = sample_window_indices(total_frames, fps, float(s_t), float(e_t), num_frames)
                batch = vr.get_batch(idxs.tolist()).asnumpy()  # [num_frames, H, W, 3] RGB
                cropped = np.stack([_resize_and_center_crop(f, crop_size) for f in batch], axis=0)
                clips.append(cropped.astype(np.uint8))
            return clips, bounds, duration_s
    except Exception as exc:
        print(f"decord failed on {video_path.name} ({type(exc).__name__}); falling back to sequential cv2.", flush=True)

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise OSError(f"Cannot open video: {video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not np.isfinite(fps) or fps <= 0 or total_frames < 1:
            raise ValueError(f"Invalid video metadata in {video_path}: fps={fps}, frames={total_frames}")
        duration_s = float(total_frames / fps)
        bounds = compute_window_bounds(duration_s, window_s=window_s, stride_s=stride_s)
        window_idxs = [
            sample_window_indices(total_frames, fps, float(s_t), float(e_t), num_frames)
            for s_t, e_t in bounds
        ]
        needed = sorted({int(i) for arr in window_idxs for i in arr.tolist()})
        needed_set = set(needed)
        max_needed = needed[-1]

        decoded: dict[int, np.ndarray] = {}
        last_good: np.ndarray | None = None
        cur_idx = 0
        while cur_idx <= max_needed:
            ok, bgr = cap.read()
            if not ok:
                break
            if cur_idx in needed_set:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                rgb_crop = _resize_and_center_crop(rgb, crop_size).astype(np.uint8)
                decoded[cur_idx] = rgb_crop
                last_good = rgb_crop
            cur_idx += 1

        if last_good is None:
            raise OSError(f"Failed to decode any requested frame from {video_path}")

        clips = []
        for idxs in window_idxs:
            frames_out = [decoded.get(int(idx), last_good) for idx in idxs.tolist()]
            clips.append(np.stack(frames_out, axis=0))
        return clips, bounds, duration_s
    finally:
        cap.release()


def clips_to_ncthw(clips: np.ndarray | list[np.ndarray]) -> np.ndarray:
    """Convert ``[num_frames, H, W, 3]`` RGB clip(s) into ``[T_i, num_frames, 3, H, W]``."""
    arr = np.stack(clips, axis=0) if isinstance(clips, list) else np.asarray(clips)
    if arr.ndim == 4:
        return np.transpose(arr, (0, 3, 1, 2))
    if arr.ndim == 5:
        return np.transpose(arr, (0, 1, 4, 2, 3))
    raise ValueError(f"Expected 4D or 5D clip array, got {arr.shape}")


def resolve_devices(num_gpus: int | None = None, cuda_count: int | None = None) -> list[str]:
    """Resolve target devices, defaulting to up to 2 CUDA GPUs when available."""
    available = torch.cuda.device_count() if cuda_count is None else int(cuda_count)
    if num_gpus is None:
        if available >= 2:
            return ["cuda:0", "cuda:1"]
        if available == 1:
            return ["cuda:0"]
        return ["cpu"]
    if num_gpus < 0:
        raise ValueError(f"num_gpus must be >= 0, got {num_gpus}")
    if num_gpus == 0 or available == 0:
        return ["cpu"]
    use_count = min(num_gpus, available)
    return [f"cuda:{i}" for i in range(use_count)]


def partition_videos_for_workers(items: list[VideoItem], num_workers: int) -> list[list[VideoItem]]:
    """Deterministically shard videos across workers via round-robin assignment."""
    if num_workers < 1:
        raise ValueError("num_workers must be >= 1")
    return [items[i::num_workers] for i in range(num_workers)]


class _MockBackbone:
    """Deterministic stub encoder matching SurgMotion-vitl output shape [1024]."""

    def __init__(self, seed: int = 42, feature_dim: int = FEATURE_DIM) -> None:
        self.seed = seed
        self.feature_dim = feature_dim

    def encode_clip(self, clip_thwc: np.ndarray, video_id: str, win_idx: int) -> np.ndarray:
        if clip_thwc.shape != (WINDOW_FRAMES, CROP_SIZE, CROP_SIZE, 3):
            raise ValueError(f"Unexpected clip shape: {clip_thwc.shape}")
        digest = hashlib.sha256(f"{self.seed}:{video_id}:{win_idx}".encode("utf-8")).digest()
        local_seed = int.from_bytes(digest[:4], "little")
        rng = np.random.default_rng(local_seed)
        pixel_mean = float(clip_thwc.mean()) / 255.0
        vec = rng.normal(loc=pixel_mean * 0.1, scale=0.25, size=self.feature_dim).astype(np.float32)
        return vec.astype(np.float16)


def _ensure_surgmotion_staged(upstream_dir: Path, ckpt_path: Path | None) -> Path:
    """Pre-stage SurgMotion repo and checkpoint once before spawning multi-GPU workers."""
    import subprocess
    from huggingface_hub import hf_hub_download
    from lasana_skill.models.teachers import RELEASES

    source, hub, filename = RELEASES["surgmotion"]
    checkout = (upstream_dir / "surgmotion").resolve()
    if not (checkout / ".git").is_dir():
        if checkout.exists():
            import shutil

            shutil.rmtree(checkout, ignore_errors=True)
        checkout.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", source, str(checkout)], check=True)
    if ckpt_path is None:
        token: str | None = None
        for env_name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "hf_token"):
            val = os.environ.get(env_name, "").strip().strip('"').strip("'")
            if val:
                token = val
                print(f"HF token loaded from env {env_name} (len={len(token)})", flush=True)
                break
        if token is None:
            try:
                from kaggle_secrets import UserSecretsClient  # type: ignore

                client = UserSecretsClient()
                for secret_name in ("HF_TOKEN", "hf_token", "HUGGINGFACE_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
                    try:
                        val = (client.get_secret(secret_name) or "").strip().strip('"').strip("'")
                        if val:
                            token = val
                            print(f"HF token loaded from Kaggle Secret {secret_name} (len={len(token)})", flush=True)
                            break
                    except Exception as exc:
                        print(f"Kaggle Secret '{secret_name}' unavailable: {type(exc).__name__}", flush=True)
            except Exception as exc:
                print(f"kaggle_secrets unavailable: {type(exc).__name__}", flush=True)
        if token:
            os.environ["HF_TOKEN"] = token
            os.environ["HUGGING_FACE_HUB_TOKEN"] = token
        else:
            print("WARNING: No HF token found in env or Kaggle Secrets.", flush=True)
        return Path(hf_hub_download(hub, filename, token=token))
    return ckpt_path


def _load_real_encoder(
    device_str: str,
    ckpt_path: Path | None,
    upstream_dir: Path,
):
    from lasana_skill.config import Sampling, Teacher
    from lasana_skill.models.teachers import load_teacher

    spec = Teacher(
        model="surgmotion",
        sampling=Sampling(frames=WINDOW_FRAMES, crop_size=CROP_SIZE, fps=1.0),
        checkpoint=ckpt_path,
    )
    return load_teacher(spec, upstream_dir, device=device_str)


def _save_npz_atomic(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp.npz", delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        np.savez(tmp_path, **arrays)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _worker_extract(
    device_str: str,
    items: list[VideoItem],
    tmp_dir: Path,
    ckpt_path: Path | None,
    upstream_dir: Path,
    mock_backbone: bool,
    seed: int,
) -> list[dict[str, Any]]:
    seed_everything(seed)
    if mock_backbone:
        encoder = _MockBackbone(seed=seed)
    else:
        encoder = _load_real_encoder(device_str, ckpt_path, upstream_dir)

    records_out: list[dict[str, Any]] = []
    for item in items:
        shard_path = tmp_dir / f"{item.video_id}.npz"
        if shard_path.is_file():
            with np.load(shard_path, allow_pickle=False) as cached:
                records_out.append({
                    "video_id": item.video_id,
                    "shard": shard_path.name,
                    "num_windows": int(cached["features"].shape[0]),
                    "duration_s": float(cached["duration_s"]),
                    "device": device_str,
                    "skipped": True,
                })
            continue

        t0 = time.monotonic()
        clips, bounds, duration_s = decode_video_windows(Path(item.video_path))
        feats: list[np.ndarray] = []
        for w_idx, clip in enumerate(clips):
            if mock_backbone:
                vec_fp16 = encoder.encode_clip(clip, item.video_id, w_idx)
            else:
                vec = encoder(clip)  # FrozenEncoder uses fp16 autocast on CUDA
                vec_fp16 = np.asarray(vec, dtype=np.float16)
            if vec_fp16.shape != (FEATURE_DIM,):
                raise ValueError(f"Expected ({FEATURE_DIM},), got {vec_fp16.shape}")
            feats.append(vec_fp16)

        features_arr = np.stack(feats, axis=0).astype(np.float16)
        _save_npz_atomic(
            shard_path,
            features=features_arr,
            window_bounds=bounds.astype(np.float32),
            duration_s=np.float32(duration_s),
        )
        elapsed = time.monotonic() - t0
        records_out.append({
            "video_id": item.video_id,
            "shard": shard_path.name,
            "num_windows": int(features_arr.shape[0]),
            "duration_s": round(float(duration_s), 3),
            "elapsed_s": round(elapsed, 2),
            "device": device_str,
            "skipped": False,
        })
        print(
            f"[{device_str}] {item.video_id} | windows={features_arr.shape[0]} | "
            f"dur={duration_s:.1f}s | {elapsed:.2f}s",
            flush=True,
        )
    return records_out


def bundle_shards_to_tar(tmp_dir: Path, out_tar: Path, index_meta: dict[str, Any]) -> Path:
    """Bundle all `.npz` shards and `index.json` atomically into one `.tar` archive."""
    npz_files = sorted(p for p in tmp_dir.glob("*.npz") if not p.name.endswith(".tmp.npz"))
    if not npz_files:
        raise RuntimeError(f"No .npz shards found in {tmp_dir} to bundle")
    index_path = tmp_dir / "index.json"
    index_path.write_text(json.dumps(index_meta, indent=2), encoding="utf-8")

    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out_tar.parent, suffix=".tmp.tar", delete=False) as tf:
        tmp_tar = Path(tf.name)
    try:
        with tarfile.open(tmp_tar, "w") as tar:
            tar.add(index_path, arcname="index.json")
            for p in npz_files:
                tar.add(p, arcname=p.name)
        os.replace(tmp_tar, out_tar)
    finally:
        tmp_tar.unlink(missing_ok=True)
    return out_tar


def resolve_video_items(
    dataset: str,
    video_dir: Path | None,
    manifest_csv: Path | None,
    lasana_root: Path | None,
    task: str,
    camera: str,
    max_videos: int | None,
) -> list[VideoItem]:
    """Build ordered list of VideoItems for AIxSuture or LASANA."""
    items: list[VideoItem] = []
    if manifest_csv is not None and manifest_csv.is_file():
        df = pd.read_csv(manifest_csv)
        id_col = "video_id" if "video_id" in df.columns else "recording_id"
        if id_col not in df.columns:
            raise ValueError(f"Manifest {manifest_csv} must contain video_id or recording_id")
        if "video_path" in df.columns and df["video_path"].astype(str).str.len().gt(0).all():
            for row in df.itertuples(index=False):
                vp = Path(str(getattr(row, "video_path")))
                items.append(VideoItem(str(getattr(row, id_col)), str(vp), str(getattr(row, "split", "all"))))
        elif video_dir is not None:
            found = {p.stem: p for p in video_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS}
            for row in df.itertuples(index=False):
                vid = str(getattr(row, id_col))
                if vid not in found:
                    raise FileNotFoundError(f"Video {vid} not found under {video_dir}")
                items.append(VideoItem(vid, str(found[vid]), str(getattr(row, "split", "all"))))
        else:
            raise ValueError("Manifest lacks video_path column and --video-dir was not provided")
    elif dataset == "lasana":
        if lasana_root is None:
            raise ValueError("Provide --lasana-root or --manifest-csv for --dataset lasana")
        from lasana_skill.data.manifest import read_lasana

        recs = read_lasana(lasana_root, task, camera, splits=("train", "val", "test"))
        items = [VideoItem(r.recording_id, str(r.video_path), r.split) for r in recs]
    elif video_dir is not None:
        vids = sorted(p for p in video_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
        items = [VideoItem(p.stem, str(p), "all") for p in vids]
    else:
        raise ValueError("Provide --manifest-csv, --video-dir, or --lasana-root")

    items.sort(key=lambda x: x.video_id)
    if max_videos is not None:
        if max_videos < 1:
            raise ValueError("--max-videos must be >= 1")
        items = items[:max_videos]
    return items


def run_extraction(
    *,
    dataset: str,
    video_dir: Path | None,
    manifest_csv: Path | None,
    lasana_root: Path | None,
    task: str,
    camera: str,
    ckpt_path: Path | None,
    upstream_dir: Path,
    tmp_dir: Path,
    out_tar: Path,
    num_gpus: int | None,
    max_videos: int | None,
    mock_backbone: bool,
    seed: int,
) -> Path:
    items = resolve_video_items(dataset, video_dir, manifest_csv, lasana_root, task, camera, max_videos)
    if not items:
        raise RuntimeError("No videos found to extract")

    tmp_dir.mkdir(parents=True, exist_ok=True)
    devices = ["cpu"] if mock_backbone and (num_gpus is None or num_gpus == 0) else resolve_devices(num_gpus)
    n_workers = min(len(devices), len(items))
    devices = devices[:n_workers]
    shards = partition_videos_for_workers(items, n_workers)

    if not mock_backbone:
        ckpt_path = _ensure_surgmotion_staged(upstream_dir, ckpt_path)
    print(
        f"Extracting {len(items)} {dataset} videos across {n_workers} worker(s): {devices} "
        f"(mock={mock_backbone})",
        flush=True,
    )
    t_start = time.monotonic()
    if n_workers == 1:
        summary_rows = _worker_extract(devices[0], shards[0], tmp_dir, ckpt_path, upstream_dir, mock_backbone, seed)
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_workers) as pool:
            worker_args = [
                (dev, shard, tmp_dir, ckpt_path, upstream_dir, mock_backbone, seed + i)
                for i, (dev, shard) in enumerate(zip(devices, shards))
            ]
            nested = pool.starmap(_worker_extract, worker_args)
        summary_rows = [row for part in nested for row in part]

    elapsed_total = time.monotonic() - t_start
    index_meta = {
        "dataset": dataset,
        "backbone": "mock_stub" if mock_backbone else "CAIR-HKISI/SurgMotion-vitl",
        "window_s": WINDOW_S,
        "stride_s": STRIDE_S,
        "frames_per_window": WINDOW_FRAMES,
        "crop_size": CROP_SIZE,
        "feature_dim": FEATURE_DIM,
        "dtype": "float16",
        "devices_used": devices,
        "num_videos": len(summary_rows),
        "elapsed_s": round(elapsed_total, 2),
        "videos": sorted(summary_rows, key=lambda r: r["video_id"]),
    }
    tar_path = bundle_shards_to_tar(tmp_dir, out_tar, index_meta)
    size_mb = tar_path.stat().st_size / (1024 * 1024)
    print(f"Bundled {len(summary_rows)} shards into {tar_path} ({size_mb:.2f} MB) in {elapsed_total:.1f}s", flush=True)
    return tar_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pass-1 frozen SurgMotion-vitl global window extraction.")
    parser.add_argument("--dataset", choices=("aixsuture", "lasana"), required=True)
    parser.add_argument("--video-dir", type=Path, default=None)
    parser.add_argument("--manifest-csv", type=Path, default=None)
    parser.add_argument("--lasana-root", type=Path, default=None)
    parser.add_argument("--task", default="BalloonResection")
    parser.add_argument("--camera", default="left")
    parser.add_argument("--ckpt-path", type=Path, default=None)
    parser.add_argument("--upstream-dir", type=Path, default=Path("/tmp/surgmotion_upstream"))
    parser.add_argument("--tmp-dir", type=Path, default=Path("/tmp/surgmotion_shards"))
    parser.add_argument("--out-tar", type=Path, default=None)
    parser.add_argument(
        "--num-gpus",
        type=int,
        default=None,
        help="Default auto-detects up to 2 CUDA GPUs (GPU T4 x2 sharding); pass 1 to force single GPU or 0 for CPU.",
    )
    parser.add_argument("--max-videos", type=int, default=None)
    parser.add_argument("--mock-backbone", action="store_true", help="Use deterministic stub encoder (no downloads).")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out_tar = args.out_tar or Path(f"/kaggle/working/{args.dataset}_surgmotion_global.tar")
    tmp_dir = args.tmp_dir / args.dataset
    run_extraction(
        dataset=args.dataset,
        video_dir=args.video_dir,
        manifest_csv=args.manifest_csv,
        lasana_root=args.lasana_root,
        task=args.task,
        camera=args.camera,
        ckpt_path=args.ckpt_path,
        upstream_dir=args.upstream_dir,
        tmp_dir=tmp_dir,
        out_tar=out_tar,
        num_gpus=args.num_gpus,
        max_videos=args.max_videos,
        mock_backbone=args.mock_backbone,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
