"""Pooled SurgMotion-to-X3D distillation and dataset-specific score evaluation."""

from dataclasses import asdict, replace
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from tqdm.auto import tqdm

from lasana_skill.config import Sampling, Student, Study
from lasana_skill.data.archives import file_sha256
from lasana_skill.data.corpus import balanced_weights, check_split_overlap, read_corpus
from lasana_skill.data.embeddings import extract
from lasana_skill.data.windows import open_video
from lasana_skill.evaluation import metrics
from lasana_skill.experiments.student_pilot import distill_epoch
from lasana_skill.models.teachers import load_teacher
from lasana_skill.models.x3d import X3D


def _output(study, label):
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = study.outputs / "corpus" / f"{label}-{run_id}"
    output.mkdir(parents=True)
    return output


def _save_weights(state, path):
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
    try:
        with temporary.open("wb") as file:
            torch.save(state, file)
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def distill(
    study: Study, spec: Student, manifest: Path, *,
    teacher_frames: tuple[int, ...] = (16, 64), stage_epochs: tuple[int, ...] | None = None,
    use_frame_cache: bool = False, device: str | None = None,
    resume_from: Path | None = None, max_hours: float | None = None,
) -> Path:
    """Train one student, optionally continuing from an epoch checkpoint into a new run directory."""
    if max_hours is not None and (not np.isfinite(max_hours) or max_hours <= 0):
        raise ValueError("max_hours must be finite and positive")
    start_time = time.monotonic()
    deadline = start_time + max_hours * 3600.0 if max_hours is not None else None
    teacher = study.teachers[spec.teacher]
    if teacher.model != "surgmotion" or teacher_frames not in {(16,), (64,), (16, 64)}:
        raise ValueError("Use SurgMotion with teacher_frames=(16,), (64,), or (16, 64)")
    if stage_epochs is None:
        stage_epochs = (spec.distill_epochs,) * len(teacher_frames)
    if len(stage_epochs) != len(teacher_frames):
        raise ValueError("Provide one epoch count per teacher stage")
    if min(spec.clips_per_window, spec.max_windows_per_record, *stage_epochs) < 1:
        raise ValueError("Clip budgets and distillation epochs must be positive")
    manifest = Path(manifest).resolve()
    manifest_hash = file_sha256(manifest)
    records = read_corpus(manifest)
    train = [record for record in records if record.split == "train"]
    weights = balanced_weights(train)
    min_fps = max(1.0, spec.sampling.fps or 0.0)
    for record in train:
        with open_video(record.video_path, frame_fps=record.frame_fps) as (_, info):
            if info.fps + 1e-6 < min_fps:
                raise ValueError(
                    f"{record.video_path} has {info.fps:g} FPS, but distillation needs {min_fps:g} FPS"
                )
    hashes = check_split_overlap(tqdm(records, desc="Checking source video overlap"))
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    run_settings = {
        "manifest_sha256": manifest_hash,
        "video_sha256": hashes,
        "student": asdict(spec),
        "teacher_frames": list(teacher_frames),
        "stage_epochs": list(stage_epochs),
        "device_type": device.type,
    }
    saved = torch.load(resume_from, map_location="cpu", weights_only=True) if resume_from else None
    if saved is not None:
        if saved.get("version") != 1:
            raise ValueError("Resume requires a supported checkpoint_latest.pt file")
        if saved["run_settings"] != run_settings:
            raise ValueError("Resume requires the same manifest, video versions, student, stage plan, and device type")

    torch.manual_seed(spec.seed)
    rng = np.random.default_rng(spec.seed)
    backbone = X3D(spec.variant, spec.sampling.frames).to(device)
    output = _output(study, f"distill-{spec.variant}")
    checkpoint_path = output / "checkpoint_latest.pt"
    print(f"Distillation checkpoints: {checkpoint_path}", flush=True)
    history = saved["history"].copy() if saved is not None else []
    stages = saved["stages"].copy() if saved is not None else []
    projection = None
    if saved is not None:
        backbone.load_state_dict(saved["backbone"])
        _save_weights(saved, checkpoint_path)
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)

    completed_epochs = len(history)
    frames_root = study.cache.parent / "frames" if use_frame_cache else None
    cuda_devices = [device] if device.type == "cuda" else []
    stopped_early = False
    for stage_index, (frames, epochs) in enumerate(zip(teacher_frames, stage_epochs)):
        start_epoch = max(1, completed_epochs - sum(stage_epochs[:stage_index]) + 1)
        if start_epoch > epochs:
            continue
        sampling = Sampling(frames=frames, fps=1.0, crop_size=224)
        # The cache and frozen model initialization must not change student RNG state.
        cached = []
        with torch.random.fork_rng(devices=cuda_devices):
            encoder = load_teacher(replace(teacher, sampling=sampling), study.upstream, str(device))
            if stages and encoder.provenance != stages[-1]["teacher"]:
                raise ValueError("The teacher checkpoint, revision, or precision changed between stages or sessions")
            if stage_index == len(stages):
                stages.append({"sampling": asdict(sampling), "teacher": encoder.provenance, "epochs": epochs})
            for record in tqdm(train, desc=f"Teacher targets ({frames} frames)"):
                if deadline is not None and time.monotonic() >= deadline:
                    print(
                        f"Time budget ({max_hours:g} h) reached during teacher caching; "
                        f"cached embeddings remain in {study.cache}",
                        flush=True,
                    )
                    stopped_early = True
                    break
                cached.append(
                    extract(
                        record, sampling, encoder, study.cache,
                        frames_root=frames_root,
                        video_sha=hashes[record.recording_id],
                    )
                )
        del encoder
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if stopped_early:
            break
        width = cached[0].vectors.shape[1]
        if projection is None:
            projection = nn.Linear(backbone.feature_dim, width).to(device)
            optimizer = torch.optim.AdamW([*backbone.parameters(), *projection.parameters()],
                                          lr=spec.learning_rate)
        elif projection.out_features != width:
            raise ValueError("The teacher embedding width changed between stages")
        if saved is not None:
            projection.load_state_dict(saved["projection"])
            optimizer.load_state_dict(saved["optimizer"])
            rng.bit_generator.state = saved["numpy_rng"]
            torch.set_rng_state(saved["torch_rng"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(saved["cuda_rng"], device)
            saved = None
        for epoch in range(start_epoch, epochs + 1):
            if deadline is not None and time.monotonic() >= deadline:
                print(
                    f"Time budget ({max_hours:g} h) reached before epoch {epoch}; "
                    f"latest checkpoint is saved at {checkpoint_path}",
                    flush=True,
                )
                stopped_early = True
                break
            loss = distill_epoch(train, cached, spec, backbone, projection, optimizer, device,
                                 rng, epoch, weights=weights, sequential=True)
            history.append({"teacher_frames": frames, "epoch": epoch, "cosine_loss": loss})
            _save_weights({
                "version": 1,
                "run_settings": run_settings,
                "stages": stages,
                "history": history,
                "backbone": backbone.state_dict(),
                "projection": projection.state_dict(),
                "optimizer": optimizer.state_dict(),
                "numpy_rng": rng.bit_generator.state,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            }, checkpoint_path)
            pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        del cached
        if stopped_early:
            break
    _save_weights(backbone.state_dict(), output / "distilled_backbone.pt")
    (output / "run.json").write_text(json.dumps({
        **run_settings,
        "stages": stages, "balance": "equal specialty, dataset, then recording probability",
        "recordings": pd.Series([r.dataset for r in train]).value_counts().to_dict(),
        "stopped_early": stopped_early,
        "elapsed_hours": round((time.monotonic() - start_time) / 3600.0, 4),
    }, indent=2), encoding="utf-8")
    return output


@torch.inference_mode()
def _recording_vector(record, spec, backbone, device):
    from lasana_skill.data.windows import stream_windows

    features = []

    def encode(_indices, frames):
        vector = backbone(torch.from_numpy(frames[None]).to(device))[0]
        features.append(vector.float().cpu().numpy())

    stream_windows(record.video_path, spec.sampling, encode, frame_fps=record.frame_fps)
    return np.mean(features, axis=0)


def evaluate_scores(
    study: Study, spec: Student, manifest: Path, dataset: str, *,
    distilled_run: Path | None = None, split: str = "val", device: str | None = None,
):
    """Fit a dataset-specific ridge head on X3D features and score a held-out split."""
    if split not in {"val", "test"}:
        raise ValueError("Choose val or test")
    manifest = Path(manifest)
    records = read_corpus(manifest)
    train = [r for r in records if r.dataset == dataset and r.split == "train"]
    held_out = [r for r in records if r.dataset == dataset and r.split == split]
    if len(train) < 2 or len(held_out) < 2 or any(r.score is None for r in train + held_out):
        raise ValueError(f"{dataset} needs scored train and {split} recordings")
    hashes = check_split_overlap(tqdm(records, desc="Checking source video overlap"))
    if distilled_run is not None:
        distilled_run = Path(distilled_run)
        saved = json.loads((distilled_run / "run.json").read_text(encoding="utf-8"))
        if file_sha256(manifest) != saved["manifest_sha256"] or hashes != saved["video_sha256"]:
            raise ValueError("Use the same manifest and video versions as the distillation run")
        if (spec.variant != saved["student"]["variant"]
                or asdict(spec.sampling) != saved["student"]["sampling"]):
            raise ValueError("Student variant and sampling must match the distilled backbone")

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    backbone = X3D(spec.variant, spec.sampling.frames).to(device)
    if distilled_run is not None:
        backbone.load_state_dict(torch.load(distilled_run / "distilled_backbone.pt",
                                            map_location=device, weights_only=True))
    backbone.eval()
    x_train = [_recording_vector(r, spec, backbone, device)
               for r in tqdm(train, desc=f"{dataset} train features")]
    x_eval = [_recording_vector(r, spec, backbone, device)
              for r in tqdm(held_out, desc=f"{dataset} {split} features")]
    scores = [r.score for r in held_out]
    head = make_pipeline(StandardScaler(), Ridge(alpha=study.ridge_alpha, solver="svd"))
    predicted = head.fit(x_train, [r.score for r in train]).predict(x_eval)
    result = metrics(scores, predicted)
    output = _output(study, f"scores-{split}")
    pd.DataFrame({
        "recording_id": [r.recording_id for r in held_out],
        "score": scores, "prediction": predicted,
    }).to_csv(output / "predictions.csv", index=False)
    (output / "run.json").write_text(json.dumps({
        "dataset": dataset, "split": split, "metrics": result, "student": asdict(spec),
        "distilled_run": str(distilled_run) if distilled_run else None, "ridge_alpha": study.ridge_alpha,
        "manifest_sha256": file_sha256(manifest),
    }, indent=2), encoding="utf-8")
    return result, output
