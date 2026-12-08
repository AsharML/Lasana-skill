"""Explicit X3D feature distillation followed by LASANA score regression."""

from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from tqdm.auto import tqdm

from lasana_skill.config import Student, Study
from lasana_skill.data.embeddings import extract
from lasana_skill.data.manifest import read_external, read_lasana
from lasana_skill.data.windows import aligned_student_indices, decode_clips, open_video, window_indices
from lasana_skill.evaluation import metrics
from lasana_skill.models.teachers import load_teacher, sha256
from lasana_skill.models.x3d import X3D, freeze_batch_norm


def _features(capture, info, record, teacher_window, spec, backbone, device):
    indices = aligned_student_indices(info, teacher_window, spec.sampling, spec.clips_per_window)
    clips = decode_clips(capture, record.video_path, indices, spec.sampling.crop_size)
    return backbone(torch.from_numpy(clips).to(device)).mean(dim=0)


def _regress(record, teacher_sampling, spec, backbone, head, device, rng=None):
    with open_video(record.video_path) as (capture, info):
        windows = window_indices(info, teacher_sampling)
        if rng is not None and len(windows) > spec.max_windows_per_record:
            indices = rng.choice(len(windows), spec.max_windows_per_record, replace=False)
            windows = windows[np.sort(indices)]
        features = [_features(capture, info, record, window, spec, backbone, device)
                    for window in windows]
    return head(torch.stack(features).mean(dim=0)).squeeze()


def _check_external(study, external):
    protected = read_lasana(study.root, study.task, study.camera, ("val", "test"))
    paths = {record.video_path.resolve() for record in protected}
    if any(record.video_path.resolve() in paths for record in external):
        raise ValueError("External manifest contains a held-out LASANA path")
    protected_hashes = {sha256(record.video_path) for record in protected}
    if any(sha256(record.video_path) in protected_hashes for record in external):
        raise ValueError("External videos include a copy of a held-out LASANA recording")


def distill_epoch(
    transfer, cached, spec, backbone, projection, optimizer, device, rng, epoch, *,
    weights=None, sequential=False,
):
    backbone.train()
    freeze_batch_norm(backbone)
    losses = []
    if weights is None:
        order = rng.permutation(len(transfer))
    else:
        order = rng.choice(len(transfer), size=len(transfer), replace=True, p=weights)
    for i in tqdm(order, desc=f"Distillation {epoch}"):
        record, target = transfer[i], cached[i]
        candidates = rng.permutation(len(target.indices))[:spec.max_windows_per_record]
        candidates.sort()
        optimizer.zero_grad(set_to_none=True)
        with open_video(record.video_path, frame_fps=record.frame_fps) as (capture, info):
            if not np.isclose(info.fps, target.source_fps):
                raise ValueError(f"Teacher video metadata changed for {record.recording_id}")
            if sequential:
                indices = [aligned_student_indices(
                    info, target.indices[j], spec.sampling, spec.clips_per_window,
                ) for j in candidates]
                stops = np.cumsum([len(batch) for batch in indices[:-1]])
                pixels = decode_clips(capture, record.video_path, np.concatenate(indices),
                                      spec.sampling.crop_size, seek=False)
                clips = np.split(pixels, stops)
            for position, j in enumerate(candidates):
                if sequential:
                    vector = backbone(torch.from_numpy(clips[position]).to(device)).mean(dim=0)
                else:
                    vector = _features(capture, info, record, target.indices[j], spec, backbone, device)
                expected = torch.from_numpy(target.vectors[j]).to(device)
                loss = 1 - F.cosine_similarity(projection(vector), expected, dim=0)
                (loss / len(candidates)).backward()
                losses.append(float(loss.detach()))
        optimizer.step()
    return float(np.mean(losses))


def run(study: Study, spec: Student, external_manifest: Path | None = None, device=None):
    if min(spec.clips_per_window, spec.max_windows_per_record,
           spec.distill_epochs, spec.regression_epochs) < 1:
        raise ValueError("Student clip budget and epoch counts must be positive")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(spec.seed)
    rng = np.random.default_rng(spec.seed)
    records = read_lasana(study.root, study.task, study.camera)
    train = [record for record in records if record.split == "train"]
    val = [record for record in records if record.split == "val"]
    transfer = train
    if external_manifest is not None:
        transfer = read_external(external_manifest)
        _check_external(study, transfer)
    teacher = study.teachers[spec.teacher]
    encoder = load_teacher(teacher, study.upstream, str(device))
    provenance = encoder.provenance
    cached = [extract(record, teacher.sampling, encoder, study.cache)
              for record in tqdm(transfer, desc="Teacher targets")]
    del encoder
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    backbone = X3D(spec.variant, spec.sampling.frames).to(device)
    projection = nn.Linear(backbone.feature_dim, cached[0].vectors.shape[1]).to(device)
    optimizer = torch.optim.AdamW([*backbone.parameters(), *projection.parameters()],
                                  lr=spec.learning_rate)
    history = []
    for epoch in range(1, spec.distill_epochs + 1):
        loss = distill_epoch(transfer, cached, spec, backbone, projection, optimizer, device, rng, epoch)
        history.append({"stage": "distillation", "epoch": epoch, "cosine_loss": loss})

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = study.outputs / study.task / f"student-{spec.teacher}-{run_id}"
    output.mkdir(parents=True)
    torch.save(backbone.state_dict(), output / "distilled_backbone.pt")
    head = nn.Sequential(nn.Linear(backbone.feature_dim, 64), nn.GELU(), nn.Linear(64, 1)).to(device)
    optimizer = torch.optim.AdamW([*backbone.parameters(), *head.parameters()], lr=spec.learning_rate)
    train_scores = np.asarray([record.score for record in train])
    mean, scale = float(train_scores.mean()), max(float(train_scores.std()), 1e-8)
    val_scores = [record.score for record in val]
    best_ccc = -np.inf
    best = None
    for epoch in range(1, spec.regression_epochs + 1):
        backbone.train()
        head.train()
        freeze_batch_norm(backbone)
        for i in tqdm(rng.permutation(len(train)), desc=f"Skill regression {epoch}"):
            record = train[i]
            prediction = _regress(record, teacher.sampling, spec, backbone, head, device, rng)
            target = prediction.new_tensor((record.score - mean) / scale)
            optimizer.zero_grad(set_to_none=True)
            F.huber_loss(prediction, target).backward()
            optimizer.step()
        backbone.eval()
        head.eval()
        with torch.inference_mode():
            predictions = [_regress(record, teacher.sampling, spec, backbone, head, device)
                           .item() * scale + mean for record in val]
        result = metrics(val_scores, predictions)
        history.append({"stage": "regression", "epoch": epoch, **result})
        if result["ccc"] is not None and result["ccc"] > best_ccc:
            best_ccc = result["ccc"]
            best = predictions
            checkpoint = {
                "backbone": deepcopy(backbone.state_dict()), "head": deepcopy(head.state_dict()),
                "epoch": epoch, "score_mean": mean, "score_scale": scale,
            }
            torch.save(checkpoint, output / "best_validation.pt")
    if best is None:
        raise ValueError("No finite student validation CCC")
    pd.DataFrame({"recording_id": [record.recording_id for record in val],
                  "score": val_scores, "prediction": best}).to_csv(
                      output / "validation_predictions.csv", index=False)
    pd.DataFrame(history).to_csv(output / "history.csv", index=False)
    (output / "run.json").write_text(json.dumps({
        "task": study.task, "camera": study.camera, "teacher": provenance,
        "teacher_sampling": asdict(teacher.sampling), "student": asdict(spec),
        "transfer_recordings": len(transfer),
        "external_manifest": str(external_manifest) if external_manifest else None,
        "validation_metrics": metrics(val_scores, best),
    }, indent=2), encoding="utf-8")
    return output
