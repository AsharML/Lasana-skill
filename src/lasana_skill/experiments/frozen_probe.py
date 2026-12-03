"""Evaluate frozen recording embeddings with one fixed linear readout per teacher."""

from dataclasses import asdict
from datetime import datetime, timezone
import gc
import json

import numpy as np
import pandas as pd
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

from lasana_skill.config import Study
from lasana_skill.data.embeddings import extract
from lasana_skill.data.manifest import read_lasana
from lasana_skill.evaluation import metrics


def run(
    study: Study, names: list[str] | None = None, device: str | None = None, *,
    use_frame_cache: bool = False,
):
    from lasana_skill.models.teachers import load_teacher

    names = names or list(study.teachers)
    records = read_lasana(study.root, study.task, study.camera)
    print(f"{study.task}: {len(records)} train/validation recordings", flush=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = study.outputs / study.task / f"probe-{run_id}"
    output.mkdir(parents=True)
    frame = pd.DataFrame({
        "recording_id": [r.recording_id for r in records],
        "split": [r.split for r in records],
        "score": [r.score for r in records],
    })
    train = frame.split.eq("train").to_numpy()
    val = ~train
    scores = frame.score.to_numpy()
    rows = []
    predictions = frame.loc[val, ["recording_id", "score"]].copy()
    metadata = {
        "task": study.task, "camera": study.camera, "data_root": str(study.root),
        "probe": {"kind": "ridge", "alpha": study.ridge_alpha, "fit_split": "train"},
        "split": "val", "teachers": {}, "skipped_teachers": {},
    }
    metadata_path = output / "run.json"
    frames_root = study.cache.parent / "frames" if use_frame_cache else None
    for name in names:
        spec = study.teachers[name]
        try:
            encoder = load_teacher(spec, study.upstream, device)
        except HfHubHTTPError as error:
            status = getattr(error.response, "status_code", None)
            access_denied = isinstance(error, GatedRepoError) or status in (401, 403)
            if spec.model != "surgmotion" or not access_denied:
                raise
            reason = "Hugging Face denied access to the SurgMotion checkpoint"
            metadata["skipped_teachers"][name] = {"reason": reason}
            metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            if len(names) == 1:
                raise
            print(f"Skipping {name}: {reason}. Continuing with available teachers.", flush=True)
            continue
        provenance = encoder.provenance
        features = [
            extract(record, spec.sampling, encoder, study.cache, frames_root=frames_root)
            for record in tqdm(records, desc=f"{name} embeddings")
        ]
        del encoder
        gc.collect()
        duration = np.asarray([entry.duration for entry in features])[:, None]
        source_fps = sorted({round(entry.source_fps, 4) for entry in features})
        observed_fps = ([spec.sampling.fps] if spec.sampling.fps is not None else
                        [round(fps / spec.sampling.source_stride, 4) for fps in source_fps])
        print(f"{name}: source FPS {source_fps}; sampled FPS {observed_fps}", flush=True)
        metadata["teachers"][name] = {
            **provenance, "sampling": asdict(spec.sampling),
            "source_fps": source_fps, "sampled_fps": observed_fps,
            "windows": sum(len(entry.vectors) for entry in features),
        }
        if "duration_ols" not in predictions:
            pred = LinearRegression().fit(duration[train], scores[train]).predict(duration[val])
            predictions["duration_ols"] = pred
            rows.append({"model": "duration_ols", **metrics(scores[val], pred)})
        vectors = np.stack([entry.vectors.mean(axis=0) for entry in features])
        readout = make_pipeline(StandardScaler(), Ridge(alpha=study.ridge_alpha, solver="svd"))
        pred = readout.fit(vectors[train], scores[train]).predict(vectors[val])
        predictions[name] = pred
        rows.append({"model": name, **metrics(scores[val], pred)})
        predictions.to_csv(output / "validation_predictions.csv", index=False)
        pd.DataFrame(rows).to_csv(output / "validation_metrics.csv", index=False)
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if not rows:
        raise RuntimeError(f"No teacher completed validation. See {metadata_path}")
    return pd.DataFrame(rows), output
