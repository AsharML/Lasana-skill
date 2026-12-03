"""Compare a shallow MLP with the linear probe on saved recording features."""

from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lasana_skill.config import Study
from lasana_skill.data.embeddings import read_cached_features
from lasana_skill.data.manifest import read_lasana
from lasana_skill.evaluation import metrics


def run(
    study: Study, previous_run: str | Path, name: str = "surgmotion", *,
    hidden_width: int = 128, seed: int = 42,
):
    if hidden_width < 1:
        raise ValueError("hidden_width must be positive")
    previous_run = Path(previous_run)
    metadata = json.loads((previous_run / "run.json").read_text(encoding="utf-8"))
    spec = study.teachers[name]
    teacher = metadata["teachers"][name]
    if (metadata["task"] != study.task or metadata["camera"] != study.camera
            or Path(metadata["data_root"]) != study.root
            or teacher["sampling"] != asdict(spec.sampling) or teacher["model"] != spec.model):
        raise ValueError("The saved probe and current study must use the same dataset and teacher sampling")
    provenance = {key: value for key, value in teacher.items()
                  if key not in {"sampling", "source_fps", "sampled_fps", "windows"}}
    records = read_lasana(study.root, study.task, study.camera)
    cached = read_cached_features(study.cache, {record.recording_id for record in records},
                                  spec.sampling, provenance)
    features = [cached[record.recording_id] for record in records]
    vectors = np.stack([entry.vectors.mean(axis=0) for entry in features])
    duration = np.asarray([entry.duration for entry in features])[:, None]
    scores = np.asarray([record.score for record in records], dtype=float)
    train = np.asarray([record.split == "train" for record in records])
    val = ~train

    mlp = MLPRegressor(
        hidden_layer_sizes=(hidden_width,), activation="relu", solver="adam",
        alpha=0.1, batch_size=32, max_iter=300, early_stopping=True,
        validation_fraction=0.15, n_iter_no_change=20, random_state=seed,
    )
    readout = TransformedTargetRegressor(
        regressor=make_pipeline(StandardScaler(), mlp), transformer=StandardScaler(),
    )
    ridge_alpha = metadata["probe"]["alpha"]
    regressors = (
        ("duration_ols", duration, LinearRegression()),
        (f"{name}_ridge", vectors, make_pipeline(StandardScaler(), Ridge(alpha=ridge_alpha, solver="svd"))),
        (f"{name}_mlp", vectors, readout),
    )
    predictions = pd.DataFrame({
        "recording_id": [record.recording_id for record in records if record.split == "val"],
        "score": scores[val],
    })
    rows = []
    for label, inputs, regressor in regressors:
        predicted = regressor.fit(inputs[train], scores[train]).predict(inputs[val])
        predictions[label] = predicted
        rows.append({"model": label, **metrics(scores[val], predicted)})

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = study.outputs / study.task / f"cached-mlp-{run_id}"
    output.mkdir(parents=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(output / "validation_metrics.csv", index=False)
    predictions.to_csv(output / "validation_predictions.csv", index=False)
    (output / "run.json").write_text(json.dumps({
        "teacher": teacher, "source_probe": str(previous_run),
        "pooling": "mean", "fit_split": "train", "report_split": "val",
        "train_recordings": int(train.sum()), "validation_recordings": int(val.sum()),
        "ridge_alpha": ridge_alpha, "mlp": mlp.get_params(),
    }, indent=2), encoding="utf-8")
    return summary, output
