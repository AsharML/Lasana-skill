"""Time frozen teacher extraction on a small sample of LASANA videos."""

from collections.abc import Sequence
from time import perf_counter

import pandas as pd

from lasana_skill.config import Study
from lasana_skill.data.manifest import read_lasana
from lasana_skill.data.windows import stream_windows


def profile_teacher(
    study: Study, name: str = "surgmotion", *,
    recording_ids: Sequence[str] | None = None,
    device: str | None = None,
) -> pd.DataFrame:
    """Measure uncached extraction stages without writing embeddings."""
    from lasana_skill.models.teachers import load_teacher, sha256

    spec = study.teachers[name]
    records = read_lasana(study.root, study.task, study.camera)
    if recording_ids is None:
        records = [record for record in records if record.split == "train"][:3]
    else:
        by_id = {record.recording_id: record for record in records}
        records = [by_id[recording_id] for recording_id in recording_ids]
    if not records:
        raise ValueError("Choose at least one recording to profile")

    started = perf_counter()
    encoder = load_teacher(spec, study.upstream, device)
    encoder.model  # Load the lazy model before timing the recordings.
    print(f"{name} on {encoder.device}: teacher setup {perf_counter() - started:.2f} s", flush=True)

    warmed_up = False
    rows = []
    for record in records:
        started = perf_counter()
        sha256(record.video_path)
        hash_seconds = perf_counter() - started
        encoder_seconds = warmup_seconds = 0.0
        clips = 0

        def encode_window(_indices, frames):
            nonlocal warmed_up, warmup_seconds, encoder_seconds, clips
            if not warmed_up:
                warmup_started = perf_counter()
                encoder(frames)
                warmup_seconds = perf_counter() - warmup_started
                warmed_up = True
                print(f"{name}: first clip warm-up {warmup_seconds:.2f} s", flush=True)
            clip_started = perf_counter()
            encoder(frames)  # Returns a CPU array, synchronizing the device work.
            encoder_seconds += perf_counter() - clip_started
            clips += 1

        started = perf_counter()
        info = stream_windows(record.video_path, spec.sampling, encode_window)
        stream_seconds = perf_counter() - started - warmup_seconds
        rows.append({
            "recording_id": record.recording_id,
            "source_frames": info.frames,
            "video_s": info.frames / info.fps,
            "clips": clips,
            "hash_s": hash_seconds,
            "decode_crop_s": stream_seconds - encoder_seconds,
            "encoder_s": encoder_seconds,
            "encoder_s_per_clip": encoder_seconds / clips,
            "extraction_s": hash_seconds + stream_seconds,
        })

    return pd.DataFrame(rows)
