"""Run the same entry points used by the notebook."""

from argparse import ArgumentParser
from pathlib import Path

from lasana_skill.config import load_student, load_study


def main():
    parser = ArgumentParser(prog="lasana-skill")
    parser.add_argument("--config", type=Path, default=Path("configs/frozen_probe.toml"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="Verify train and validation inputs and show source FPS")
    probe = commands.add_parser("probe", help="Extract frozen features and report validation metrics")
    probe.add_argument("--teacher", action="append", help="Select one or more teacher presets")
    probe.add_argument("--device")
    distill = commands.add_parser("distill", help="Run X3D feature distillation and skill regression")
    distill.add_argument("--student-config", type=Path, required=True)
    distill.add_argument("--external-manifest", type=Path)
    distill.add_argument("--device")
    args = parser.parse_args()
    study = load_study(args.config)
    if args.command == "check":
        print(preflight(study).to_string(index=False))
    elif args.command == "probe":
        from lasana_skill.experiments.frozen_probe import run

        summary, output = run(study, args.teacher, args.device)
        print(summary.to_string(index=False))
        print(output)
    else:
        from lasana_skill.experiments.student_pilot import run

        print(run(study, load_student(args.student_config), args.external_manifest, args.device))


def preflight(study):
    import pandas as pd

    from lasana_skill.data.manifest import read_lasana
    from lasana_skill.data.windows import open_video, window_indices

    records = read_lasana(study.root, study.task, study.camera)
    rows = []
    first = next(record for record in records if record.split == "train")
    with open_video(first.video_path) as (_, info):
        for name, teacher in study.teachers.items():
            sampling = teacher.sampling
            indices = window_indices(info, sampling)[0]
            rows.append({
                "teacher": name, "task": study.task,
                "train": sum(record.split == "train" for record in records),
                "validation": sum(record.split == "val" for record in records),
                "example": first.recording_id, "source_fps": info.fps,
                "input_fps": sampling.fps or info.fps / sampling.source_stride,
                "frames": sampling.frames,
                "first_clip_seconds": (indices[-1] - indices[0]) / info.fps,
            })
    return pd.DataFrame(rows)
