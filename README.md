# Lasana-skill

## SurgMotion-to-X3D distillation on Kaggle

### Kaggle inputs to try first

Start with public Kaggle copies of sources documented in [SurgMotion Table 1](https://arxiv.org/html/2602.05638v5#S3.T1). Keep LASANA for the final skill-transfer evaluation.

| Kaggle input | First check |
| --- | --- |
| [Cholec80 PNG mirror](https://www.kaggle.com/datasets/ganumatta/cholec80) | Direct frame loading at 1 FPS with phase and tool annotations. Use the pilot below. |
| [Cholec80 VideoMAE clips](https://www.kaggle.com/datasets/debashisbaidya/cholec80-videomae-finetuning) | Check mount and decode. The inspected sample was 1 FPS, below the 2.5 FPS student preset. Keep clips from each source surgery together. |
| [Endo-FM community bundle](https://www.kaggle.com/datasets/nekocat123/endo-fm) | Inspect component names, video lengths, and FPS. The confirmed CholecT45 MP4s are laparoscopic. Confirm a colonoscopy video component and its provenance before counting this as the EndoFM source listed in SurgMotion. |
| [Cholec80 split archive](https://www.kaggle.com/datasets/mohaddesehkz/cholec80) | Candidate for a training source once reassembled, verified against [CAMMA's release](https://camma.unistra.fr/datasets/#cholec80-dataset), and extracted outside training. |

The Kaggle JIGSAWS mirror supplies split metadata. Segmentation mirrors supply images and masks for their own tasks.

In the existing Kaggle-connected notebook, check the inputs without starting
training. The report covers the named sources in Table 1 of the
[SurgMotion paper](https://arxiv.org/html/2602.05638v5#S3.T1) and lists unmatched
mounts as well. It checks paths and file types. Verify the dataset version,
contents, and access terms against the linked release.

```python
from lasana_skill.data.surgmotion_sources import inspect_mounts

display(inspect_mounts())
```

Run this after package setup, before the LASANA preflight cell. Pick an MP4 from
the reported mount and verify the decoder and source FPS on CPU:

```python
from pathlib import Path

import numpy as np

from lasana_skill.data.windows import decode_clips, open_video

video = Path("/kaggle/input/your-mount/path/to/sample.mp4")
with open_video(video) as (capture, info):
    indices = np.arange(min(2, info.frames))
    frames = decode_clips(capture, video, indices, 224)
    print(f"{video.name} | {info.fps:g} FPS | {info.frames} frames | {frames.shape}")
```

### Cholec80 PNG pilot

After attaching `ganumatta/cholec80`, take its mount path from `inspect_mounts()`.
The [uploader's preprocessing notebook](https://github.com/ganuwoahh/cholec80_i3dbilstm_classifier/blob/main/cholec80_tfrecords_creation.ipynb)
maps PNG `000001` to source frame `0` and advances 25 original frames per PNG.
The adapter checks file order, coverage, and alignment with both annotation
files. It follows [SurgMotion's case split](https://github.com/CAIR-HKISI/SurgMotion/blob/main/data_process/cholect80_prepare.py),
with cases 1–40 for training and 41–80 for testing.

```python
from dataclasses import replace
from pathlib import Path

from lasana_skill.config import load_student, load_study
from lasana_skill.data.cholec80 import cholec80_split_table, read_cholec80_case
from lasana_skill.data.surgmotion_sources import assemble_manifest

root = Path("/kaggle/input/datasets/ganumatta/cholec80")  # Use the observed mount.
work = Path("/kaggle/working")
display(read_cholec80_case(root, 1).head())
splits = cholec80_split_table(root, work / "cholec80-png-splits.csv", cases=[1, 2, 41])
manifest = assemble_manifest({"Cholec80": splits}, work / "cholec80-png-pilot.csv")

study = load_study(repo / "configs/frozen_probe.toml")
base = load_student(repo / "configs/student_pilot.toml")
student = replace(base, sampling=replace(base.sampling, fps=1.0))
```

Install the repo's `student` extra for X3D, then use `distill(study, student,
manifest, teacher_frames=(16,), stage_epochs=(1,))` for the first run. The
runner opens the mounted PNGs directly. The 1 FPS override applies to this
pilot, while original 25 FPS Cholec80 video supports the 2.5 FPS preset.
Phase and tool labels are available from `read_cholec80_case()` for a future
workflow task. Distillation uses the SurgMotion embeddings as targets.

### Other video inputs

Add authorized inputs through Kaggle's **Add Input**. For PitVis, the public train/validation
release has a [suggested split](https://discovery.ucl.ac.uk/id/eprint/10212075/1/1-s2.0-S1361841525002634-main.pdf#page=4)
that can be generated automatically:

```python
from lasana_skill.data.surgmotion_sources import assemble_manifest, pitvis_split_table

work = "/kaggle/working"
pitvis = pitvis_split_table("/kaggle/input/your-pitvis-mount", f"{work}/pitvis-splits.csv")
split_tables = {"PitVis": pitvis}
# Add each additional source's reviewed table to split_tables.
manifest = assemble_manifest(split_tables, f"{work}/surgmotion-transfer.csv")
```

Other per-source split tables use `recording_id,group_id,split,video_path` with
an optional `score`. A `video_path` for a numbered PNG directory needs an
explicit `frame_fps` column. The assembler fills in dataset and specialty. Give known
copies or alternate encodes of the same surgery a common `shared_case_id`
across source tables and keep them in one split. This matters for
[Cholec80 and M2CAI-2016](https://camma.unistra.fr/datasets/).

You can also directly author one combined CSV with these columns. Use
absolute Kaggle paths or paths relative to the CSV. This example shows the
format. Replace the paths and assignments with your own dataset files and splits.

```csv
dataset,specialty,recording_id,group_id,split,video_path,score
JIGSAWS,skill_training,Suturing_B001,B,train,/kaggle/input/example-jigsaws/Suturing_B001_capture1.avi,16
JIGSAWS,skill_training,Suturing_C001,C,val,/kaggle/input/example-jigsaws/Suturing_C001_capture1.avi,20
JIGSAWS,skill_training,Suturing_D001,D,test,/kaggle/input/example-jigsaws/Suturing_D001_capture1.avi,22
Cholec80,laparoscopy,video01,case01,train,/kaggle/input/example-cholec80/video01.mp4,
```

Use the same group ID for recordings of a JIGSAWS surgeon when evaluating
generalization to unseen surgeons. Use the dataset's assigned splits where
available and keep the held-out groups out of the distillation pool. Leave
scores empty for unlabeled transfer videos. Score evaluation requires at least
two scored recordings in both the training and requested evaluation split.
SurgMotion's paper lists JIGSAWS, AIxSuture, Cholec80, M2CAI-2016, and AutoLaparo
among the sources, alongside private institutional video. Start with an
accessible subset and record which dataset versions and splits you used.

In the Kaggle notebook after package setup, use a small manifest of eligible
videos for the first distillation run. The corpus runner can train from that
manifest without a LASANA mount.

```python
from lasana_skill.config import load_student, load_study
from lasana_skill.experiments.corpus_distillation import distill

study = load_study(repo / "configs/frozen_probe.toml")
student = load_student(repo / "configs/student_pilot.toml")
manifest = "/kaggle/working/surgmotion-transfer.csv"
distilled = distill(
    study, student, manifest, teacher_frames=(16,), stage_epochs=(1,),
)
```

The distillation defaults to 16-frame then 64-frame teacher clips at 1 FPS,
with a deterministic 224-pixel center crop for cached targets. Both stages use
the same X3D backbone. The default student preset uses four frames at 2.5 FPS.
Its clips come from within the teacher clip's time span. Use
`teacher_frames=(16,)` for a shorter first run or set `stage_epochs` to
specify the epoch budget per stage. Teacher embeddings are cached on Kaggle.
Use `use_frame_cache=True` for a subset where the sampled RGB frames fit on disk.

### Resume interrupted distillation

Each completed epoch replaces `checkpoint_latest.pt` atomically. It contains
the backbone, projection, optimizer, random states, epoch history, data hashes,
and training settings. `distilled_backbone.pt` is the final evaluation export.
The runner prints the checkpoint path when it starts.

Keep a copy of the checkpoint and manifest outside the live Kaggle session.
Download them during interactive pilots or retain them with saved
[Kaggle notebook outputs](https://www.kaggle.com/docs/notebooks). Restoring the
embedding cache is optional and can save teacher inference time. Resume with
the same input files, manifest contents, student configuration, teacher,
stage plan, and device type. The resumed run writes into a new directory.

```python
from pathlib import Path

distilled = distill(
    study, student, manifest,
    teacher_frames=(16,), stage_epochs=(3,),  # Match the interrupted run.
    resume_from=Path("/kaggle/input/your-saved-run/checkpoint_latest.pt"),
)
```

### Evaluate held-out scores

Score evaluation learns a ridge head on training features. Omit
`distilled_run` for the matching pretrained X3D baseline. Set `split="test"`
after selecting the design on validation. This entry point evaluates
recording-level scores. Workflow or gesture evaluation needs task-specific
labels and metrics.

```python
from lasana_skill.experiments.corpus_distillation import evaluate_scores

metrics, results = evaluate_scores(
    study, student, manifest, "JIGSAWS", distilled_run=distilled, split="val",
)
```

