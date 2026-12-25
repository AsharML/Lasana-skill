# Surgical Skill Assessment & Grounded Feedback — Project Summary & Research Plan

*Last updated: 2026-12-18*

---

## 1. Project Overview & Two Complementary Tracks

This repository (`lasana-skill`) explores automated surgical skill assessment (OSATS scoring, error detection, and interpretable feedback) across surgical benchmarks (**JIGSAWS**, **LASANA**, and **Cholec80**) under Kaggle T4 compute constraints.

| Track | Core Approach | Main Goal | Parameter / Compute Profile |
| --- | --- | --- | --- |
| **Track A: Video Distillation** | Distill frozen **`SurgMotion-vitl`** (`vit_large`, ~304M params) → **`X3D-M`** (~3.0M backbone / ~3.8M w/ head) | **~80×–100× parameter reduction** (~99% smaller) while preserving global video skill representations | Teacher @ `1.0` FPS (`16` / `64` frames); Student `x3d_m` @ `16` frames (`256×256`), `1.0` FPS on `ganumatta/cholec80` PNGs or `4.0` FPS on raw 25 FPS MP4s |
| **Track B: Grounded Skill & Feedback** | **`nvidia/LocateAnything-3B`** (~3.8B params: **MoonViT** + **Qwen2.5-3B**) zero-shot dual extraction → 2D tool kinematics + MoonViT features | **Interpretable OSATS scoring** (global + 6 sub-domains), **timestamped error localization**, and **actionable coaching feedback** | Single-frame localization + cached MoonViT embeddings @ `1.0` FPS (`~3.1 s/frame` on T4) |

> **Why `x3d_m` over `x3d_xs` for Track A?** Both have nearly identical parameter counts (~3.0M backbone / ~3.8M w/ Kinetics-400 head), giving the same parameter reduction vs. `SurgMotion-vitl` (~304M). `x3d_m` (`16` frames, `256×256`, ~6.2G FLOPs) preserves far richer spatial/temporal detail than `x3d_xs` (`4` frames, `182×182`, ~0.6G FLOPs) and matches SurgMotion's 16-frame stage 1:1 at 1 FPS.

---

## 2. Current Status & Repository Artifacts

### Track A — SurgMotion → X3D-M Distillation (Cholec80)
- **Config created**: `configs/student_x3d_m_cholec80.toml` (`teacher = "surgmotion"`, `variant = "x3d_m"`, `frames = 16`, `fps = 1.0`, `crop_size = 256`, `clips_per_window = 4`, `distill_epochs = 10`).
- **Time-budget checkpointing added**: `src/lasana_skill/experiments/corpus_distillation.py` now supports `max_hours: float | None = None` (excluded from `run_settings` so resumed runs match), checking the deadline before each teacher-caching video and before each epoch, and writing `checkpoint_latest.pt`, `distilled_backbone.pt`, `history.csv`, and `run.json` (`stopped_early`, `elapsed_hours`).
- **Unattended Kaggle notebook**: `notebooks/cholec80-x3d-m-distill.ipynb` (5 cells, `nbformat=4.5`, `MAX_HOURS = 11.5`, targets `ganumatta/cholec80`).
- **Cholec80 data findings**:
  - `ganumatta/cholec80` extracts **1 PNG per 25 source frames (1.0 FPS)** — `video01` has ~1,733 PNGs (~29 min at 25 FPS = ~43,325 source frames). Therefore `fps = 4.0` is only valid on raw 25 FPS MP4s (e.g., official CAMMA release) or pre-extracted 4 FPS PNGs.
  - Because MP4 decoding bottlenecks Kaggle's CPU, pre-extracting frame caches offline on PC (`surgmotion_1fps_224/` and `x3d_m_4fps_256/`) using `videoXX_000001.png` naming is the recommended route once the Cholec80 MP4s are available from the other PC.

### Track B — LocateAnything-3B Grounded Probing & JIGSAWS Benchmark
- **LASANA zero-shot probe**: `notebooks/locate-anything-lasana-probe.ipynb`
  - Verified on Kaggle T4 across **14 sampled frames** from `asharjamal/surgical-dataset` (`baah.mkv`, `baialt.mkv`, `baiodly.mkv`).
  - Detected **78 boxes** (`balloon: 14`, `surgical grasper: 31`, `laparoscopic scissors: 18`, `surgical instrument tip: 15`).
  - Visual takeaways: `balloon` localization was **14/14 spot-on** even mid-resection; tool tips were frequently tight; `surgical grasper` occasionally boxed corner alligator clips and overlapped with `laparoscopic scissors`.
- **JIGSAWS 1 FPS zero-shot probe & prompt tuning**: `notebooks/locate-anything-jigsaws-1fps.ipynb`
  - Verified on `/kaggle/input/datasets/asharjamalbyco/jigsaw` (**206** stereo `.avi` videos; **103 `capture1` trials / 9,433 frames @ 1 FPS**: `Suturing` = 39 trials / 4,367 frames, `Knot_Tying` = 36 trials / 2,042 frames, `Needle_Passing` = 28 trials / 3,024 frames).
  - Generic prompts (`"robotic surgical gripper"`, `"surgical needle"`) collapsed into full-frame `[0, 0, 998, 998]` boxes.
  - Sharper, visually grounded prompts + area filtering (`0.0005 < area_frac <= 0.65`) fixed this dramatically (`4.77 s/frame` across 5 prompts on 9 frames):
    - `silver metal tip of robotic instrument`: `13/15` valid, avg area `0.030`
    - `left black robotic arm`: `7/8` valid, avg area `0.177`
    - `right black robotic arm`: `5/8` valid, avg area `0.112`
    - `curved silver needle`: `9/9` valid, avg area `0.025`
    - `black thread`: `8/8` valid, avg area `0.084`
- **JIGSAWS Suturing smoke test**: `notebooks/jigsaws-suturing-locate-louo.ipynb`
  - Ran end-to-end on 2 trials from distinct surgeons (`Suturing_D005`: 60 frames in `185.8s`, `3.10 s/frame`; `Suturing_F005`: 69 frames in `215.9s`, `3.13 s/frame`).
  - Verified MoonViT shape `(T, 4608)`, `X_kin` `(n, 44)`, `X_vit` `(n, 13824)`, and zero-error LOUO execution.
- **Full JIGSAWS 1 FPS extraction & LOUO Commit (IN PROGRESS)**: `notebooks/jigsaws-all-locate-louo.ipynb`
  - Running unattended via Kaggle **Save & Run All (Commit)** on `GPU T4` (`transformers 4.57.6`).
  - Covers all **103 `capture1` trials (9,433 frames @ 1 FPS)** ordered `Suturing` → `Knot_Tying` → `Needle_Passing`.
  - Uses `MAX_HOURS = 11.0` (1-hour buffer before Kaggle's 12h cutoff), atomic per-trial `.npz` checkpointing, and auto-resume from any attached previous notebook output.
  - Confirmed healthy startup logs through `130.7s` (`Ready: nvidia/LocateAnything-3B on cuda:0`).

---

## 3. Key Technical Findings & Kaggle T4 Gotchas Resolved

| Issue | Root Cause | Fix Applied |
| --- | --- | --- |
| `ValueError: Unrecognized configuration class LocateAnythingConfig` | `pipeline("image-text-to-text")` looks up `AutoModelForImageTextToText` | Load via `AutoModel.from_pretrained(..., trust_remote_code=True)` + `AutoProcessor` |
| `ImportError: decord, lmdb` | Required by `processing_locateanything.py` | Added `decord`, `lmdb` to install cell |
| `TypeError: unexpected keyword argument 'allow_all_kernels'` | Kaggle defaulted to `transformers 5.x`; `LocateAnything-3B` targets `4.x` | Pinned `"transformers>=4.51.0,<5.0.0"` (`4.57.6` works cleanly) |
| `model.generate()` crashes or hangs in repetition loops | Requires `tokenizer=` and `use_cache=True`; default `generation_mode="hybrid"` loops repeating boxes until `max_new_tokens` | Passed `tokenizer=processor.tokenizer`, `use_cache=True`, `generation_mode="slow"`, `max_new_tokens=96` (or `128`) |
| 0 boxes parsed by standard regex | Model outputs `<box><x1><y1><x2><y2></box>` (0–1000 normalized) | Updated parser for `<box><...></box>` tag format with deduplication and `area_frac` filtering |
| Slow inference on T4 | Re-running MoonViT once per prompt; T4 (`sm_75`) lacks Ampere+ instructions for `flash_attn` / `magi_attention`, falling back to SDPA | Resized frames to `MAX_SIDE = 640` and cached `vit_cache = model.extract_feature(...)` once per frame (cut 3-prompt latency to **`~3.1–3.9 s/frame`**) |
| `aditya9790/jigsaws-skill-assessment-working-set` has no videos | Contains only `Experimental_setup/` split metadata | Switched to `/kaggle/input/datasets/asharjamalbyco/jigsaw` (contains all 206 `.avi` videos + `meta_file_*.txt`) |

---

## 4. What the Current JIGSAWS Run Saves (Zero Re-Extraction Needed)

Every completed trial is saved atomically to `/kaggle/working/jigsaws_all_1fps/<trial_id>.npz`, storing:
- `task`, `trial_id`, `surgeon_id`, `skill_level`
- `osats_total` (`int32`) and **all 6 individual OSATS `subscores`** (`int32[6]`)
- `frame_size` (`[w, h]`), `timestamps` (`float32[T]`)
- `left_arm` (`float32[T, 4]`), `right_arm` (`float32[T, 4]`), `tips` (`float32[T, 2, 4]`)
- `vit_embeds` (`float16[T, 4608]`) — pooled MoonViT frame embeddings

Also saved by Cell 5:
- `/kaggle/working/jigsaws_all_louo_results.json`
- `/kaggle/working/jigsaws_all_louo_predictions.csv`

All downstream experiments (sub-score prediction, temporal/attentive probing, fusion with SurgMotion/X3D, and timestamped error feedback) can run in **seconds to minutes** by attaching this Kaggle Commit's Output as an Input.

---

## 5. Methodology Currently Running (Baseline)

1. **Uniform 1 FPS sampling** across all 103 JIGSAWS `capture1` trials.
2. **Dual frozen extraction** per frame (`LocateAnything-3B`): MoonViT `4,608`-D embedding + 3-prompt zero-shot boxes (`left black robotic arm`, `right black robotic arm`, `silver metal tip of robotic instrument`).
3. **Trial-level feature construction**:
   - **Kinematics (`44` features)**: Linearly interpolated normalized box centers → `valid_frac`, `path_len`, `speed` (`mean`/`std`/`max`), `accel_mean`, `jerk_mean`, `spread`, `idle_frac`, `area_mean` for each of 4 entities (`left_arm`, `right_arm`, `left_tip`, `right_tip`), plus `duration_s`, `bimanual_dist_mean`, `bimanual_dist_std`, `bimanual_speed_corr`.
   - **MoonViT (`13,824` features)**: Concatenation of temporal `mean`, `std`, and `mean(|v[t+1] - v[t]|)`.
4. **Leak-free Leave-One-User-Out (LOUO) evaluation**: `StandardScaler` (+ `PCA <= 12` for MoonViT) + `RidgeCV` fit strictly inside each surgeon fold. Ablates `Kinematics only`, `MoonViT only`, and `Kinematics + MoonViT` (per task, macro-average, and pooled w/ task one-hot) using **Spearman $\rho$**, **MAE**, **Pearson $r$**, and **CCC**.

---

## 6. SurgMotion Benchmark & Open Research Gaps

From the **SurgMotion** paper (`arXiv:2602.05638`):
- Evaluates a frozen 304M video-native backbone across 17 benchmarks (workflow/phase, short-term actions, CholecT50 triplets, polyp segmentation, depth, and JIGSAWS skill regression) using 4-block 16-head attentive probes.
- **JIGSAWS skill regression SOTA to beat**: **`Spearman = 0.770`**, **`MAE = 2.649`** (vs. GastroNet: `Spearman = 0.500`, `MAE = 3.596`).
- **Four gaps SurgMotion explicitly leaves open** (we do **not** need to repeat its 17 other benchmarks):
  1. **No OSATS sub-domain breakdown** (predicts only a single black-box global score).
  2. **No error localization or coaching feedback** (cannot point to *when* or *which tool motion* lowered the score).
  3. **No explicit spatial/kinematic grounding** (relies strictly on opaque global video embeddings).
  4. **Single skill dataset** (no cross-domain skill transfer to laparoscopic tasks like **LASANA**).

---

## 7. Proposed Next Phase (Prioritized, Low-Compute)

### Phase 1 — Inspect & Complete JIGSAWS 1 FPS Cache *(Immediate)*
- Check `Extraction summary: X/103 trials` when the current Kaggle Commit completes.
- If `X < 103`, attach that version's Output as an Input and re-run **Save & Run All** once to finish the remaining trials.
- Record the baseline LOUO table (`Kinematics only`, `MoonViT only`, `Kinematics + MoonViT`).

### Phase 2 — Fast CPU Experiments on Saved `.npz` Files *(Minutes)*
1. **6-Rubric OSATS Sub-Domain Prediction**: Predict each of the 6 individual OSATS subscores saved in every `.npz` and analyze which rubrics (*Time & Motion*, *Instrument Handling*, *Respect for Tissue*, *Flow*, *Suture Handling*, *Overall*) benefit most from explicit kinematics vs. MoonViT.
2. **Temporal / Attentive Probing Head**: Replace static mean/std pooling with a lightweight 1D-CNN / attention-pooling head over `(T, D)` sequences (matches SurgMotion's attentive probe style while staying `< 2 min` on Kaggle).
3. **Interpretable Attribution & Timestamped Error Feedback**:
   - Compute feature importance / SHAP-style coefficients linking kinematic metrics to OSATS scores.
   - Surface top-K anomalous timestamps per low-scoring trial (jerk spikes, long idle stalls, wide bimanual spread), overlay the saved `LocateAnything-3B` boxes on those keyframes, and generate rubric-grounded feedback snippets.

### Phase 3 — Short, High-Value GPU Comparisons *(~15 min + ~1–2 hr)*
1. **Apples-to-Apples SurgMotion Baseline & Fusion on JIGSAWS (~15 min on T4)**:
   - Extract frozen `SurgMotion-vitl` embeddings on the exact same 103 JIGSAWS `capture1` trials (also confirms whether the paper's MAE/Spearman used 5 vs. 6 summed OSATS categories).
   - Run the same LOUO split comparing: **`SurgMotion` alone** vs. **`LocateAnything-3B` (Kinematics + MoonViT)** vs. **`SurgMotion + LocateAnything-3B Kinematics` fused**.
2. **Cross-Domain Transfer to LASANA `BalloonResection` (~1–2 hr on T4)**:
   - Run the same dual-extraction + kinematic/OSATS + error-localization pipeline on LASANA to demonstrate generalization from **robotic (JIGSAWS)** to **laparoscopic (LASANA)** surgery.

### Phase 4 — Optional: Detection Distillation & Track A Completion
- **Teacher → Student Detector** (if smooth 25–30 FPS trajectories are desired): Use `LocateAnything-3B` to auto-label ~300–500 frames (with box filtering) and train a lightweight **YOLO / RT-DETR** detector running at 100+ FPS.
- **Track A (`SurgMotion → X3D-M`)**: Once the official 25 FPS Cholec80 MP4s are moved from the other PC, pre-extract `surgmotion_1fps_224/` and `x3d_m_4fps_256/` caches and run `notebooks/cholec80-x3d-m-distill.ipynb` (updating `fps = 4.0`).

---

## 8. Open Decisions to Discuss Before Moving Forward

1. **Primary paper framing**: Focus strictly on **Track B (interpretable grounded OSATS + sub-scores + error feedback + fusion)**, or tie **Track A (X3D-M distillation)** in as the compact-model comparison?
2. **Target OSATS definition on JIGSAWS**: Confirm exact paper protocol (**5 vs. 6 summed subscores**, `capture1` vs. stereo `capture1 + capture2`, and **LOUO** fold definition) when we run the apples-to-apples `SurgMotion-vitl` check.
3. **Repo organization**: Keep Track B notebooks/code in `lasana-skill` for now, or split into a separate GitHub repo once the JIGSAWS baseline results are in?
4. **Feedback evaluation**: Qualitative case studies only (keyframe box overlays + timestamped rubric feedback), or also quantitative correlation/synthetic error checks (e.g., comparing detected idle/jerk spikes against novice vs. expert skill levels)?
5. **Fast detector distillation**: Is 1 FPS sufficient for the paper, or should we prioritize pseudo-labeling a 30 FPS YOLO/RT-DETR student to reduce 2D trajectory noise?
