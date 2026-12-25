# SPEC 01: Phase 0 Metadata Audit & Gate 0 (`SurgMotion-vitl` Global Probe)

**Reference Plan:** `docs/master_research_plan_v8.md` (Section 3.1, 3.3, 3.4, 4, and 6 — Steps 1 & 2 only)  
**Active Dataset:** `AIxSuture` (primary, 314 videos — Pass-1 extraction completed; `audit_train` rerun pending). `LASANA` / `JIGSAWS` Pass-1 extraction supported via the same CLI whenever scheduled.  
**Out of Scope (DO NOT IMPLEMENT):** Tool tracking (OD-1), Savitzky-Golay kinematics, Pass-2 dilated peritool-ring pooling, Stage-1 physical concepts, or OOF residualization.

---

## 1. Deliverables (Exact Files)

1. `src/v8_gate0/audit_aixsuture.py` — Zero-GPU Phase 0 metadata & archive auditor.
2. `src/v8_gate0/extract_surgmotion_global.py` — Pass-1 frozen `SurgMotion-vitl` global window feature extractor (`16 s @ 1 FPS / 224x224`, 8 s stride, `GPU T4 x2` sharding, optional `--rclone-remote` raw patch-token streaming).
3. `src/v8_gate0/models/compact_mil.py` — Compact shared-projection ($d \le 64$) length-invariant Softmax-MIL head.
4. `src/v8_gate0/train_gate0_mil.py` — Leak-free Gate 0 training, Stage-0 confound controls (`duration_s` and `SUTURES`), inside-fold target z-scoring, and participant-clustered bootstrap evaluation.
5. `scripts/gate0/run_gate0_kaggle.py` — Thin CLI orchestrator supporting `--stage {all,extract,audit_train}` and respecting Kaggle T4 `/tmp/` and `/kaggle/working/` limits.

---

## 2. Exact Module Specifications (Synced with Verified `AIxSuture` Schema)

### 2.1 `src/v8_gate0/audit_aixsuture.py` (Phase 0 — 4-Point Binary Audit)
* **Inputs:** `--excel-path` (`OSATS.xlsx`, sheet `DATASET`, 942 rows = 314 × 3), `--archive-dir`, `--out-json` (`phase0_aixsuture_audit.json`).
* **Verified Schema Columns:**
  * Student ID: `STUDENT` (157 unique IDs, 2 pre/post videos each).
  * Rater ID: `INVESTIGATOR` (3 raters, 0 missing values).
  * Suture-count confound: `SUTURES` (Stage-0 control, NOT a rubric target).
  * 8 OSATS criteria: `OSATS_RESPECT`, `OSATS_MOTION`, `OSATS_INSTRUMENT`, `OSATS_SUTURE`, `OSATS_FLOW`, `OSATS_KNOWLEDGE`, `OSATS_PERFORMANCE`, `OSATS_FINAL_QUALITY`.
  * Summed GRS: `GLOBA_RATING_SCORE` (exact spelling with missing `L`; do not double-sum).
* **Required Checks:** Verify pairing, compute per-rater mean/std (Rater A < Rater B offset), 3-rater consistency `ICC(3,k)` & absolute-agreement `ICC(2,k)` with attenuation ceilings $\sqrt{\text{ICC}}$, `SUTURES` Spearman $\rho$ with `GLOBA_RATING_SCORE`, and archive trajectory/mask file count (0 in Zenodo v1.0).

### 2.2 `src/v8_gate0/extract_surgmotion_global.py` (Gate 0 — Pass-1 Global Extraction)
* **Inputs:** `--dataset {aixsuture,lasana,jigsaws}`, `--video-dir`, `--manifest-csv`, `--ckpt-path`, `--num-gpus` (auto-detect 2 GPUs on `GPU T4 x2`, fallback to 1), `--tmp-dir /tmp/surgmotion_shards`, `--out-tar /kaggle/working/{dataset}_surgmotion_global.tar`, `--rclone-remote` (optional, e.g., `gdrive:ssa_cache/{dataset}_tokens`), `--max-videos` (dry-run).
* **Sampling & Forward Pass (LOCKED):**
  * Decode on the fly via `decord` with automatic **sequential `cv2.VideoCapture` fallback** for GoPro MP4 seek errors (zero PNG writes).
  * Partition each video into overlapping **16-second windows** with an **8-second stride** (`16` frames @ `1 FPS`, `224x224` $\rightarrow$ $X_t \in \mathbb{R}^{16 \times 3 \times 224 \times 224}$).
  * Forward through **frozen** `SurgMotion-vitl` (`torch.no_grad()`, `fp16` autocast) to obtain $U_t \in \mathbb{R}^{8 \times 14 \times 14 \times 1024}$ and global average pool $z_t^{\text{glob}} \in \mathbb{R}^{1024}$.
* **Outputs & Optional Drive Token Streaming:**
  * Save per-video `.npz` shard (`features` `float16 [T_i, 1024]`, `window_bounds` `float32 [T_i, 2]`, `duration_s` `float32`) in `--tmp-dir` and bundle into **one `.tar`** at `--out-tar`.
  * **Optional Raw Token Cache (`--rclone-remote`):** When extracting a new dataset (e.g., `JIGSAWS` or `LASANA` later) with `--rclone-remote` set, batch raw `float16` patch tokens `[T_i, 8, 14, 14, 1024]` into `.tar` shards in `/tmp/`, upload to `gdrive` via `rclone` (`--transfers 4 --drive-chunk-size 64M --tpslimit 8 --drive-stop-on-upload-limit`), and delete each local token shard immediately after verified upload so Pass-2 peritool-ring pooling can run on free CPU without re-running `SurgMotion-vitl`.

### 2.3 `src/v8_gate0/models/compact_mil.py` (Gate 0 Visual Head)
* Shared linear projection $1024 \rightarrow d$ ($d \le 64$, ~10k–30k trainable params) + `LayerNorm` + `Dropout(0.3)` + per-rubric length-invariant softmax attention ($\sum_{t=1}^{T_i} a_{r,t} = 1$, masking padded windows) + per-rubric linear readout.

### 2.4 `src/v8_gate0/train_gate0_mil.py` (Gate 0 Evaluation & Stage-0 Controls)
* **Splits:** Strict participant-disjoint 4-fold nested CV on `AIxSuture` (grouped by `STUDENT`); official user-disjoint train/val/test split on `LASANA`.
* **Stage-0 Confound Baselines:** Inside-fold `StandardScaler + RidgeCV` on `duration_s` alone and on `SUTURES` alone (`AIxSuture`).
* **Training Policy (LOCKED):**
  * **Inside-fold target z-scoring** (fit mean/std on outer train fold only; invert predictions back to raw scale for MAE/CCC).
  * Loss: $\mathcal{L}_{\text{SmoothL1}}(\beta=0.5) + \lambda_{\text{rank}} \mathcal{L}_{\text{PairwiseRank}}$ (no entropy penalty).
  * Optimizer: `AdamW` ($\text{lr}=3\times 10^{-4}$, cosine annealing to $10^{-6}$, weight decay $10^{-2}$, grad clip $1.0$, batch size $B=16$).
  * **3 random seeds** per fold; inner-CV fixed epoch count selected from `candidate_epochs = [20, 40, 80, 120]`.
* **Outputs (`gate0_results.json`):** Pooled OOF/test Spearman $\rho$, MAE, Lin's CCC, 1,000-resample participant-clustered bootstrap 95% CIs vs. `duration_s` & `SUTURES`, attention entropy $H(a_r)$, and $|\rho(\hat{y}, \text{duration\_s})|$.

---

## 3. Acceptance Criteria
1. `--stage audit_train` reuses saved `aixsuture_surgmotion_global.tar` cleanly in ~2 minutes and outputs valid 3-rater `ICC(3,k)`/`ICC(2,k)` ceilings, `SUTURES` Stage-0 control, and converged `GLOBA_RATING_SCORE` + 8-OSATS metrics.
2. All local CPU unit tests pass (zero student-ID leakage, softmax sum = `1.0 ± 1e-5`, inside-fold target z-scoring, and clean no-op when `--rclone-remote` is omitted).