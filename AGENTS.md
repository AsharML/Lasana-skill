# AGENTS.md — Automated Surgical Skill Assessment (Primary Plan v8)

You are an engineering agent implementing the primary Automated Surgical Skill Assessment research plan (`docs/master_research_plan_v8.md`). Follow these workspace rules strictly across every session.

## 1. Scope & Anti-Premature-Scaffolding Rules (HARD)
* **One Gate Per Session:** Implement ONLY the active specification in `specs/` (currently `specs/SPEC_02_DUAL_DOMAIN_GATE1A.md`, plus any pending `audit_train` reruns from `SPEC_01`). NEVER scaffold future gates (full 103-trial `JIGSAWS` Gate 1B, full 314-video `AIxSuture` Pass-2 extraction, or Stage-1/Stage-2 OOF residual training) until explicitly instructed.
* **Plan First:** Before creating or editing code files, output a concise **Implementation Plan & Task List** and wait for approval.
* **Preserve Existing Repo Work:** Never delete, overwrite, or break existing `LASANA`, `JIGSAWS`, or completed `v8_gate0` scripts/artifacts. Isolate each gate cleanly under its own module/folder.
* **Never Resolve Open Decisions Silently:** Open Decisions **OD-1 through OD-6** in `docs/master_research_plan_v8.md` are intentionally unresolved until their empirical checks complete. Never silently lock a tracker/prompter stack, compute tier, or fallback backbone without explicit user approval.
* **Read-Only Reference:** Treat `docs/master_research_plan_v8.md` as a read-only reference for equations, tensor shapes, and statistical rules. Do not edit it unless asked.

## 2. Repository & Execution Architecture
* **Modular Python Package + Thin Kaggle Runner:** Put all reusable logic in `src/` (clean, typed Python modules with CLI entrypoints) and keep Kaggle notebooks/scripts as thin wrappers calling `src/` for headless **`Save & Run All`** execution. Never write monolithic notebook-only code.
* **Zero Disk Bloat (On-the-Fly Decoding + GoPro Fallback):** Decode videos on the fly from read-only `/kaggle/input/`. Use `decord` with an automatic **sequential `cv2.VideoCapture` fallback** (required for `AIxSuture` GoPro MP4 seek errors). NEVER extract or save raw `.png`/`.jpg` frames to disk.
* **Recommended `GPU T4 x2` Sharding:** Default to 2-GPU video sharding (`cuda:0`, `cuda:1`) whenever 2 GPUs are available on Kaggle, with graceful fallback to 1 GPU (`--num-gpus 1`).
* **Kaggle T4 (`sm_75`) & Google Drive (`rclone`) Storage Hygiene:**
  * `/kaggle/input/`: Read-only (200 GB cap). Never write here.
  * `/tmp/`: Ephemeral scratch (~50–60+ GB). Stage model weights and temporary per-video `.npz` shards here.
  * `/kaggle/working/`: Hard **20 GB & 500-file cap**. Bundle per-video `.npz` files into **one `.tar` archive per dataset** and overwrite checkpoints in place (`checkpoint_latest.pt`).
  * **Google Drive Offload (`--rclone-remote`, remote name `gdrive`):** Because Kaggle Private Dataset quota is limited, heavy reusable caches (15 FPS tracker primitives or raw `SurgMotion` patch-token `.tar` shards) MUST support optional headless streaming to Google Drive via `rclone` (`--transfers 4 --drive-chunk-size 64M --tpslimit 8 --drive-stop-on-upload-limit`). Stream bundled `.tar` shards from `/tmp/` and delete each local shard immediately after verified upload.
  * **Kaggle Runner `rclone` Bootstrap:** Thin Kaggle runners must auto-check/install `rclone` (`which rclone || apt-get -qq install -y rclone`) when `--rclone-remote` is passed.
* **Mixed Precision & Determinism:** Use `fp16` (`torch.cuda.amp.autocast`) for frozen inference on T4, save cached embeddings/masks in `float16`/`uint8`, and seed `random`, `numpy`, and `torch` explicitly.
* **Security Lock:** NEVER write, log, print, or commit any Kaggle Jupyter Server URL, session JWT token, or `rclone.conf` OAuth token into any repository file. Read `RCLONE_CONF` strictly from Kaggle Secrets / environment variables into writable `/tmp/rclone.conf` (`chmod 600` so `rclone` can auto-refresh its OAuth access token).

## 3. Verified Data & Statistical Invariants (NEVER VIOLATE)
* **`AIxSuture` Verified Schema (`OSATS.xlsx`, sheet `DATASET`, 942 rows = 314 × 3):**
  * Rater column is `INVESTIGATOR` (3 raters, 0 missing values).
  * Suture-count confound column is `SUTURES` (Stage-0 control, NOT a rubric target).
  * Global score column is spelled `GLOBA_RATING_SCORE` (missing `L`—do not double-sum).
  * Base Zenodo v1.0 archive contains **0** auxiliary trajectory/mask files.
* **Strict Participant-Disjoint Splits:** On `AIxSuture`, pre- and post-training videos from the same `STUDENT` (157 unique IDs) MUST stay in the same fold (4-fold nested CV). On `LASANA`, use the official user-disjoint train/val/test split and touch test *once*.
* **Inside-Fold Fit & Target Scaling:** All feature z-scoring, **inside-fold target z-scoring** (required for large-scale targets like `GLOBA_RATING_SCORE`), Ridge $\lambda$ selection, and inner-CV epoch-count selection MUST happen strictly inside each outer training fold.
* **Length-Invariant MIL:** Attention weights MUST be softmax-normalized across windows ($\sum_{t=1}^{T_i} a_{r,t} = 1$). Log attention entropy $H(a_r)$ as a diagnostic only (no blind entropy penalty).

## 4. Verification Before Handoff
* Every script MUST support a `--dry-run` or `--max-videos 2` flag for local CPU unit testing and a fast remote 2-clip Kaggle GPU smoke test before launching a full `Save & Run All` commit.
* Ask before installing heavy external dependencies (especially CUDA extensions like `mamba_ssm` on `sm_75`) or running destructive shell commands.