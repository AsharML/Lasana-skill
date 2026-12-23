# SPEC 02: Phase 0b Tracker Smoke Test (OD-1) & Dual-Domain Gate 1A (Tracking Quality + Stationary Noise-Floor Gate)

**Reference Plan:** `docs/master_research_plan_v8.md` (Section 3.2, 5, 6 — Steps 2b & 3, and OD-1)  
**Prerequisite:** Gate 0 (`AIxSuture` passed; 2-min `audit_train` rerun completes schema/ICC verification).  
**Active Datasets:** Small QC subsets ONLY — **15–18 `JIGSAWS` trials** (all 3 tasks: Suturing, Knot Tying, Needle Passing) AND **15–20 `AIxSuture` clips** (including heavy gloved-hand occlusion cases).  
**Out of Scope (DO NOT IMPLEMENT):** Full 103-trial `JIGSAWS` Gate 1B, full 314-video `AIxSuture` Pass-2 extraction, Stage-1 RidgeCV training, Stage-2 OOF residual MIL training, or `LASANA` camera-motion homography (deferred until OD-1 passes Gate 1A).

---

## 1. Deliverables (Exact Files to Create)

Isolate all Gate 1A code cleanly under `src/v8_gate1a/` plus one thin Kaggle runner:

1. `src/v8_gate1a/trackers.py` — Clean tracker adapter interface supporting head-to-head OD-1 candidates (`SurgSAM-2`, vanilla `SAM 2.1`, and optional `SurgSLOT-SAM2` / `OFL-SAM2` support-frame prompting).
2. `src/v8_gate1a/kinematics.py` — Deterministic Savitzky-Golay denoising, short-occlusion interpolation ($\le 0.5\text{ s}$), derivative computation (velocity, acceleration, jerk), Welch $3\text{--}6\text{ Hz}$ bandpower, and stationary-vs.-active SNR noise-floor metrics.
3. `src/v8_gate1a/rclone_utils.py` — Lightweight, optional Google Drive (`gdrive`) shard uploader/downloader reading `RCLONE_CONF` from Kaggle Secrets or environment variables into writable `/tmp/rclone.conf` (`chmod 600`, never written to repo or logged).
4. `src/v8_gate1a/run_smoke_od1.py` — **Phase 0b (15–20 min T4):** Head-to-head smoke test on 5 `JIGSAWS` + 5 `AIxSuture` clips comparing `SurgSAM-2` vs. vanilla `SAM 2.1` under identical Frame-0 boxes/masks (checking `sm_75` stability, real T4 FPS, and open-surgery domain shift).
5. `src/v8_gate1a/run_gate1a_qc.py` — **Dual-Domain Gate 1A (~1 h T4):** Runs the selected OD-1 candidate on 15–18 `JIGSAWS` trials + 15–20 `AIxSuture` clips at `15 FPS`, caches reusable tracker primitives, computes tracking survival, ID-swap rate, $14 \times 14$ dilated peritool-ring stability, and stationary noise-floor SNR.
6. `scripts/gate1a/run_gate1a_kaggle.py` — Thin Kaggle T4 (`GPU T4 x2` recommended, 1-GPU fallback) runner for headless `Save & Run All` with auto-`rclone` check (`which rclone || apt-get -qq install -y rclone`) and optional `--rclone-remote gdrive:ssa_cache/gate1a`.

---

## 2. Exact Module Specifications

### 2.1 `src/v8_gate1a/trackers.py` (OD-1 Adapter — Do Not Lock Winner Yet)
* **Abstract Interface:** `BaseToolTracker.track_video(video_path, fps=15, init_prompts=...) -> dict` returning compact, reusable tracker primitives (NEVER save raw video frames or full-res masks):
  * `masks_14x14`: `uint8` (or bit-packed) array of shape `[N_frames, E, 14, 14]` aligned to `SurgMotion-vitl`'s spatial patch grid (supporting Pass-2 pooling for $r_{\text{dil}} \in \{0, 1, 2\}$ without re-tracking).
  * `centroids`: `float32` array of shape `[N_frames, E, 2]` normalized to $[0, 1]^2$ (`NaN` on missed frames).
  * `boxes`: `float32` array of shape `[N_frames, E, 4]` normalized `[x1, y1, x2, y2]` (`NaN` on missed frames).
  * `areas`: `float32` array of shape `[N_frames, E]` (normalized foreground pixel ratio).
  * `angles`: `float32` array of shape `[N_frames, E]` (mask PCA principal axis angle in radians).
  * `confidences`: `float32` array of shape `[N_frames, E]` (tracker score / occlusion flag).
  * `fps_measured`: `float` (real wall-clock FPS on T4).
* **Required Adapters for Phase 0b Comparison:**
  1. **`sam2_vanilla`:** Vanilla `SAM 2.1` (`hiera_small`) — critical control for bright overhead `AIxSuture` gloved hands.
  2. **`surgsam2`:** `SurgSAM-2` (`sam2.1_hiera_s_endo18.pth`) — tests endoscopic-to-open-surgery domain shift directly.
  3. **Optional Plug-In Hook:** Clean hook for `SurgSLOT-SAM2` (`HeverLaw/SurgSLOT`) or `OFL-SAM2` / `FATE-SAM` few-shot support-frame prompting (do NOT install `mamba_ssm` on `sm_75` without explicit user approval).
* **Video Decoding:** On-the-fly `decord` with automatic sequential `cv2` fallback at `15 FPS` (zero PNG disk writes).

### 2.2 `src/v8_gate1a/kinematics.py` (Denoising & Stationary Noise-Floor Gate)
* **Short-Gap Interpolation:** Linearly interpolate missing (`NaN`) centroid gaps $\le 0.5\text{ s}$ ($\le 7$ frames at `15 FPS`); leave longer gaps masked so derivatives never bridge long occlusions.
* **Savitzky-Golay Filtering:** Apply `scipy.signal.savgol_filter` (polynomial order `3`, window $\approx 0.5\text{ s}$, i.e., `7` or `9` odd frames at `15 FPS`) to `centroids` *before* finite-difference differentiation:
  * Velocity $v_{e,n} = \dot{p}_{e,n}$, acceleration $a_{e,n} = \ddot{p}_{e,n}$, jerk $j_{e,n} = \dddot{p}_{e,n}$.
  * Welch PSD $3\text{--}6\text{ Hz}$ bandpower over valid contiguous segments ($\ge 2\text{ s}$).
* **Stationary-Tool Noise-Floor Test (CRITICAL):**
  * Automatically identify **stationary segments** (lowest 10% speed windows or tagged idle intervals) vs. **active-motion segments** (top 50% speed windows) per clip.
  * Compute **Active-to-Stationary SNR** ($\text{median}_{\text{active}} / (\text{median}_{\text{stationary}} + \varepsilon)$) for **raw** vs. **Savitzky-Golay smoothed** velocity, jerk, and $3\text{--}6\text{ Hz}$ bandpower.
  * Flag explicitly in `noise_floor_report.json` whether jerk and $3\text{--}6\text{ Hz}$ bandpower clear the noise floor (`SNR > 2.0` recommended) on each domain, or must be pruned to velocity/path/pause/area only.

### 2.3 `src/v8_gate1a/rclone_utils.py` (Optional Google Drive Caching Hook)
* **Credential Loading:** Read `RCLONE_CONF` from `kaggle_secrets.UserSecretsClient().get_secret("RCLONE_CONF")` (fallback to `os.environ.get("RCLONE_CONF")`) and write to writable `/tmp/rclone.conf` with `0600` permissions (so `rclone` can auto-refresh its OAuth access token).
* **Upload Helper:** `upload_tar_to_drive(local_tar_path, remote_dir)` invoking:
  `rclone --config /tmp/rclone.conf copy <local_tar_path> <remote_dir> --transfers 4 --drive-chunk-size 64M --tpslimit 8 --drive-stop-on-upload-limit`
* **Safe No-Op:** If `--rclone-remote` is not passed (or during `--dry-run`), skip Drive upload cleanly without failing.

### 2.4 `src/v8_gate1a/run_gate1a_qc.py` (Dual-Domain Gate 1A Metrics)
* **Inputs:** `--jigsaws-dir`, `--aixsuture-dir`, `--tracker {sam2_vanilla,surgsam2,...}`, `--n-jigsaws 15`, `--n-aixsuture 15`, `--fps 15`, `--tmp-dir /tmp/gate1a_shards`, `--out-tar /kaggle/working/gate1a_dual_qc.tar`, `--out-json /kaggle/working/noise_floor_report.json`, `--rclone-remote` (optional, e.g., `gdrive:ssa_cache/gate1a`).
* **Metrics Reported Separately for `JIGSAWS` and `AIxSuture`:**
  1. **Real T4 FPS** & projected full-dataset runtime (103 `JIGSAWS` trials vs. 314 `AIxSuture` videos).
  2. **Tracking Survival Rate (%):** Fraction of frames with valid non-empty tool mask ($\ge 1$ tool detected).
  3. **ID-Swap / Jump Rate:** Rate of abrupt single-frame centroid teleports ($> 0.15$ normalized frame width) or left/right swaps.
  4. **Dilated Peritool-Ring Coverage ($14 \times 14$ grid):** Mean active patch fraction for dilation radii $r_{\text{dil}} \in \{0, 1, 2\}$ and missed-frame global-fallback rate ($\sum R_t = 0$).
  5. **Active-to-Stationary SNR:** Raw vs. Savitzky-Golay smoothed velocity, jerk, and $3\text{--}6\text{ Hz}$ bandpower.
* **Pass/Fail Gate (HARD):**
  * **PASS:** Tracking survival $\ge 80\%$ and smoothed active motion clearly exceeds the stationary noise floor across both domains.
  * **PARTIAL (`AIxSuture` Graceful Degradation):** If `JIGSAWS` passes cleanly but `AIxSuture` jerk/ID-swap fails while $14 \times 14$ ring coverage holds, flag `AIxSuture` for peritool-ring pooling + ID-invariant macro motion only (dropping 3rd-derivative jerk & left/right bimanual features).
  * **FAIL:** Swap OD-1 tracker/prompter (or pivot to All-MIS alternative plan).

---

## 3. Acceptance Criteria & Dry-Run Smoke Test

Before concluding the Antigravity session, all of the following MUST pass:
1. **Local CPU Unit Tests:** Synthetic trajectory tests verifying (a) $\le 0.5\text{ s}$ gap interpolation vs. $> 0.5\text{ s}$ gap masking, (b) Savitzky-Golay smoothing reduces high-frequency jitter SNR cleanly, (c) $14 \times 14$ morphological dilation ($r_{\text{dil}} \in \{0, 1, 2\}$) produces valid binary masks with global-fallback flag when empty, (d) `rclone_utils.py` skips cleanly when `--rclone-remote` is omitted, and (e) single-`.tar` packaging stays under 500 files.
2. **Remote 2-Clip Kaggle T4 Smoke Test:** `run_smoke_od1.py --max-videos 2` runs on 1 `JIGSAWS` + 1 `AIxSuture` clip comparing `sam2_vanilla` vs. `surgsam2`, writes zero PNGs, and outputs a valid `noise_floor_report.json` + `< 80 MB` `.tar` archive (plus verified upload to `gdrive:ssa_cache/gate1a` if `--rclone-remote` is passed).