# Phase 0b Tracking Analysis, Next-Step Roadmap & Occlusion Strategy

## 1. Why NOT to Fine-Tune `SurgSAM-2` for `AIxSuture`
* **Zero mask labels:** Zenodo v1.0 `AIxSuture` ships raw videos only (no trajectories/masks); fine-tuning would require manual annotation or adapting external OSS Challenge labels.
* **Prompting bug, not a weight failure:** `SurgSAM-2` (fine-tuned on dark endoscopic `EndoVis18`) over-expanded under bright overhead lighting (`75%` mean `r0` flooding), whereas **`sam2_vanilla`** already achieved `12–17%` `r0` and `0.0000` L/R swaps on non-flooded clips. The root cause was the giant Frame-0 salience box (`[0.05, 0.05, 0.43, 0.91]`) instructing SAM 2 to segment the pad and gloves.
* **Wrong gate order:** Tracking has not yet passed **Gate 1B (`JIGSAWS`)**. If Gate 1B fails, Path B drops tracking entirely—making any custom tracker fine-tuning wasted effort.

### Literature Reality Check (`OSS Challenge` & `Surg-Pico`)
* **OSS Challenge 2024–2025 (*MedIA* 2026):** Even dedicated supervised open-surgery trackers lost to deep video models overall (best explicit descriptor F1 `0.62`; best retrained 8-item OSATS Macro-F1 `0.49`) due to geometric overhead hand occlusion (**24–26% keypoints hidden, 18–21% out of frame**). One team also exploited stitch count to predict GRS. *Takeaway:* Tracking on `AIxSuture` is a lightweight frozen complement to `SurgMotion-vitl`, not a standalone model.
* **`Surg-Pico` (`arXiv:2611.38649`):** Pure RGB (`Video Swin-T` + PiCO+ MIL, zero tracking) hits **`0.77` mean OSATS $\rho$** and **`0.80` GRS $\rho$** on `AIxSuture` 4-fold CV, but exposes three gaps we target: (1) `JIGSAWS` collapses from `0.69` LOSO to **`0.37–0.38` LOUO** (`0.18` on *Suture/Needle Handling*), (2) weakest `AIxSuture` item is ***Respect for Tissue*** (`-0.12`), and (3) predictions track **suture count** ($\rho = 0.85$) without controlling for it.

---

## 2. Ordered Next Steps (High Information per GPU Hour)

| Step | Action | Why It Must Happen Here |
| :--- | :--- | :--- |
| **Step 1: `AIxSuture` Gate 0 `audit_train` Rerun (~2 min)** | Reuse saved `aixsuture_surgmotion_global.tar` with fixed `OSATS.xlsx` schema (`INVESTIGATOR`, `SUTURES`, `GLOBA_RATING_SCORE`), inside-fold target z-scoring, and `candidate_epochs = [20, 40, 80, 120]`. | Uncaps the artificially depressed `0.533` OSATS / `0.0385` GRS scores; computes true 3-rater $\sqrt{\text{ICC}_3}$ ceilings & Rater A offset; establishes the `SUTURES` Stage-0 confound bar; locks `OD-3` minimum $\Delta\rho$. |
| **Step 2: Phase 0b Prompter + T4 `float16` Patch (2-clip smoke test)** | Drop `surgsam2` on `AIxSuture` (use `sam2_vanilla`). Replace the giant salience box with **3–5 support-bank reference masks (`FATE-SAM` style)** or **motion-first positive/negative points**. Force explicit `torch.float16` and benchmark `hiera_tiny` / `512 px`. | Brings `r0` from `88–93%` down to `10–25%` so Pass-2 peritool-ring pooling does not collapse into plain global pooling. Eliminates Kaggle T4 (`sm_75`) `bfloat16` emulation slowdown (`~70 h` $\rightarrow$ target `~20–25 h`). |
| **Step 3: Gate 1A (`15+15` clips) $\rightarrow$ Full `JIGSAWS` Gate 1B (~2–5 h, 1 Commit)** | Run Dual-Domain Gate 1A (tracking survival $\ge 80\%$, `10–25%` `r0`, Savitzky-Golay active-vs.-stationary SNR). Then run full 103-trial `JIGSAWS` Gate 1B **before** touching full 314-video `AIxSuture`. | Gate 1A prunes noisy 3rd-order derivatives (jerk / $3\text{--}6\text{ Hz}$ bandpower) if jitter exceeds signal. `JIGSAWS` Gate 1B is cheap (1 Commit), provides the **76D dVRK 3D oracle**, and tests LOUO rescue—giving a clean **Path A vs. Path B / All-MIS** fork before spending a week of quota on `AIxSuture`. |

---

## 3. Piece-Wise Prompting & Markerless Motion Capture Lessons for Occlusion

### Splitting Objects / Prompts Into Pieces
* **Part-level prompting (`SP-SAM`, `SAM 2 / 2++`):** Segmenting tip, wrist, and shaft separately handles **partial occlusion** (fingers wrapping across a shaft) without bleeding onto the glove.
* **Grid / multi-point tracking (`CoTracker`, `TAPIR`, `PIPs++`):** Visible points carry hidden points through short occlusions via spatial attention, though dense grids are slower on T4.
* **Spatial halving (left/right):** Useful only at Frame 0; breaks mid-video when hands cross during knot tying.
* **The Kinematic Trap:** If half a tool disappears behind a glove, a single 2D mask centroid $p_{e,n}$ jumps toward the visible end, creating **artificial velocity and jerk spikes** upon differentiation.

### How Markerless Human Mocap Solves Occlusion
1. **Articulated Skeletons & Part-Affinity Graphs (`OpenPose`, `ViTPose`, `DeepLabCut`):** Visible parent/child joints constrain hidden joints.
2. **Parametric 3D Shape Priors (`SMPL` / `MANO`):** Regresses smooth, anatomically valid 3D poses even under partial occlusion (used for open-surgery hands in **`ExpOS`**).
3. **Temporal Motion Filters & Memory Gating (`SAMURAI` Kalman filter, `ReMeDI-SAM3`):** Occluded targets coast on momentum instead of corrupting the appearance memory bank.
4. **Multi-View Triangulation:** Available on stereo `JIGSAWS`/`LASANA`, **not** on single-camera overhead `AIxSuture`.

### Practical Takeaways for Our Pipeline
* **Use tight positive/negative points (or 3–5 `FATE-SAM` support-bank masks)** instead of big boxes so SAM 2's native part bias locks onto exposed silver metal and rejects gloves/pad.
* **Add area/motion memory gating:** Prevent flooded/occluded frames from entering SAM 2's memory bank; treat full occlusions as explicit `NaN` gaps ($\le 0.5\text{ s}$ interpolated; longer gaps masked).
* **Open-surgery fallback:** Because overhead gloved hands are almost never occluded while thin metal tips are hidden 24–26% of the time, markerless **3D hand keypoints (`ExpOS` style)** remain a clean, literature-backed fallback *only if* `AIxSuture` instrument masks fail Gate 1A.