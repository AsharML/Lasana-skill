# Master Research Plan v8.1 (Conditional Edition): Physically Grounded Surgical Skill Assessment with Empirical Gate Criteria & Fallback Branches

> **Relationship to `docs/master_research_plan_v8.md`:** Per `AGENTS.md`, `docs/master_research_plan_v8.md` remains untouched as our read-only statistical and architectural baseline. This **v8.1 Conditional Plan** integrates all empirical results measured so far on Kaggle `GPU T4 x2` (Gate 0 `AIxSuture`, Phase 0b / 0b-v2, full `15 + 15` Dual-Domain Gate 1A **`PASS`**, and Gate 1B 2-trial live smoke test), clearly explains how **Gate 1B gates Gate 2 (Step 5)**, and defines **hard quantitative Pass / Partial / Fail criteria and conditional next steps** for every remaining gate. **OD-1** (`sam2_tiny_512` + `GroundingDINO-tiny`) is locked after Gate 1A; **OD-2 through OD-6** remain formally unlocked/configurable until explicit user sign-off.

---

## 1. Research Objective & Verified Empirical State

Automated Surgical Skill Assessment (SSA) aims to predict per-criterion OSATS and Global Rating Scale (GRS) scores from surgical video while attributing score deductions to **verifiable physical behaviors** rather than opaque visual latents or trial-length/stitch-count confounds. We combine **noise-verified 2D tool kinematics** with **dilated peritool-ring token pooling** over frozen `SurgMotion-vitl` (`16 s @ 1 FPS / 224×224`, `8 s` stride) using a **two-stage sequential concept-then-OOF-residual bottleneck** and **length-invariant Softmax-MIL** ($\sum_{t=1}^{T_i} a_{r,t} = 1$).

### Table 1: What Is Already Verified Empirically vs. Literature Baselines

| Benchmark / Check | Literature Anchor | Our Verified Empirical Result So Far | Key Scientific & Engineering Takeaway |
| :--- | :--- | :--- | :--- |
| **`AIxSuture` Schema & Gate 0 Pass-1** (`314` videos, `157` students pre/post, `3` raters) | **`Surg-Pico`** (`arXiv:2611.38649`): `0.77` mean OSATS $\rho$, `0.80` GRS $\rho$ (`0.95–0.96` $\sqrt{\text{ICC}_3}$ ceiling), weakest on *Respect for Tissue* (`-0.12`), confounded by stitch count ($\rho = 0.85$). **`OSS Challenge 24–25`**: pure tracking trails video models (`24–26%` keypoints occluded). | **Gate 0 PASSED** (`~2.5 h` extraction on `T4 x2`): all 8 OSATS criteria beat `duration_s` at **`p = 0.0000`** ($\rho \in [0.455, 0.602]$, mean `0.533` pre-fix; healthy entropy $H \in [3.11, 3.30]$ nats; low duration correlation `0.12–0.19`). Base Zenodo v1.0 has **0** auxiliary masks; columns verified (`INVESTIGATOR`, `SUTURES`, `GLOBA_RATING_SCORE`). | Visual backbone is viable. **Immediate 2-min CPU rerun (`audit_train`)** on saved `aixsuture_surgmotion_global.tar` applies inside-fold target z-scoring + `80–120` epochs to uncap GRS/OSATS $\rho$ and establish the `SUTURES` Stage-0 bar. |
| **Phase 0b-v2 & Gate 1A Dual-Domain Tracking** (`15 JIGSAWS + 15 AIxSuture` full videos @ `15 FPS`) | **`SurgSAM-2`** (`EndoVis18` fine-tuned) vs. vanilla **`SAM 2.1`** (`hiera_small @ 1024 px` vs. **`hiera_tiny @ 512 px`**). | **Gate 1A PASSED (30/30 full clips, `58.6 min` on `T4 x2`):** `sam2_tiny_512` + `GroundingDINO-tiny` hit **`13.68 FPS/GPU`** (`JIGSAWS`, `100.0%` surv, `0.0000` L/R swap, `r0 = 0.214`, vel/jerk/bp SNR `42.6 / 18.5 / 47.2`) and **`12.89 FPS/GPU`** (`AIxSuture`, `99.4%` surv, `0.0096` L/R swap, `0.004` flood rej, `r0 = 0.199`, SNR `85.9 / 29.0 / 91.3`). **`4.2×` faster** than `sam2_vanilla` (`15.45 h` vs. `62.6 h` for full 314 `AIxSuture`). | **OD-1 locked (`sam2_tiny_512` + `GroundingDINO-tiny`).** Zero drape/mat flooding across 30 full videos; rare zero-shot misses (e.g., `Needle_Passing_E003` ring, spare tools on `O72H`/`E39Z`) are left unpatched to avoid clip-specific overfitting. |
| **`JIGSAWS` Unseen-Surgeon & 3D Oracle (Gate 1B)** (`103` trials, `8` surgeons `B–I`, 76D dVRK) | **`SurgMotion`**: `0.770` GRS $\rho$ (`2.649` MAE). **`Surg-Pico`**: collapses `0.69` LOSO $\rightarrow$ **`0.37` LOUO** (`0.18` *Suture/Needle*). **`ReCAP`**: `0.85` LOSO using robot logs. | **Implemented & 2-trial smoke-verified:** `103/103` `capture1.avi` trials matched to `meta_file_*.txt` & exact `76`-col dVRK `.txt` (`Knot_Tying: 36`, `Needle_Passing: 28`, `Suturing: 39`, surgeons `B–I`). Live 20 s oracle showed `bimanual_spread_tip ρ = 0.556` & `centroid_smooth_speed ρ = 0.332` on `Needle_Passing_D001`. Ready for 1-Commit full run (`~2.0–2.5 h`, requires `HF_TOKEN` + `RCLONE_CONF` ON). | Ideal **low-cost falsification & calibration gate** *before* Gate 2: validates whether 2D tracking + peritool-ring pooling beat Pass-1 global `SurgMotion` and selects **tip vs. centroid** + **ring radius (`r1` vs. `r2`)** + **Branch 5A / 5B / 5C**. |
| **`LASANA` Clean Co-Primary** (official user-disjoint test split) | Zero overlap with `SurgMotion-15M` SSL pretraining table (unlike `JIGSAWS`/`AIxSuture`). | Mounted at `/kaggle/input/datasets/asharjamal/surgical-dataset` (`.mkv` clips). Gate 0 extraction & MIL code already wired in `src/v8_gate0/`. | Required co-primary testbed proving gains are not an artifact of `SurgMotion-15M` SSL pretraining overlap; requires relative/homography coordinates in Pass 2 due to moving endoscope. |

---

## 2. Master Conditional Decision Tree (Fail-Safe Research Flow)

```mermaid
flowchart TD
    G0A["Step 1A: AIxSuture Gate 0 audit_train Rerun (2 min CPU) + Step 1B: LASANA Gate 0 Pass-1 (1.5 h T4 x2)"]
    G0A -->|"Both beat duration_s (p < 0.05); Lock OD-3 min delta_rho"| P0B["Step 2: Phase 0b-v2 Prompter and Speed Patch (GroundingDINO-tiny + Flood Gate + hiera_tiny@512px) 4-Clip Smoke Test (5 min)"]
    G0A -->|"LASANA Gate 0 FAILS (SurgMotion <= duration_s)"| SWAP_BB["Backbone Fallback: Benchmark Video Swin-T or Surgical-MAE before Pass-2 coupling"]

    P0B -->|"r0 in 5-30%, zero mat flooding, FPS >= 8 on T4"| G1A["Step 3: Dual-Domain Gate 1A (15 JIGSAWS + 15 AIxSuture) 15 FPS on T4 x2 + rclone Drive (25-45 min)"]
    P0B -->|"GroundingDINO misses tools on Frame 0 / t=5s"| P0B_ALT["Prompter Fallback: LocateAnything-3B on Frame 0/5s (2s/clip) or 3-frame Support-Box Template"]
    P0B_ALT --> G1A

    G1A -->|"PASS Both Domains (Survival >= 80%, Vel SNR > 2, r0 in 5-35%)"| G1B["Step 4: Gate 1B Full 103-Trial JIGSAWS 76D dVRK 3D Oracle (Tip vs Centroid) + 8-Fold LOUO (2-5 h T4 x2)"]
    G1A -->|"PARTIAL: JIGSAWS PASS, AIxSuture jerk/ID noisy but r0 ring OK"| G1B_PART["Prune AIxSuture 3rd-order jerk and L/R ID; keep Peritool-Ring + Macro Motion -> Proceed to Gate 1B"]
    G1B_PART --> G1B
    G1A -->|"FAIL: AIxSuture survival < 50% even after prompter fix"| AIX_HAND["AIxSuture Contingency: Test ExpOS 2D/3D Gloved-Hand Keypoints on 15 clips OR scope tracking strictly to MIS (JIGSAWS + LASANA)"]

    G1B -->|"GATE 1B PASS: dVRK median rho > 0.30 (p < 0.01) AND 8-Fold LOUO delta_rho >= OD-3"| PATH_A["Step 5A (PATH A - Full Dual-Stream): Pass-2 Peritool-Ring + Stage-1 OOF Ridge + Stage-2 Softmax-MIL on AIxSuture + LASANA + JIGSAWS"]
    G1B -->|"dVRK Oracle PASSES and Ring beats Global, but Stage-1 Kinematics add 0 LOUO gain"| PATH_A_RING["Step 5B (PATH A-Lite - Mask-Guided MIL): Keep Pass-2 Peritool-Ring Token Pooling; Drop Stage-1 Kinematic Bottleneck"]
    G1B -->|"GATE 1B FAIL: dVRK Oracle <= 0.15 OR both Kinematics and Ring <= Pass-1 Global"| PATH_B["Step 5C (PATH B - Zero-Waste Pivot): Kill Tool Tracking Immediately (save 20-70h GPU); Confound-Controlled SurgMotion Softmax-MIL + Timestamped Faithfulness"]
```

---

## 3. Upgraded Architecture Specifications (Incorporating Phase 0b Lessons)

All tensor contracts in `docs/master_research_plan_v8.md` (Modules 3.1, 3.3, 3.4) remain intact. **Module 3.2 (Tracking & Kinematics)** is refined in four targeted, low-complexity ways to eliminate every failure mode observed in Phase 0b:

### 3.1 Module 3.2a — Grounded Active-Onset Tool Prompter (Fixes Mat/Drape Flooding)
* **Why `auto_frame0_salience` failed:** Edge salience produced `60–75%`-area boxes covering the blue mat/white pad rim, and on `AIxSuture` (`C16G` `f=0`) tools frequently lie untouched on the mat while hands enter at the frame border. Likewise, pure optical-flow "motion-first" prompting fails on `AIxSuture` because large blue gloved hands dominate pixel motion.
* **Fix:**
  1. Run frozen **`GroundingDINO-tiny`** (`IDEA-Research/grounding-dino-tiny`, native `transformers`, `~0.15 s/frame`) at `t = 0 s` with domain prompts (`"metallic surgical needle holder . surgical forceps . surgical scissors"` on `AIxSuture`; `"robotic surgical instrument shaft and jaw"` on `JIGSAWS`).
  2. **Box Sanity Filter:** Reject any box with normalized area `< 0.002` or `> 0.30` (physically impossible for a single tool; prevents background-drape boxes). If `< 2` valid tools are active at `t = 0 s`, scan sparse onset timestamps `t ∈ {3 s, 6 s, 10 s}` to initialize when suturing begins.
  3. **Positive / Negative Point Refinement (`AIxSuture`):** Inside each detected tool box, sample **1 positive point** on the highest-gradient achromatic pixel (low HSV saturation = specular stainless steel) and **2 negative points** on high-saturation blue pixels (rejecting both the blue nitrile glove and blue surgical drape).

### 3.2 Module 3.2b — `512 px` Fast T4 Inference & Chunk-Boundary Flood/Occlusion Memory Gate
* **T4 Throughput Optimization:** Our code already runs `torch.amp.autocast("cuda", dtype=torch.float16)`. To cut `AIxSuture` runtime from `~68.5 h` to **`~16–22 h` on `GPU T4 x2`**, benchmark **`sam2.1_hiera_tiny` (`image_size = 512`)** against `sam2.1_hiera_small` (`1024 px`), and extract `14×14` masks + 2D geometry directly from **`256×256` mask logits** instead of copying `1080×1920` arrays to CPU every frame.
* **Memory Hygiene Gate (`SAMURAI`-Style Protection Without Internal Surgery):**
  * Any frame where an entity mask balloons past **`area > 0.20`** (`20%` of frame = leaked onto pad/glove) or `confidence < 0.35` is immediately **rejected as an occlusion (`NaN`)** rather than corrupting trajectories or Pass-2 ring masks.
  * At every `150`-frame (`10 s`) chunk boundary, if the carry-over mask is missing, flooded (`area > 0.18`), or collapsed (`area < 0.0005`), **do not pass `add_new_mask`** — re-run `GroundingDINO-tiny` (`0.15 s`) on the new chunk's first frame to self-heal after heavy hand occlusions.

### 3.3 Module 3.2c — Dual Kinematic Reference Points: Area Centroid vs. PCA Distal Tip
* **Solving the Partial-Occlusion Kinematic Trap:** When a surgeon's fingers wrap over half a needle holder, the mask's 2D center of mass jumps backward/forward along the shaft even when the needle tip is completely steady, creating artificial jerk.
* **Zero-Cost Geometric Upgrade:** Using the mask's existing 2D PCA principal axis $\mathbf{u}_{e,n}$, project all foreground mask pixels onto $\mathbf{u}_{e,n}$ and record the **distal tip extremity** $p^{\text{tip}}_{e,n} \in [0,1]^2$ (the endpoint oriented toward the workspace/incision center) alongside the area centroid $p^{\text{cent}}_{e,n} \in [0,1]^2$. Both are cached in the `.npz` shard (`+36 KB/clip`), allowing **Gate 1B's 76D dVRK 3D tool-tip oracle** to empirically select whichever has higher 3D physical correlation.

### 3.4 Modules 3.3 & 3.4 — Two-Pass Pooling & Two-Stage Sequential OOF Bottleneck (Locked Statistical Invariants)
* **Stage-0 Confound Controls (Fit First Inside Each Fold):** `duration_s` (all datasets) and `SUTURES` stitch count (`AIxSuture`).
* **Stage-1 Physical Concept Bottleneck:** Inside-fold z-scored noise-admitted kinematic biomarkers $\tilde{c}_i \in \mathbb{R}^K$ fit via `RidgeCV` / `ElasticNetCV`, generating **inner-fold out-of-fold (OOF) predictions** $\hat{y}^{\text{phys,OOF}}_{i,r}$ before freezing permanently.
* **Stage-2 Compact Visual Residual Softmax-MIL:** Shared bottleneck $d = 24$ (`~25k` params), softmax-normalized window attention ($\sum_t a_{r,t} = 1$), Smooth L1 + pairwise rank loss on $e^{\text{OOF}}_{i,r} = y_{i,r} - \hat{y}^{\text{phys,OOF}}_{i,r}$ (with inside-fold target z-scoring, 3 seeds, inner-CV fixed epochs from `[20, 40, 80, 120]`), reporting **both** *Physics-First* and *Visual-First* $[R^2_{\text{min}}, R^2_{\text{max}}]$ bounds.

---

## 4. Step-by-Step Execution Plan with Hard Failure Criteria & Conditional Branches

Every step below has an explicit **Quantitative Pass Criterion**, **Partial/Degradation Rule**, and **Hard Failure Pivot** so execution never stalls.

### Step 1 — Complete Gate 0 Baseline Lock (`AIxSuture` `audit_train` + `LASANA` Pass-1)

* **1A (`AIxSuture` `audit_train`, ~2 min CPU):** Run fixed `audit_train` on saved `aixsuture_surgmotion_global.tar`.
  * *Outputs:* True 3-rater consistency & absolute-agreement $\sqrt{\text{ICC}_3}$ ceilings, Rater A offset check, `SUTURES`-only and `duration_s + SUTURES` Stage-0 baselines, and target-z-scored `SurgMotion` Softmax-MIL across all 8 OSATS criteria + `GLOBA_RATING_SCORE`.
* **1B (`LASANA` Gate 0 Pass-1, ~1.5 h `T4 x2`):** Run `scripts/gate0/run_gate0_kaggle.py --dataset lasana --stage all` on official user-disjoint train/val/test split.
* **Decision Criteria & Branches:**
  * **PASS:** `SurgMotion` Softmax-MIL beats `duration_s`-only (`p < 0.05`) on both `AIxSuture` (already passed all 8 OSATS at `p = 0.0000`) and `LASANA` (and adds signal beyond `SUTURES` on technical OSATS items such as *Respect for Tissue* / *Instrument Handling*). $\rightarrow$ **Pre-register `OD-3`** (recommended: pooled `JIGSAWS` 8-fold LOUO $\Delta\rho \ge +0.03$ with 95% bootstrap CI $> 0$) and proceed to **Step 2**.
  * **PARTIAL (`AIxSuture` GRS dominated by `SUTURES`):** If `SUTURES` alone explains $> 85\%$ of `GLOBA_RATING_SCORE` variance on `AIxSuture`, keep **mean 8-criterion OSATS $\rho$** (plus *Respect for Tissue*, *Time & Motion*, *Instrument Handling* residualized against `SUTURES`) as the primary `AIxSuture` endpoint — matching `docs/master_research_plan_v8.md`.
  * **FAIL (`LASANA` Gate 0 $\le$ `duration_s`):** Indicates `SurgMotion-vitl`'s `AIxSuture` performance relied on SSL overlap or domain-specific priors. $\rightarrow$ Benchmark a lightweight uncontaminated backbone (`Video Swin-T` / `X3D-M` frozen/LoRA probe) on `LASANA` before running Pass-2 extraction.

### Step 2 — Phase 0b-v2: Prompter + Flood-Gate + `512 px` Speed Verification (~5–10 min T4)

* **Action:** Test upgraded `GroundingDINO-tiny` (+ metal/glove points + `area < 0.20` flood gate + `tip_points`) comparing `sam2_vanilla` (`hiera_small @ 1024 px`) vs. `sam2_tiny_512` (`hiera_tiny @ 512 px` + `256 px` logit geometry) on **4 diagnostic clips**: our two worst Phase 0b flooders (`AIxSuture/C16G`, `JIGSAWS/Suturing_F004`) plus two clean controls (`AIxSuture/R77V`, `JIGSAWS/Knot_Tying_B001`).
* **Decision Criteria & Branches:**
  * **PASS:** Visual `qc_overlays/*.jpg` confirm masks lock onto surgical instruments (zero mat/drape flooding), tubelet `r0` lies in **`0.04–0.35`**, tracking survival $\ge 80\%$, and `sam2_tiny_512` achieves **$\ge 8\text{ FPS}$/GPU** on T4 without losing survival vs. `hiera_small@1024`. $\rightarrow$ Recommend candidate for **OD-1** & proceed to **Step 3**.
  * **PARTIAL (Speed vs. Thin-Tip Trade-Off):** If `512 px` loses thin needle-holder tips on overhead `AIxSuture` (`survival` drops $> 10\%$ vs. `1024 px`) while `hiera_tiny @ 768 px` or `1024 px` holds: use `512 px` on `JIGSAWS` (`~1.5 h` full dataset) and `768 px` (or `10 FPS` sampling — still above Nyquist for `0–4 Hz` voluntary motion if `3–6 Hz` tremor is pruned) on `AIxSuture`.
  * **FAIL (`GroundingDINO-tiny` misses surgical tools on $> 1/4$ clips):** Swap ONLY the Frame-0 prompter (zero change to SAM 2) to **`LocateAnything-3B` on Frame 0 / `t=5s` only** (`~2.5 s/clip`, already verified to detect surgical instrument tips on `LASANA`/`JIGSAWS` in this workspace) and re-run the 4-clip check.

### Step 3 — Dual-Domain Gate 1A: Tracking Survival & Stationary Noise-Floor Gate (`15 + 15` Clips, ~25–45 min `T4 x2`)

* **Action:** Run `scripts/gate1a/run_gate1a_kaggle.py --stage gate1a_qc` on **15 `JIGSAWS` trials** (5 per task) + **15 `AIxSuture` clips** (including heavy gloved-hand occlusion cases) across `cuda:0` & `cuda:1`, streaming `gate1a_dual_qc.tar` (`< 80 MB`) to `gdrive:ssa_cache/gate1a`.
* **Hard Quantitative Criteria & Conditional Branches:**
  * **FULL PASS (Both Domains):**
    * Survival $\ge 80\%$, mean tubelet `r0` $\in [0.04, 0.35]$ (non-flooded), L/R ID-swap rate $\le 5\%$, and Savitzky-Golay smoothed velocity SNR $> 2.0$.
    * **Feature-Level Pruning Rule (Automatic):** Admit 3rd-derivative jerk and `3–6 Hz` Welch bandpower *only* on domains where their smoothed active-to-stationary SNR $> 2.0$; otherwise prune those two features and retain smoothed velocity, path economy, idle/pause ratio, bimanual spread, PCA angle, and area.
    * $\rightarrow$ **Lock OD-1 & OD-4** (with explicit user sign-off) and advance to **Step 4 (Gate 1B)**.
  * **PARTIAL PASS (`JIGSAWS` PASS, `AIxSuture` Occlusion Degradation):**
    * `JIGSAWS` passes all checks, while `AIxSuture` has `50–79%` survival or noisy jerk/ID swaps under gloved-hand occlusion, **yet** non-empty frames have clean tool-localized `14×14` masks (`r0` $\in [0.04, 0.35]$).
    * $\rightarrow$ Flag `AIxSuture` for **graceful degradation** (Pass-2 dilated peritool-ring pooling with automatic global fallback on occluded tubelets + ID-invariant macro motion only; drop 3rd-order jerk & L/R bimanual IDs on `AIxSuture`) and advance to **Step 4 (Gate 1B)**.
  * **HARD FAIL (`AIxSuture` Survival `< 50%` or Severe Flooding Persist, while `JIGSAWS` Passes):**
    * Execute **one** bounded 15-clip test of **2D/3D Gloved-Hand Keypoints (`MediaPipe Hands` / `WiLoR` / `ExpOS`-style)** on `AIxSuture` *only after* `JIGSAWS` passes Gate 1B — OR pivot to an **All-MIS scope (`JIGSAWS` + `LASANA` + `SAR-RARP50`)** if open-surgery tracking adds noise.
  * **HARD FAIL (`JIGSAWS` Fails Gate 1A):** Stop tracking work immediately and inspect whether Path B (`SurgMotion`-only confound-controlled MIL) is preferred.

### Step 4 — Gate 1B: Full 103-Trial `JIGSAWS` Physical-Fidelity (76D dVRK Oracle) & 8-Fold LOUO Gate (~2–5 h `T4 x2`, 1 Commit)

* **Three Sub-Tests Inside Gate 1B:**
  1. **Within-Trial 76D dVRK 3D Kinematic Oracle (Tip vs. Centroid):** Timestamp-align 2D video speed, acceleration, jerk, and bimanual spread against ground-truth 3D dVRK Cartesian slave-arm telemetry across all 103 trials — directly comparing **PCA distal tip $p^{\text{tip}}$ vs. area centroid $p^{\text{cent}}$** and **Savitzky-Golay smoothed vs. raw**.
  2. **Pass-2 Dilated Peritool-Ring ($r_{\text{dil}} \in \{1, 2\}$) vs. Interior-Only ($r_{\text{dil}} = 0$) vs. Pass-1 Global Pooling** under 8-fold pooled LOUO.
  3. **Full Sequential Model (Stage-1 OOF Kinematics + Stage-2 Peritool-Ring Softmax-MIL) vs. Pass-1 `SurgMotion`-Only Softmax-MIL & `duration_s`-Only** across the 6 JIGSAWS GRS subscores, benchmarked directly against `Surg-Pico`'s **`0.37` LOUO collapse**.
* **Hard Quantitative Criteria & Exact Branching Paths:**
  * **BRANCH 5A — FULL PATH A:** Median within-trial dVRK $\rho > 0.30$ ($p < 0.01$) AND pooled 8-fold LOUO $\Delta\rho \ge \text{OD-3}$ (95% bootstrap CI $> 0$) $\rightarrow$ Run full Pass-2 extraction on `LASANA` and `AIxSuture` (314 videos).
  * **BRANCH 5B — PATH A-LITE (Mask-Guided MIL Only):** Dilated peritool-ring beats Pass-1 global pooling on LOUO, *but* Stage-1 scalar kinematics add $\Delta\rho \le 0$ beyond `duration_s` $\rightarrow$ Keep Pass-2 Peritool-Ring Pooling + Stage-0 Confound Control + Stage-2 MIL, drop Stage-1 kinematic bottleneck.
  * **BRANCH 5C — PATH B FAIL-SAFE PIVOT:** dVRK correlation $\rho \le 0.15$ OR neither Stage-1 kinematics nor Pass-2 peritool-ring improves LOUO over Pass-1 global `SurgMotion` MIL $\rightarrow$ **Kill tool tracking immediately** (saving 100% of `AIxSuture` tracking GPU hours) and pivot to Confound-Deconfounded Multi-Domain `SurgMotion` Softmax-MIL + External Timestamped Faithfulness.

### 4.1 How Gate 1B Connects to Gate 2 (Plain-English Summary)

- **Gate 1B (`JIGSAWS`, ~2.0–2.5 h, *next run*):** Our **dress rehearsal & Go/No-Go switch**. It tests the full pipeline (`sam2_tiny_512` tracking → Pass-2 `SurgMotion` peritool-ring pooling → Stage-1 Ridge + Stage-2 Softmax-MIL) on all 103 `JIGSAWS` trials **first** because `JIGSAWS` is small (~1.4 h tracking) and gives us **real 3D robot telemetry (76D dVRK)** to verify physics aren't just noise.
- **Gate 2 (Step 5 — `AIxSuture` 314 videos + `LASANA`, *after Gate 1B*):** Our **main paper experiment** (scaled up *only* for whichever components survive Gate 1B):
  - **If `BRANCH_5A_FULL_PATH_A`:** Run full `sam2_tiny_512` + Pass-2 peritool-ring + Stage-1 OOF Ridge + Stage-2 Softmax-MIL on `AIxSuture` (~15.5 h, 2 chained `T4 x2` Commits) and `LASANA` (~1.5–2 h).
  - **If `BRANCH_5B_RING_MIL_ONLY`:** Same Gate 2 extraction, *but* drop Stage-1 scalar kinematics and run mask-guided peritool-ring MIL only.
  - **If `BRANCH_5C_PATH_B_PIVOT`:** **Skip all `AIxSuture` tracking** (saves **~15.5 GPU hours** immediately!) and run confound-controlled `SurgMotion`-only Softmax-MIL using the `AIxSuture` Gate 0 cache you already extracted.
- **Gate 1B also hands 3 exact settings to Gate 2:** (1) `preferred_point_source` (`tip_points` vs. `centroids`), (2) winning ring dilation (`r1` vs. `r2`), and (3) whether to include Stage-1 kinematics.

### Current Status Checklist (Remaining Runs)

| Order | Run | Status | Runtime (`T4 x2`) | What It Unlocks |
| :- | :--- | :---: | :---: | :--- |
| **1 (Now)** | **Gate 1B** (`notebooks/gate1b_jigsaws_kaggle.ipynb`, `STAGE="all"`, `HF_TOKEN` + `RCLONE_CONF` ON) | **Ready to push & Commit** | **~2.0–2.5 h** (1 Commit) | Locks **Branch 5A / 5B / 5C**, tip vs. centroid, and `r1` vs. `r2` for Gate 2 |
| **2 (Parallel / Anytime)** | **Step 1A:** `AIxSuture` Gate 0 `audit_train` rerun on saved `aixsuture_surgmotion_global.tar` | Pending | **~2 min (CPU)** | Target-z-scored Gate 0 baseline + `SUTURES` Stage-0 control + 3-rater $\sqrt{\text{ICC}_3}$ |
| **3 (Before Gate 2)** | **Step 1B:** `LASANA` Gate 0 Pass-1 (`scripts/gate0/run_gate0_kaggle.py --dataset lasana`) | Pending | **~1.0–1.5 h** | Verifies uncontaminated `SurgMotion` viability (zero SSL overlap) |
| **4 (Gate 2 / Step 5)** | Scale **winning Branch (5A / 5B / 5C)** to `AIxSuture` (314 videos) + `LASANA` + bootstrap & faithfulness | Gated on Gate 1B | **~1 h** (5C) or **~17–18 h** (5A/5B, 2 Commits + `rclone`) | Final primary & co-primary paper results |

### Step 5 — Final Multi-Benchmark Evaluation & Non-Circular Faithfulness (Under Active Branch 5A / 5B / 5C)

1. **ONE Pre-Registered Primary Hypothesis Test:** `AIxSuture` 4-fold participant-disjoint nested CV on **mean 8-criterion OSATS Spearman $\rho$** (1,000-resample participant-clustered bootstrap, $p < 0.05$), MAE, Lin's CCC, % of 3-rater $\sqrt{\text{ICC}_3}$ ceiling, paired pre$\rightarrow$post gain $\Delta\hat{y}$, and $[R^2_{\text{phys,min}}, R^2_{\text{phys,max}}]$ above Stage-0 (`duration_s` + `SUTURES`).
2. **Co-Primary Clean Generalization Test:** `LASANA` official held-out user-disjoint test split (touched once; zero `SurgMotion-15M` SSL overlap).
3. **Secondary Ablations (Holm-Bonferroni) & External Faithfulness (`OD-5`):** Sequential OOF vs. joint concatenation; peritool ring vs. interior vs. global; PCA tip vs. centroid; timestamped gesture/error alignment on `JIGSAWS` (+ optional `SAR-RARP50`) vs. uniform/random baselines + attention entropy $H(a_r)$.

---

## 5. Updated Compute & Storage Budget (Grounded in Measured Kaggle `GPU T4 x2` Runs)

| Step | Scope | Measured / Projected Runtime (`GPU T4 x2`) | Kaggle Output / Drive Footprint | Quota Impact |
| :--- | :--- | :--- | :--- | :--- |
| **Step 1A** | `AIxSuture` Gate 0 `audit_train` rerun | **~2 min (CPU-only)** | `< 1 MB` JSON | **0 GPU h** |
| **Step 1B** | `LASANA` Gate 0 Pass-1 + Compact MIL | **~1.0–1.5 h** | `< 80 MB` `.tar` + JSON | ~1.5 h (1 Commit) |
| **Step 2** | Phase 0b-v2 (`GroundingDINO-tiny` + `512 px` 4-clip test) | **~5–8 min** | `< 5 MB` `.tar` | ~0.15 h |
| **Step 3** | Dual-Domain Gate 1A (`15 JIGSAWS + 15 AIxSuture` @ 15 FPS) | **~25–45 min** (at `512 px`) / ~2.2 h (at `1024 px`) | `< 40 MB` `.tar` + `gdrive` | ~0.5–2.2 h (1 Commit) |
| **Step 4** | **Gate 1B:** Full `103-trial JIGSAWS` (Track + Pass-1/2 + dVRK + LOUO) | **~2.0–2.5 h** (at `512 px`) / ~5.6 h (at `1024 px`) | `< 200 MB` `.tar` + `gdrive` | ~2.5–5.6 h (**1 Commit**) |
| **Step 5 (Path A)** | Pass-2 (`LASANA` + `314 AIxSuture`) + Stage 1/2 + Bootstrap | `LASANA`: **~1.5–2 h**; `AIxSuture`: **~16–22 h** (`512 px`, 2 chained Commits) or ~8–10 h Colab L4 | `< 400 MB` pooled `.tar`s on `gdrive` (`< 20 GB` / `< 500` files) | Scheduled cleanly across 1 weekly quota |
| **Step 5 (Path B)** | Confound-Controlled `SurgMotion` MIL (`AIxSuture` + `LASANA` + `JIGSAWS`) | **~1.0 h total** (caches already extracted in Steps 1 & 4!) | `< 50 MB` JSONs | ~1.0 h |

---

## 6. Open Decisions Register (`OD-1` to `OD-6` — Status & Unlock Triggers)

| ID | Decision | Empirical Evidence Collected So Far | Leading Candidate (Unlocked) | Exact Trigger to Lock |
| :--- | :--- | :--- | :--- | :--- |
| **OD-1** | **Tracking & Prompting Stack** | **LOCKED (Gate 1A `PASS`, 30/30 full clips):** `sam2_tiny_512` + `GroundingDINO-tiny` (`13.7 / 12.9 FPS/GPU`, `100.0% / 99.4%` surv, `0.0000 / 0.0096` L/R swap, `r0 = 0.214 / 0.199`, vel/jerk/bp SNR `≫ 2.0`). | **`sam2_tiny_512` + `GroundingDINO-tiny` (LOCKED)** | Locked by Gate 1A `PASS` + user Gate 1B sign-off. |
| **OD-2** | **`JIGSAWS` Exact Protocol** | All 103/103 `capture1.avi` trials + 76D dVRK `.txt` + `meta_file_*.txt` verified (`Knot_Tying: 36`, `Needle_Passing: 28`, `Suturing: 39`, surgeons `B–I`). Both `grs_total_6` & `grs_total_5` reported in Gate 1B. | `capture1` 8-fold pooled LOUO across all 6 GRS subscores + both sums (`grs_total_6`, `grs_total_5`). | Lock during `[VERIFY]` check of `SurgMotion` repo/paper when drafting paper tables. |
| **OD-3** | **Gate 1B Minimum $\Delta\rho$** | Configured in `scripts/gate1b/run_gate1b_kaggle.py --min-delta-rho 0.03`. | Pooled 8-fold LOUO **$\Delta\rho \ge +0.03$** (with 1,000-resample cluster bootstrap 95% CI $> 0$) over Pass-1 `SurgMotion`-only MIL. | Confirm/adjust after reviewing **Step 1A (`audit_train`)** variance. |
| **OD-4** | **`AIxSuture` Compute Tier** | Measured live in Gate 1A: **`sam2_tiny_512` = `12.89 FPS/GPU` $\rightarrow$ `15.45 h` on `GPU T4 x2`** for all 314 full videos (fits in 2 chained 10–11 h Commits with hourly `rclone` backups!). | **2 chained Kaggle `GPU T4 x2` Commits + `rclone`** (`gdrive`). | Confirm if **Gate 1B** selects Branch 5A or 5B (skipped completely under 5C!). |
| **OD-5** | **External Error / Gesture Source** | Confirmed `AIxSuture` has zero frame-level timestamps; `JIGSAWS` ships frame-level surgical gesture transcripts + 76D dVRK spikes. | **`JIGSAWS` gesture boundaries & dVRK jerk/force spikes** (primary, already mounted) + optional public `SAR-RARP50` clips. | Lock before **Step 4 (Gate 1B)** faithfulness evaluation. |
| **OD-6** | **Secondary Citation Audit** | `SurgMotion`, `Surg-Pico` (`arXiv:2611.38649`), and `OSS Challenge 2024–2025` (*MedIA* 2026) metrics verified. | Primary-PDF check of remaining secondary citations (`SurgSkill-Bench`, `SurgFusion-Net`, `GES-Net`, `CoRe-DA`). | Complete via literature verification pass before drafting paper tables. |
