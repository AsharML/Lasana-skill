# Master Research Plan v6: Physically Grounded Surgical Skill Assessment via Sequential Motion-Concept Bottlenecks and Mask-Gated Video Foundation Models

## 1. Research Objective & Literature Foundation

Automated Surgical Skill Assessment (SSA) aims to predict per-criterion Objective Structured Assessment of Technical Skill (OSATS) and Global Rating Scale (GRS) scores directly from surgical video without manual grading or proprietary robotic telemetry. While frozen video-native foundation models such as `SurgMotion-vitl` achieve strong global score correlation on bench-top surgery, they remain opaque black boxes that cannot attribute point deductions to verifiable physical behaviors, operate at coarse 1-second / $14 \times 14$ patch resolution, and include `JIGSAWS` and `AIxSuture` in their self-supervised pretraining table. Conversely, standalone tool-tracking pipelines pay a documented accuracy tax against deep video models and break under open-surgery hand occlusion or 2D centroid jitter. This study introduces a standalone, audit-hardened architecture that combines **noise-verified, smoothed 2D tool motion concepts** with **dilated peritool-ring token pooling** over frozen `SurgMotion-vitl` embeddings via **two-stage sequential concept-then-residual fitting** and **softmax-normalized sliding-window Multiple Instance Learning (MIL)**. Primary evaluation is anchored on 3-rater `AIxSuture` (**participant-disjoint 4-fold nested CV**, plus optional official 70/15/15 test split), paired with **`LASANA` (official held-out test split)** as a co-primary uncontaminated benchmark, and **`JIGSAWS` (8-fold pooled LOUO + within-trial 76D dVRK kinematic oracle)** for unseen-surgeon and physical-fidelity verification.

### Table 1: Closest Prior Literature & Empirical Takeaways

| Prior Work `[VERIFY]` | Core Method | Datasets & Headline Metrics | Documented Failure / Gap | Direct Impact on Our Design |
| :--- | :--- | :--- | :--- | :--- |
| **`SurgMotion`** (v1 *UniSurg* / v2 *SurgMotion*, arXiv:2602.05638) | Frozen 304M V-JEPA video ViT pretrained on 3,658h (`SurgMotion-15M`) + attentive probes | `JIGSAWS`: $0.770$ Spearman $\rho$, $2.649$ MAE on global score; **zero downstream evaluation on `AIxSuture`** | 1-second temporal granularity; coarse $2 \times 16 \times 16$ patch tokens ($14 \times 14$ grid); Table 1 lists `JIGSAWS`/`AIxSuture` in SSL pretraining; no OSATS sub-domains or error timestamps | Serves as our frozen visual backbone and primary pixel-only baseline; internal ablations share the same backbone (canceling SSL overlap), while `LASANA` provides a 100% uncontaminated co-primary testbed |
| **`Surg-Pico`** (arXiv:2611.38649v1, Nov 2026) | Partial-label MIL (`PiCO+`) releasing clips from noisy video-level labels | `JIGSAWS`: $0.69$ LOSO $\rightarrow$ $0.37$ **LOUO** (`Surg-Pico`'s own collapse); `AIxSuture`: $0.77$ **mean OSATS** $\rho$ ($81\%$ of $0.95$ 3-rater attenuation ceiling) & $0.80$ **GRS** $\rho$ ($83\%$ of $\sim 0.96$ ceiling) | Opaque visual latents; worst performance on *Respect for Tissue* ($-0.12$ vs. best); suture count alone correlates at $\rho = 0.85$ with `AIxSuture` GRS | Anchors `AIxSuture` participant-disjoint 4-fold CV (and optional official 70/15/15 split); mandates reporting against the 3-rater mean attenuation ceiling ($\sqrt{\text{ICC}_3}$) and adding a suture-count/throughput control |
| **`AIxSuture` Original** (*IJCARS* 2024) | 3-class GRS classification (I3D / Video Swin Tiny on 5 FPS resized video; no feature extraction) | `AIxSuture` (314 static overhead GoPro videos, 157 students pre/post, 3 raters): up to $75\%$ Acc / $72\%$ F1 on 3-class GRS (70/15/15 split) | No per-criterion OSATS regression baselines; no pre-packaged trajectories/masks or frame-level error timestamps; Rater A scored systematically lower than Rater B | Confirms zero camera-motion compensation needed on `AIxSuture`, locks participant-disjoint CV + paired pre/post gain check, and moves OD-5 error localization off `AIxSuture` |
| **`OSS Challenge 2024–2025`** (*MedIA* 2026) `[VERIFY]` | Benchmarked deep video models vs. standalone tool/hand tracking descriptors | `AIxSuture`: Deep video models beat standalone tracking overall; best explicit descriptor team hit $0.62$ F1 vs. $0.55$ MICCAI '24 winner | Pure tracking pays an accuracy tax; severe hand occlusion ($24\text{--}26\%$ keypoints hidden, $18\text{--}21\%$ out-of-frame) | Never deploy tracking alone—always fuse physical concepts with a frozen visual residual, and run Gate 1A tracking checks on `AIxSuture` clips alongside `JIGSAWS` |
| **`Surgical-Skill-JIGSAWS`** | Handcrafted kinematic XGBoost vs. black-box 2-layer LSTM | `JIGSAWS`: XGBoost $0.83$ Macro-F1 vs. LSTM $0.89$ Macro-F1 | Standalone kinematics trail deep models by $\sim 6\%$ F1; requires $\ge 15\text{--}30\text{ FPS}$ to avoid aliasing | Extracts tracking at $15\text{--}30\text{ FPS}$ and explicitly includes **mean jerk** ($-0.12$ F1 ablation) and $3\text{--}6\text{ Hz}$ **bandpower** ($-0.06$ F1 ablation) |
| **`ReCAP`** (arXiv:2407.05180) | Recursive cross-attention producing 2.5s interim OSATS pseudo-labels | `JIGSAWS`: $0.85$ LOSO GRS $\rho$; $77\%$ senior-surgeon agreement on 2.5s segments | Required proprietary 76D dVRK robot telemetry | Recovers video-only timestamped attribution without robot API logs, using JIGSAWS 76D dVRK strictly as an external within-trial oracle |
| **`SurgSkill-Bench`** `[VERIFY]` | 214 simulation clips + 6D OSATS + expert free-text comments | Key-frame selection raised video AUROC ($0.55\text{--}0.57 \rightarrow 0.85\text{--}0.86$) | Explicitly proved qualitative attention heatmaps cannot be treated as causal clinical explanations | Eliminates Grad-CAM claims; mandates non-circular external faithfulness (within-trial dVRK oracle + error/gesture timestamp alignment) |
| **`ZEAL`** (2024), **`SurgFusion-Net`** (2026) `[VERIFY]`, **`GES-Net`** (MICCAI 2026) `[VERIFY]`, **`CoRe-DA`** (MICCAI 2026) `[VERIFY]` | Zero-shot SAM + video fusion (`ZEAL`), multimodal fusion, gesture/error modeling, and cross-domain UDA | `CoRe-DA`: $0.41\text{--}0.46$ UDA SCC; 2024 *Surg. Endosc.* in-vivo RARP study: $0.37$ OSATS SCC | Naive feature concatenation is non-novel; cross-domain transfer remains weak without background suppression | Elevates novelty via dilated peritool-ring token pooling + two-stage sequential concept bottleneck (preventing residual takeover) |

## 2. Problems, Open Concerns & Recommended Solutions

### Table 2: Technical, Statistical & Clinical Concerns Mapped to Solutions

| Category | Specific Problem / Concern | Why It Invalidates Standard Pipelines | Recommended Solution Locked in v6 | Verification Metric |
| :--- | :--- | :--- | :--- | :--- |
| **Backbone Viability & SSL Overlap** | Frozen `SurgMotion-vitl` may underperform on unseen domains, and `JIGSAWS`/`AIxSuture` appear in `SurgMotion-15M` Table 1 | Building tracking on a weak visual backbone wastes weeks of GPU quota; SSL overlap confounds external OOD claims | Make **Gate 0 a hard Go/No-Go gate** on `AIxSuture` and uncontaminated **`LASANA`** (co-primary); primary test compares two arms sharing the exact same frozen backbone | Gate 0 beats `duration_s`-only (and is competitive on `LASANA`) |
| **Sampling Contradiction** | Sampling 16 frames @ $1\text{ FPS}$ spans $16\text{ s}$, not $3\text{--}5\text{ s}$ | Temporal mismatch degrades frozen `SurgMotion` features and inflates extraction compute $4\times$ | Lock **`16 s` windows @ `1 FPS` (8 s stride) at `224×224`** ($14 \times 14$ grid), matching pretraining scale; let the $15\text{--}30\text{ FPS}$ tracking stream handle fine sub-second motion | Extraction time $\sim 2\text{ h}$ on `AIxSuture`, $\sim 1\text{--}2\text{ h}$ on `LASANA` |
| **Label Noise, Rater Offset & Splits** | Single-rater `JIGSAWS` noise ($n=103$, 8 surgeons); participant leakage & systematic Rater A < Rater B offset on `AIxSuture` | Pre/post recordings of the same student leak identity under random CV; missing rater entries with systematic offset skew raw averages | Lock **`AIxSuture` participant-disjoint 4-fold nested CV** (+ optional 70/15/15 split & paired pre/post gain check), **`LASANA` official test split**, and **`JIGSAWS` 8-fold pooled LOUO**; audit 3-rater completeness and report both consistency & absolute-agreement $\sqrt{\text{ICC}_3}$ ceilings | Pooled Spearman $\rho$, MAE, CCC vs. $\sqrt{\text{ICC}_3}$ ceiling + within-student $\Delta\hat{y}$ recovery |
| **Stage-2 Overfitting** | A $\sim 0.6\text{M}$-parameter 8-head MIL overfits severely on $\sim 235$ training bags per fold | Produces train $\rho \approx 0.99$ and test $\rho \approx 0.03\text{--}0.25$; early stopping on $\sim 50$ inner-val videos stops at epochs 2–3 | Shrink Stage-2 to a **shared projection ($d \le 64$) + linear/gated attention-MIL + single linear output layer per rubric** ($\sim 10\text{k--}30\text{k}$ params), run **3 seeds**, and **fix epoch count via inner CV** | Tight train–val gap across 3 seeds |
| **Sequential Fit & Order Bias** | In-sample residuals leak into Stage 2; Physics-First assigns all shared variance to physics; path length/pause track duration | In-sample residuals are artificially small; single-order $R^2_{\text{phys}}$ overstates attribution; duration/throughput gets credited as "physics" | Train Stage 2 strictly on **inner-fold out-of-fold (OOF) residuals**; report **both fitting orders** (*Physics-First* & *Visual-First*) to bracket shared variance; fit `duration_s` (`JIGSAWS`/`LASANA`) and Zenodo suture count (`AIxSuture`, if present) as Stage-0 controls | Bracketed $[R^2_{\text{min}}, R^2_{\text{max}}]$ & gain strictly above Stage-0 controls |
| **Duration Confounding** | Trial length (`duration_s`) leaking into MIL window sums | Unnormalized sums over $T$ sliding windows scale linearly with video duration | Enforce **softmax-normalized attention weights** ($\sum_{t=1}^{T} a_{r,t} = 1$) + mandatory `duration_s`-only (and suture-count) controls | Residual $|\rho(\hat{e}^{\text{vis}}, \text{duration\_s})| \approx 0$ |
| **Signal Noise & Camera Motion** | 2D mask-centroid jitter corrupting 3rd-derivative jerk & $3\text{--}6\text{ Hz}$ power; endoscope panning on `LASANA` | Differentiating noisy 2D centroids 3 times amplifies $1\text{--}2\text{ px}$ edge jitter into fake jerk; moving cameras inject artificial velocity | Savitzky-Golay / low-pass filtering prior to differentiation; mandatory **stationary-tool noise-floor test** in dual-domain Gate 1A (`JIGSAWS` + `AIxSuture`); **drop camera compensation on static GoPro `AIxSuture`**, keep relative/homography coordinates strictly on `LASANA` | Active-to-stationary SNR in Gate 1A; within-trial dVRK correlation |
| **Circular Faithfulness & Stats** | AOPC on additive models is circular; `AIxSuture` has no frame-level timestamps; video-level bootstrap ignores participant clustering | Inflates significance and makes `AIxSuture` unusable for error-timestamp ground truth | Decouple roles: `AIxSuture` tests multi-rater OSATS, pre/post gain, and $R^2$ split; **`JIGSAWS` / `SAR-RARP50`** test external temporal faithfulness (within-trial dVRK + error/gesture timestamps). **Cluster-bootstrap by participant** (1,000 resamples); lock **ONE primary test** + Holm-Bonferroni; log attention entropy instead of blind $\lambda_{\text{ent}}$ | Participant-clustered 95% CI ($p < 0.05$) & external alignment |
| **Compute & Two-Pass Coupling** | Base `AIxSuture` ships raw videos only ($2.83\text{M}$ frames $\rightarrow \sim 20\text{--}25\text{ h}$ @ $15\text{ FPS}$ on T4 $\approx 1$ week of Kaggle's 30h quota); caching full $3\text{ MB/window}$ token maps is impossible | Changing the tracker forces re-extraction; 1–2 Commits is unrealistic | Split extraction into **Pass 1 (Global Pooling, $\sim 2\text{--}4\text{ h}$)** for Gate 0 and **Pass 2 (Peritool-Ring Pooling)** *only after* the tracker is locked; schedule `AIxSuture` across weeks (4–5 chained T4 Commits or Colab L4) | Real T4 FPS & tracking survival ($\ge 80\%$) on both domains in Gate 1A |

## 3. System Architecture (Exact Specification & Tensor Flow)

### Module 3.1: Video Ingestion & Synchronized Dual-Rate Sampling

* **Input:** Raw video file $V_i$ of duration $L_i$ seconds (decoded on the fly via `decord`/`cv2` from read-only `/kaggle/input/`, zero PNG disk writes).
* **Operation (Frozen / Deterministic):**
  1. **High-Rate Tracking Stream:** Sample frames at $f_{\text{trk}} \in \{15, 30\}\text{ Hz}$ yielding $F_{\text{trk}} \in \mathbb{R}^{N_i \times H \times W \times 3}$, where $N_i = \lfloor L_i \cdot f_{\text{trk}} \rfloor$.
  2. **Sliding-Window Video Stream (`16 s @ 1 FPS / 224×224`):** Partition $V_i$ into $T_i$ overlapping **16-second windows** (8-second stride; matching `SurgMotion-vitl` pretraining scale and cutting extraction compute $4\times$). For each window $t \in \{1, \dots, T_i\}$, sample 16 frames uniformly at $1\text{ FPS}$ and resize/crop to $224 \times 224$, yielding $X_t \in \mathbb{R}^{16 \times 3 \times 224 \times 224}$.
* **Output:** Synchronized frame timestamps $\tau_{\text{trk}} \in \mathbb{R}^{N_i}$ and window clips $\{X_t\}_{t=1}^{T_i}$ with exact start/end boundaries $[t_{\text{start}}, t_{\text{end}}]$.

### Module 3.2: Tool Mask / Trajectory Extraction & Signal Denoising

* **Input:** $F_{\text{trk}} \in \mathbb{R}^{N_i \times H \times W \times 3}$ (abstracted cleanly over the Open Decision 1 tracker/prompter).
* **Operation (Frozen / Deterministic Signal Processing):**
  1. **Mask / Box Tracking:** Extract per-frame binary tool masks $M_n \in \{0,1\}^{E \times H \times W}$ (for $E$ tracked entities) and normalized centroids $p_{e,n} = (x_{e,n}, y_{e,n}) \in [0,1]^2$.
  2. **Camera-Motion Handling (`LASANA` Only):** `AIxSuture` (static overhead GoPro Hero 5) and `JIGSAWS` (static stereo rig) require **zero** camera-motion stabilization. Strictly on moving-endoscope `LASANA`, transform raw centroids into relative tool-to-tool displacement $\Delta p_n = p_{1,n} - p_{2,n}$ and tool-to-target coordinates (or homography-compensated coordinates).
  3. **Savitzky-Golay Denoising & Noise-Floor Gating:** Interpolate short occlusion gaps ($\le 0.5\text{ s}$) and apply a Savitzky-Golay low-pass filter (polynomial order 3, window $\approx 0.5\text{ s}$) to $p_{e,n}$ *before* computing numerical derivatives: velocity $v_{e,n} = \dot{p}_{e,n}$, acceleration $a_{e,n} = \ddot{p}_{e,n}$, and jerk $j_{e,n} = \dddot{p}_{e,n}$. High-order jerk and $3\text{--}6\text{ Hz}$ Welch bandpower are admitted *only* if they pass the Gate 1A stationary-tool noise-floor test.
  4. **Named Physical Concept Vector ($K$ Concepts):** Compute per-window $c_t \in \mathbb{R}^K$ and trial-level $c \in \mathbb{R}^K$ biomarkers: path economy (normalized path length), smoothed velocity (mean/std), smoothed mean jerk, $3\text{--}6\text{ Hz}$ bandpower, idle/pause ratio ($\|v_{e,n}\| < \epsilon$), bimanual spread & speed correlation, mask orientation angle (PCA principal axis), and normalized mask area.
* **Output:** Downsampled spatial masks $\tilde{M}_t \in \{0,1\}^{8 \times 14 \times 14}$ (aligned to `SurgMotion-vitl` temporal tubelets) and physical concept vectors $c_t \in \mathbb{R}^K$, $c \in \mathbb{R}^K$.

### Module 3.3: Frozen `SurgMotion-vitl` Backbone & Two-Pass Token Pooling

* **Input:** Window clip $X_t \in \mathbb{R}^{16 \times 3 \times 224 \times 224}$ and (in Pass 2) aligned tool masks $\tilde{M}_t \in \{0,1\}^{8 \times 14 \times 14}$.
* **Operation (Frozen Backbone — Zero Gradient):**
  1. **Patch Tokenization:** Pass $X_t$ through frozen `SurgMotion-vitl` (V-JEPA ViT-L, $D = 1024$, tubelet size $2 \times 16 \times 16$) to extract dense spatiotemporal patch tokens $U_t \in \mathbb{R}^{T' \times 14 \times 14 \times D}$ where $T' = 8$.
  2. **Pass 1 (Global Pooling — Used for Gate 0):** Compute $z^{\text{glob}}_t = \frac{1}{T' \cdot 196}\sum_{u} U_{t,u} \in \mathbb{R}^D$ without any tracker dependency.
  3. **Pass 2 (Dilated Peritool-Ring Pooling — Run Only After Tracker Is Locked):** Apply morphological dilation (radius $r_{\text{dil}} \in \{1, 2\}$ grid cells) to $\tilde{M}_t$ to form the **peritool interaction ring** mask $R_t \in \{0,1\}^{8 \times 14 \times 14}$ and pool on the fly during extraction (never caching raw $3\text{ MB}$ token maps):
     $$z^{\text{ring}}_t = \frac{\sum_{u} R_{t,u}\, U_{t,u}}{\sum_{u} R_{t,u} + \varepsilon} \in \mathbb{R}^D$$
     Form the background-suppressed window representation $z_t = [z^{\text{ring}}_t \,\|\, (z^{\text{ring}}_t - z^{\text{glob}}_t)] \in \mathbb{R}^{2D}$.
* **Output:** Cached `float16` window sequence $Z_i = [z_1, \dots, z_{T_i}] \in \mathbb{R}^{T_i \times D}$ (Pass 1) or $\mathbb{R}^{T_i \times 2D}$ (Pass 2) per trial.

### Module 3.4: Two-Stage Sequential Rubric-Disentangled Concept Bottleneck + Compact Softmax-MIL Head

* **Input:** Inside-fold z-scored physical concepts $\tilde{c}_i \in \mathbb{R}^K$, Stage-0 confound controls (`duration_s` / suture count), and frozen visual window sequence $Z_i$.
* **Operation (Trainable in Strictly Separated Stages):**
  1. **Stage 1 — Physical Concept Bottleneck (Fit & Freeze First):** For each rubric $r \in \{1, \dots, R\}$, predict $\hat{y}^{\text{phys}}_{i,r} = \sum_{k \in \mathcal{C}_r} w_{r,k}\, \tilde{c}_{i,k} + b_r$. Generate **inner-fold out-of-fold (OOF) predictions** $\hat{y}^{\text{phys,OOF}}_{i,r}$ inside the training fold so Stage 2 never trains on artificially small in-sample residuals. Freeze $\{w_{r,k}, b_r\}$ permanently after Stage 1.
  2. **Stage 2 — Compact Visual Residual Softmax-MIL Head ($\sim 10\text{k--}30\text{k}$ Params):** Define the OOF target residual $e^{\text{OOF}}_{i,r} = y_{i,r} - \hat{y}^{\text{phys,OOF}}_{i,r}$. Project $z_{i,t}$ through a **shared** linear bottleneck $h_{i,t} = \text{LayerNorm}(\text{Dropout}(W_{\text{proj}} z_{i,t})) \in \mathbb{R}^{d}$ ($d \le 64$). Compute attention weights and per-rubric linear residual outputs:
     $$\hat{e}^{\text{vis}}_{i,r} = \sum_{t=1}^{T_i} a_{r,t}\, (v_r^\top h_{i,t} + \beta_r), \qquad a_{r,t} = \frac{\exp(q_r^\top h_{i,t})}{\sum_{j=1}^{T_i} \exp(q_r^\top h_{i,j})}$$
  3. **Final Additive Prediction & Bidirectional Order Check:**
     $$\hat{y}_{i,r} = \underbrace{\hat{y}^{\text{phys}}_{i,r}}_{\text{Stage 1 (Frozen)}} + \underbrace{\hat{e}^{\text{vis}}_{i,r}}_{\text{Stage 2 (Trainable)}}$$
     Also run the reverse *Visual-First* order to report both variance bounds ($[R^2_{\text{phys,min}}, R^2_{\text{phys,max}}]$).
* **Output:** Per-criterion predictions $\hat{y}_{i,r}$, bracketed variance attribution, and timestamped window contributions $a_{r,t}(v_r^\top h_{i,t} + \beta_r)$.

### End-to-End Architecture Diagram

```
RAW VIDEO V_i (Duration L_i) [Decoded on-the-fly from /kaggle/input/]
   │
   ├──► [15-30 FPS Stream: (N_i, H, W, 3)]
   │        │
   │        ▼
   │    [Module 3.2: Tool Tracker (FROZEN / OD-1) + Savitzky-Golay Denoising]
   │        │  (Static camera on AIxSuture/JIGSAWS; relative/homography on LASANA)
   │        ├──► Physical Concepts c_i (K,) ──► [STAGE 1: Regularized Ridge/ElasticNet]
   │        │                                      │  Fit & Freeze + Inner-Fold OOF
   │        │                                      ▼
   │        │                                  y_hat^phys_r  (OOF Residuals e^OOF_r)
   │        │                                      │
   │        └──► Dilated Peritool Mask R_t (8,14,14)│
   │                                                │
   └──► [Sliding 16s @ 1 FPS Windows: T_i x (16, 3, 224, 224), 8s stride]
            │                                       │
            ▼                                       │
        [Module 3.3: SurgMotion-vitl (FROZEN)]      │
            │  Pass 1: Global (T_i, 1024)           │
            │  Pass 2: Peritool-Ring (T_i, 2048)    │
            ▼                                       │
        [STAGE 2: Shared d<=64 Proj + Linear Attn-MIL] ◄── Loss: SmoothL1(e_hat^vis_r, e^OOF_r)
            │  Attn a_{r,t} (sum_t = 1)                    Optimizer: AdamW (3 seeds, fixed epochs)
            ▼                                              (Stage 1 Grad = 0)
        e_hat^vis_r
            │
            ▼
        FINAL SCORE: y_hat_r = y_hat^phys_r + e_hat^vis_r  +  Timestamped Timeline
```

## 4. Training Schedule, Optimization & Cross-Validation Protocol

### Streamlined Evaluation Splits & Leak-Free Nesting

* **Primary Multi-Rater Benchmark (`AIxSuture`):** Strict **participant-disjoint 4-fold nested CV** (every one of the 157 students tested unseen; pre- and post-training recordings grouped together), plus optional reporting on the **official 70/15/15 `AIxSuture` test split** (including a free 3-class thresholded check) and a **paired pre-vs-post within-student skill gain** ($\Delta\hat{y} = \hat{y}_{\text{post}} - \hat{y}_{\text{pre}}$) check.
* **Co-Primary Clean Benchmark (`LASANA`):** **Official held-out test split** (zero SSL pretraining overlap; frozen features with heads retrained strictly on train/val, evaluated once on test).
* **Secondary Unseen-Surgeon & Oracle Benchmark (`JIGSAWS`):** Strict **8-fold pooled LOUO** across the exact 6 GRS criteria (*Respect for Tissue*, *Suture/Needle Handling*, *Time and Motion*, *Flow of Operation*, *Overall Performance*, *Quality of Final Product*), paired with the within-trial 76D dVRK time-series oracle and external gesture/error timestamp alignment.
* **Leakage & Rater-Offset Prevention:** All feature z-scoring, Ridge regularization ($\lambda$), OOF residual cross-fitting, rater-offset adjustment (if any `AIxSuture` video lacks 3-rater completeness), and Stage-2 epoch-count selection are performed **strictly inside each outer training fold**.

### Stage-1 Training (Physical Concept Bottleneck — Fit, OOF Cross-Fit & Freeze)

* **Model Family:** L2 Ridge or ElasticNet (`RidgeCV` / `ElasticNetCV`) per rubric $r$ over noise-verified physical concepts $\tilde{c}_i \in \mathbb{R}^K$, with $\lambda_2 \in \{10^{-3}, \dots, 10^3\}$ selected via inner CV.
* **OOF Residual Generation & Freezing:** Inside each outer training fold, compute inner-CV out-of-fold predictions $\hat{y}^{\text{phys,OOF}}_{i,r}$ to form unbiased Stage-2 targets $e^{\text{OOF}}_{i,r} = y_{i,r} - \hat{y}^{\text{phys,OOF}}_{i,r}$. Fit the final Stage-1 weights on the full outer training fold and **freeze permanently**.

### Stage-2 Training (Compact Visual Residual Softmax-MIL Head)

* **Architecture Size:** Shared projection ($2048 \rightarrow d \le 64$, or $1024 \rightarrow d \le 64$ in Pass 1) + per-rubric linear attention vector $q_r \in \mathbb{R}^d$ and output head $v_r \in \mathbb{R}^d$ ($\sim 10\text{k--}30\text{k}$ trainable parameters total).
* **Loss Function:**
  $$\mathcal{L}_{\text{Stage2}} = \frac{1}{R} \sum_{r=1}^{R} \left[ \mathcal{L}_{\text{SmoothL1}}(\hat{e}^{\text{vis}}_{i,r}, e^{\text{OOF}}_{i,r}; \beta=0.5) + \lambda_{\text{rank}}\, \mathcal{L}_{\text{PairwiseRank}}(\hat{y}_{i,r}, y_{i,r}) \right]$$
  *(No blind entropy regularizer—log attention entropy $H(a_r)$ as a diagnostic and only introduce $\lambda_{\text{ent}}$ if attention collapses.)*
* **Optimization & Epoch Policy:** `AdamW` ($\text{lr} = 3 \times 10^{-4}$, cosine annealing to $10^{-6}$, weight decay $10^{-2}$, dropout $0.3$, gradient clipping $1.0$, batch size $B = 16$). Run **3 random seeds** per fold. **Fix the epoch count via inner CV** (retrain on full outer train fold for that exact epoch count) rather than noisy early stopping on $\sim 50$ inner-val videos.

### Table 3: Complete Training & Compute Schedule (Weekly Kaggle Quota Aware)

| Phase / Stage | Dataset & Split | Trainable Params | Loss & Optimizer | LR / Reg / Epochs | Expected Runtime (T4 / L4) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Pass-1 Extraction (`SurgMotion` Global, `16s @ 1 FPS`)** | `AIxSuture` (314) + `LASANA` + `JIGSAWS` (103) | 0 (Frozen ViT-L) | N/A (Forward pass) | `float16` global window cache | `AIxSuture`: $\sim 2\text{ h}$; `LASANA`: $\sim 1\text{--}2\text{ h}$; `JIGSAWS`: $\sim 0.5\text{ h}$ T4 |
| **Pass-2 Extraction (Tracking @ 15 FPS + Peritool Ring)** | `JIGSAWS` (103) + `AIxSuture` (314) + `LASANA` | 0 (Frozen Tracker + ViT-L) | N/A (On-the-fly ring pool) | Automated Frame-0 + sparse re-prompt | `JIGSAWS`: $\sim 4\text{--}5\text{ h}$ T4; `AIxSuture`: $\sim 20\text{--}25\text{ h}$ T4 (4–5 Commits / ~1 wk quota) or $\sim 8\text{--}12\text{ h}$ L4 |
| **Stage 1 (Concept Bottleneck + OOF)** | `AIxSuture` (4-fold), `LASANA` (official), `JIGSAWS` (8-fold LOUO) | $R \times (K + 1)$ ($\sim 100\text{--}200$) | Ridge / ElasticNet MSE | $\lambda \in [10^{-3}, 10^3]$ via inner CV | $< 1\text{ min}$ CPU |
| **Stage 2 (Compact Softmax-MIL Residual)** | `AIxSuture`, `LASANA`, `JIGSAWS` | $\sim 10\text{k--}30\text{k}$ ($d \le 64$ shared proj) | Smooth L1 + Rank (`AdamW`) | $\text{lr}=3\times 10^{-4}$, WD $10^{-2}$, 3 seeds, inner-CV fixed epochs | $\sim 5\text{--}10\text{ min}$ T4 per dataset |
| **Participant-Clustered Bootstrap & Oracle** | All folds + 76D dVRK logs + Error timestamps | 0 (Inference / Stats) | 1,000-resample participant-clustered bootstrap + Holm-Bonferroni | $p < 0.05$ (1 primary test) | $\sim 10\text{ min}$ CPU |

## 5. Architecture $\leftrightarrow$ Training $\leftrightarrow$ Expected Outcomes Alignment Matrix

### Table 4: 1-to-1 Architectural, Training, Outcome & Falsification Lock

| Architectural Component | How It Is Trained (Stage & Loss) | Expected Quantitative Outcome | Proving Ablation Comparison | Falsification Condition & Fallback |
| :--- | :--- | :--- | :--- | :--- |
| **Module 3.1/3.3a: `16s @ 1 FPS` Global `SurgMotion` MIL (Gate 0)** | Frozen ViT-L (`224 px`) + compact $d \le 64$ Softmax-MIL (`AdamW`, 3 seeds) | Beats `duration_s`-only on `AIxSuture` and `LASANA` (recovering signal over short-clip probes); sets clean baseline against `Surg-Pico`'s $0.77$ OSATS / $0.80$ GRS on `AIxSuture` | `16s @ 1 FPS` MIL vs. `duration_s`-only & suture-count control | **Hard Gate 0 Fail:** If frozen `SurgMotion` fails to beat `duration_s`-only on `AIxSuture`/`LASANA`, swap video backbone (e.g., MAE-style surgical encoder or fine-tuned compact video backbone) before touching tracking |
| **Module 3.2: Smoothed 15–30 FPS Kinematics & Noise-Floor Gate** | Deterministic Savitzky-Golay filter + dual-domain Gate 1A SNR check; fed into Stage 1 RidgeCV | Gate 1A active/stationary SNR $\gg 1$ on both `JIGSAWS` & `AIxSuture`; Gate 1B median within-trial 2D-vs-3D dVRK $\rho > 0.30$ ($p < 0.01$) across 103 `JIGSAWS` trials `[uncertain on exact upper bound]` | Raw vs. Savitzky-Golay smoothed; $1\text{ FPS}$ vs. $5\text{ FPS}$ vs. $15\text{ FPS}$ | If stationary jitter overlaps active motion in Gate 1A, drop 3rd-derivative jerk/$3\text{--}6\text{ Hz}$ power and retain velocity/path/pause/area only |
| **Module 3.3b: Dilated Peritool-Ring Token Pooling (Pass 2)** | Frozen `SurgMotion-vitl` tokens pooled via dilated $14 \times 14$ mask $R_t$ during Pass-2 extraction; fed into Stage 2 `AdamW` | Improves unseen-surgeon (`JIGSAWS` 8-fold LOUO vs. `Surg-Pico`'s $0.37$) and uncontaminated `LASANA` transfer by suppressing background confounders | Dilated peritool-ring pooling vs. interior-tool-only vs. Pass-1 global pooling | If peritool-ring fails to beat Pass-1 global pooling on `AIxSuture`/`LASANA`, keep Pass-1 global tokens to simplify extraction |
| **Module 3.4a: Stage-1 Physical Concept Bottleneck (Frozen + OOF)** | Fit & freeze Ridge/ElasticNet FIRST (MSE + L2/L1); generate inner-fold OOF residuals | Positive variance share ($R^2_{\text{phys}}$ reported under both Physics-First and Visual-First orders) strictly above Stage-0 `duration_s` / suture-count controls; positive paired pre/post $\Delta\hat{y}$ on `AIxSuture` | Stage-1 Concepts vs. Stage-0 `duration_s` / suture-count controls | If Stage-1 fails Gate 1B (below pre-registered $\Delta\rho$ on `JIGSAWS` 8-fold LOUO), **kill tool tracking** and execute Path B |
| **Module 3.4b: Stage-2 Compact Visual Residual Softmax-MIL** | `AdamW` Smooth L1 (+ Rank) on OOF residuals $e^{\text{OOF}}_{i,r}$ (3 seeds, fixed inner-CV epochs, Stage 1 frozen) | **ONE Primary Test:** Beats `SurgMotion`-only Softmax MIL on `AIxSuture` mean OSATS $\rho$ (participant-clustered bootstrap $p < 0.05$, approaching/exceeding $0.77$ OSATS vs. $0.95$ $\sqrt{\text{ICC}_3}$ ceiling); $|\rho(\hat{e}^{\text{vis}}, \text{duration\_s})| \approx 0$ | Full Sequential Model vs. `SurgMotion`-only Softmax MIL (primary); Sequential vs. Joint concatenation (secondary, Holm-Bonferroni) | If sequential fusion fails to beat `SurgMotion`-only MIL, inspect variance bounds and report honest negative fusion result |
| **External Non-Circular Faithfulness** | Zero extra training; evaluated post-hoc on Stage-1 concepts & Stage-2 window scores | Significant within-trial dVRK correlation (`JIGSAWS`) + above-chance overlap between top penalty windows and independent external error/gesture timestamps (`JIGSAWS` / `SAR-RARP50`) | Top-flagged MIL windows vs. random & uniform window baselines | If temporal alignment is at chance, audit logged attention entropy $H(a_r)$ before claiming localization |

## 6. Recommended Gate Order (Gate 0 First $\rightarrow$ Phase 0 $\rightarrow$ Dual-Domain Gate 1A $\rightarrow$ Gate 1B $\rightarrow$ Path A / Path B)

### Step 1 — Gate 0 (Hard Go/No-Go Backbone Gate: `AIxSuture` & `LASANA` First)

* **Inputs:** `AIxSuture` (314 videos) and `LASANA` (official split) mounted in `/kaggle/input/`; frozen `SurgMotion-vitl` (`16 s @ 1 FPS / 224 px`, Pass-1 global pooling). Run whichever dataset is already staged on Kaggle first.
* **Outputs & Storage:** `/kaggle/working/aixsuture_surgmotion_global.tar` (`< 300 MB`), `/kaggle/working/lasana_surgmotion_global.npz` (`< 100 MB`), `gate0_results.json`.
* **Metrics:** Participant-disjoint 4-fold nested CV on `AIxSuture` (8 OSATS criteria, vs. 3-rater consistency & absolute-agreement $\sqrt{\text{ICC}_3}$ ceilings) and official test split on `LASANA` (Spearman $\rho$, MAE, CCC, participant-clustered bootstrap 95% CIs) vs. `duration_s`-only and suture-count controls.
* **Pass/Fail Gate (HARD):** **PASS** if full-coverage `16 s @ 1 FPS` `SurgMotion` MIL beats `duration_s`-only and shows viable visual signal. **FAIL** $\rightarrow$ do **not** proceed to tracking or `SurgMotion` Path B; swap the video backbone (e.g., MAE-style surgical encoder or fine-tuned compact video backbone).
* **Compute Budget:** $\sim 2\text{ h}$ (`AIxSuture`) + $\sim 1\text{--}2\text{ h}$ (`LASANA`) on Kaggle T4 (1 Commit total).

### Step 2 — Phase 0 (`AIxSuture` Excel/Archive Audit & Dual-Domain Tracking Smoke Test)

* **Inputs:** `AIxSuture` Excel spreadsheet & archive directory; 5 `AIxSuture` + 5 `JIGSAWS` frames; OD-1 candidate trackers in `/tmp/`.
* **Outputs & Storage:** 4-point binary audit log (157 student IDs & pre/post pairing, 3-rater completeness / Rater A offset check, Zenodo v1.0 suture-count column presence, and base Zenodo vs. OSS Challenge trajectory check) + T4 `sm_75` smoke-test log (`< 10 MB`).
* **Metrics:** Archive completeness, `sm_75` compatibility, real T4 FPS.
* **Pass/Fail Gate:** Resolves OD-1, OD-2, OD-5, and OD-6 before multi-hour tracking runs.
* **Compute Budget:** $\sim 0.5\text{ h}$ Kaggle T4 + zero-GPU audit.

### Step 3 — Dual-Domain Gate 1A (Tracking Quality & Stationary Noise-Floor Gate)

* **Inputs:** **15–18 `JIGSAWS` trials** AND **15–20 `AIxSuture` clips** (testing open-surgery gloved-hand occlusion directly); winning OD-1 tracker in `/tmp/`.
* **Outputs & Storage:** `/kaggle/working/gate1a_dual_qc.tar` (`< 80 MB`) + `noise_floor_report.json`.
* **Metrics:** Real T4 FPS, tracking survival (%), left/right ID-swap rate, and stationary-tool vs. active-motion SNR (raw vs. Savitzky-Golay smoothed) on **both** domains.
* **Pass/Fail Gate:** **PASS** if survival $\ge 80\%$ and smoothed active motion exceeds stationary noise floor across both domains. **FAIL** $\rightarrow$ swap OD-1 tracker or prune noisy high-order derivatives.
* **Compute Budget:** $\sim 1\text{ h}$ Kaggle T4.

### Step 4 — Gate 1B (Full 103-Trial `JIGSAWS` Predictive & Within-Trial dVRK Oracle Gate)

* **Inputs:** All 103 `JIGSAWS` trials ($\sim 140\text{k}$ frames @ $15\text{ FPS}$), automated Frame-0 prompter (OD-1), 76D dVRK robot logs, Gate 0 `JIGSAWS` cache ($\sim 0.5\text{ h}$).
* **Outputs & Storage:** `/kaggle/working/jigsaws_103_kinematics.tar` (`< 250 MB`) + `gate1b_oracle_and_louo.json`.
* **Metrics:** Median + IQR within-trial timestamp-aligned 2D-vs-3D dVRK correlation; **8-fold pooled LOUO** gain over `SurgMotion`-only MIL & `duration_s`-only on GRS, *Time and Motion*, and *Suture/Needle Handling*.
* **Pass/Fail Gate:** **PASS** if within-trial dVRK correlation is significantly positive and pooled LOUO meets pre-registered **OD-3** $\Delta\rho$ (95% CI $> 0$) $\rightarrow$ **Execute Path A**. **FAIL** $\rightarrow$ **Execute Path B**.
* **Compute Budget:** $\sim 4\text{--}5\text{ h}$ Kaggle T4 (1 Commit).

### Step 5 — Path A (Pass) vs. Path B (Fail-Safe Pivot)

* **Path A (If Gate 1B PASSES):** Run Pass-2 extraction (15 FPS tracking + on-the-fly dilated peritool-ring `SurgMotion` pooling) on all 314 `AIxSuture` videos (scheduled across 1 week of Kaggle T4 quota: 4–5 chained Commits, $\sim 20\text{--}25\text{ h}$, or $\sim 8\text{--}12\text{ h}$ Colab L4) and `LASANA`; train Stage-1 (OOF) & Stage-2 (3 seeds, fixed inner-CV epochs); run ONE pre-registered primary test (`AIxSuture` participant-disjoint 4-fold nested CV, + optional official 70/15/15 split & paired pre/post gain check) + Holm-Bonferroni secondary ablations + `LASANA` official test split + external error/gesture alignment on `JIGSAWS` / `SAR-RARP50` (OD-5).
* **Path B (If Gate 0 PASSED & Gate 1B FAILS):** Kill tool tracking immediately (zero compute spent on $2.83\text{M}$ `AIxSuture` frames). Focus on `SurgMotion-vitl` Softmax MIL + explicit `duration_s`/suture-count residualization + external error/gesture alignment on `AIxSuture`, `LASANA`, and `JIGSAWS` 8-fold LOUO, transparently reporting the Gate 1B falsification.

## 7. Open Decisions Register & Literature `[VERIFY]` Queue

### Open Decisions (Explicitly Unresolved — Do Not Lock Prematurely)

| ID | Open Decision | Viable Options & Trade-Offs | Quick Resolution Check |
| :--- | :--- | :--- | :--- |
| **OD-1** | **Tracking & Prompting Stack** | Base `AIxSuture` ships raw videos only (no trajectories/masks), unless the archive is the separate OSS 2024–2025 Challenge release. Compare: (a) `ReSurgSAM2` (text prompter + CIFS @ $61.2\text{ FPS}$; risk: `mamba_ssm` on `sm_75` & endoscopic $\rightarrow$ GoPro shift); (b) `SurgSAM-2`/`SurgSLOT-SAM2` + few-shot support-frame prompting (3–5 reference frames/dataset, zero extra detector); (c) `SurgSAM-2`/`SurgSLOT-SAM2` + external frame-0 prompter; (d) fast box-only `YOLO + ByteTrack` fallback ($\sim 6\text{--}10\text{ h}$ total, sacrifices pixel masks & peritool-ring pooling). | Phase 0 `AIxSuture` archive check + 15-min T4 smoke test on 5 `JIGSAWS` + 5 `AIxSuture` frames. |
| **OD-2** | **Exact `JIGSAWS` Protocol** | 5 vs. 6 summed subscores; `capture1` vs. stereo `capture1 + capture2` for apples-to-apples `SurgMotion-vitl` comparison. | Inspect `SurgMotion` paper/codebase during `[VERIFY]` pass. |
| **OD-3** | **Gate 1B Minimum $\Delta\rho$** | Pre-registered minimum pooled 8-fold LOUO Spearman gain (e.g., $\Delta\rho \ge +0.03$ or $+0.05$, 95% CI $> 0$) locked *before* running Gate 1B. | Lock immediately after reviewing Gate 0 baseline variance. |
| **OD-4** | **`AIxSuture` Compute Tier** | 4–5 chained Kaggle T4 Commits (@ $15\text{ FPS}$, $\sim 1$ week quota) vs. Colab L4 for $2.83\text{M}$ frames. | Decide after Gate 1A measures real T4 FPS & OD-1 checks archive type. |
| **OD-5** | **External Error / Gesture Source** | `AIxSuture` has video-level labels only (zero frame-level timestamps). Select independent temporal ground truth strictly from `JIGSAWS` gesture/error subsets or public `SAR-RARP50` clips. | Audit available timestamped labels on `JIGSAWS` / `SAR-RARP50` during Phase 0. |
| **OD-6** | **Secondary Citation Audit** | Primary-source verification of remaining `[VERIFY]` 2026 metrics before locking paper baseline tables. | Complete via Deep Research run before Gate 1B. |

### Literature `[VERIFY]` Checklist

* `[VERIFY]` **`SurgMotion`** (arXiv:2602.05638v2): Confirm 5 vs. 6 `JIGSAWS` subscores and `capture1` vs. stereo protocol (SSL Table 1 overlap and zero `AIxSuture` downstream evaluation already verified).
* `[VERIFY]` **`OSS Challenge 2024–2025`** (*MedIA* 2026), **`SurgSkill-Bench`**, **`SurgFusion-Net`**, **`GES-Net`** (MICCAI 2026), and **`CoRe-DA`** (MICCAI 2026): Confirm exact published metrics directly from primary PDFs. *(Note: `Surg-Pico` arXiv:2611.38649v1 metrics, 3-rater $\sqrt{\text{ICC}_3}$ ceilings, and suture-count confound are already verified.)*

## 8. Compute/Storage Constraints & Deferred Future Scope

### Kaggle T4 Storage Hygiene Table

| Tier | Hard Cap | Mandatory Rule |
| :--- | :--- | :--- |
| **`/kaggle/input/`** | **200 GB** (Read-Only) | Mount `AIxSuture` ($\sim 100\text{ GB}$), `JIGSAWS`, and `LASANA` here. Decode on the fly (`decord`/`cv2`)—never save raw PNGs. |
| **`/tmp/`** | $\sim 50\text{--}60+\text{ GB}$ (Ephemeral) | Stage model weights and per-trial `.npz` shards here during extraction. |
| **`/kaggle/working/`** | **20 GB & 500 Files** | Bundle per-trial `.npz` files into **one `.tar` per dataset**; overwrite checkpoints in place (`checkpoint_latest.pt`); push $> 20\text{ GB}$ overflow from `/tmp/` to a private Kaggle Dataset or HF Hub. |

### Deferred Future Scope (Out of Critical Path)

* **In-Vivo Clinical Datasets (`RARP-skill` / `RAH-skill`):** Deferred to a follow-up study pending gated institutional data access, preventing multi-week schedule stalls.
* **Soft-Tissue Tension Point Tracking (`TensionTRAC`):** Deferred to a follow-up study because it requires a heavy dual-backbone extraction pass (`CoTrackerV3` + `DINOv2`) per clip on top of `SurgMotion-vitl` and tool tracking.