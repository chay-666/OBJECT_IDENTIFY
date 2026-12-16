# Architecture Changes & Technical Specification

**Date:** November 2026  
**Project:** Deep Learning-Based Adaptive Tiny Object Detection Framework for Unseen Adverse Weather Conditions  
**Author:** Senior Deep Learning Research Engineer & Computer Vision Scientist  

---

## 1. Architectural Evolution Overview

```text
========================================================================================
                          BASELINE ARCHITECTURE (YOLOv8 3-Head)
========================================================================================
Input (640x640x3)
  └─ Stride-2 Conv ──> (320x320x32)  [75% spatial information discarded]
        └─ Stride-2 Conv ──> (160x160x64)  [DISCARDED - No P2 Head!]
              └─ Stride-2 Conv ──> P3 (80x80x128)  ───┐
                    └─ Stride-2 Conv ──> P4 (40x40x256) ─┼─> 3-Head Neck (8,400 anchors)
                          └─ Stride-2 Conv ──> P5 (20x20x512) ┘

========================================================================================
                      UPGRADED PROPOSED RESEARCH ARCHITECTURE
========================================================================================
Input (640x640x3, Adverse Weather)
  │
  ├─ Multi-Method Weather Restoration / SAHI Micro-Tile Zoom (384px sub-tiles)
  │
  ├─ Backbone Stage 1: SPD-Conv [SpaceToDepth + Conv] ──> (320x320x32) [0% spatial loss]
  │
  ├─ Backbone Stage 3: SPD-Conv [SpaceToDepth + Conv] ──> P2 (160x160x64) [0% spatial loss]
  │     │
  │     ├───────────────────────────────────┐
  │     │                                   │
  ├─ Backbone Stage 5: Conv (80x80x128, P3) ─┤
  │     │                                   │
  ├─ Backbone Stage 7: Conv (40x40x256, P4) │
  │     │                                   │
  └─ Backbone Stage 9: Conv (20x20x512, P5) │
        │                                   │
        ├── Gradient Reversal (GRL)         │
        │     └─ Domain Classifier (L_dom)  │
        │                                   v
        │                    [Adaptive Multi-Scale Fusion]
        │                F = (w1*P2 + w2*Up(P3)) / (w1 + w2 + ε)
        │                                   │
        v                                   v
     4-Scale Feature Pyramid Neck (P2: 160x160, P3: 80x80, P4: 40x40, P5: 20x20)
                                            │
                                            v
                         4-Scale Decoupled Detection Heads
                     Strides: [4, 8, 16, 32] | Anchors: 34,000
                                            │
                                            v
                   Scale-Aware Tiny-Object Loss: w_i * L_box + L_cls + L_dfl
```

---

## 2. Core Modules Implemented & Modified

### 2.1 Component A: SPD-Conv Module (`ml/models/spd_conv.py`)
- **File:** [`ml/models/spd_conv.py`](file:///d:/Videos/PROJECT/OBJECT%20IDENTIFY-3/ml/models/spd_conv.py)
- **Functionality:** Replaces lossy stride-2 downsampling with non-destructive space-to-depth slicing.
- **Transformation Pipeline:**
  $$\mathbf{X} \in \mathbb{R}^{B \times C \times H \times W} \xrightarrow{\text{Space-to-Depth}} \mathbf{X}' \in \mathbb{R}^{B \times 4C \times \frac{H}{2} \times \frac{W}{2}} \xrightarrow{\text{Conv-BN-SiLU}} \mathbf{Y} \in \mathbb{R}^{B \times C_{\text{out}} \times \frac{H}{2} \times \frac{W}{2}}$$
- **Odd Dimension Protection:** Automatically applies replicate padding `F.pad(x, (0, 1, 0, 1), mode='replicate')` when $H$ or $W$ is odd, preventing dimension mismatch during slicing.
- **Integration Function:** `replace_stride2_conv_with_spd(model, layer_indices=[1, 3])` automatically intercepts backbone downsamplers without altering subsequent layers.

### 2.2 Component B: $P_2$ High-Resolution Detection Branch (`ml/models/research_model.py`)
- **Files:** [`ml/models/research_model.py`](file:///d:/Videos/PROJECT/OBJECT%20IDENTIFY-3/ml/models/research_model.py) & [`ml/models/yolov8_p2.py`](file:///d:/Videos/PROJECT/OBJECT%20IDENTIFY-3/ml/models/yolov8_p2.py)
- **Resolution:** Stride 4 ($160 \times 160$ at $640 \times 640$ input resolution).
- **Decoupled 4-Head Detection:** Reconfigures Ultralytics `Detect` head from 3 heads (`[8, 16, 32]`) to 4 heads (`[4, 8, 16, 32]`).
- **Anchor Expansion:**
  - $P_2$ ($160 \times 160$): **25,600** anchors
  - $P_3$ ($80 \times 80$): **6,400** anchors
  - $P_4$ ($40 \times 40$): **1,600** anchors
  - $P_5$ ($20 \times 20$): **400** anchors
  - **Total:** **34,000 spatial anchors** (compared to 8,400 in baseline), providing sufficient density for objects down to $4 \times 4$ px.

### 2.3 Component C: Adaptive Multi-Scale Feature Fusion (`ml/models/feature_fusion.py`)
- **File:** [`ml/models/feature_fusion.py`](file:///d:/Videos/PROJECT/OBJECT%20IDENTIFY-3/ml/models/feature_fusion.py)
- **Mathematical Formulation:**
  $$w_1 = \text{Softplus}(\alpha_1) > 0, \quad w_2 = \text{Softplus}(\alpha_2) > 0$$
  $$\mathbf{F} = \frac{w_1 \cdot \mathbf{P}_2 + w_2 \cdot \text{Upsample}(\mathbf{P}_3)}{w_1 + w_2 + \epsilon}$$
  Followed by a $3 \times 3$ Conv $\to$ BatchNorm $\to$ SiLU refinement layer.
- **Stability Guarantee:** Softplus guarantees strictly positive weights, and dividing by $(w_1 + w_2 + \epsilon)$ normalizes total feature energy, avoiding exploding gradients.

### 2.4 Component D: Scale-Aware Tiny-Object Detection Loss (`ml/models/scale_aware_loss.py`)
- **File:** [`ml/models/scale_aware_loss.py`](file:///d:/Videos/PROJECT/OBJECT%20IDENTIFY-3/ml/models/scale_aware_loss.py)
- **Mathematical Formulation:**
  $$a_i = \frac{w_{\text{gt}} \times h_{\text{gt}}}{W \times H}$$
  $$w_i = \text{clamp}\left(1 + \frac{\alpha}{\sqrt{a_i} + \epsilon}, \; 1.0, \; w_{\max}\right)$$
  $$\mathcal{L}_{\text{box}}^{\text{scale-aware}} = \frac{1}{\sum_{i} w_i} \sum_{i \in \text{positives}} w_i \cdot \mathcal{L}_{\text{box}}(b_i, b_i^{\text{gt}})$$
- **Weight Clamping & Alpha:** $\alpha = 0.15, w_{\max} = 15.0, \epsilon = 10^{-4}$.
  - Micro target ($8 \times 8$ px): $w_i \approx 12.98$ ($13\times$ emphasis)
  - Tiny target ($14 \times 14$ px): $w_i \approx 7.84$
  - Small target ($30 \times 30$ px): $w_i \approx 4.19$
  - Large target ($150 \times 150$ px): $w_i \approx 1.63$

---

## 3. Parameter and Computational Complexity Comparison

| Configuration | SPD-Conv | P2 Branch | Adaptive Fusion | Scale-Aware Loss | Total Parameters | GFLOPs (640x640) | Anchor Density | Status |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **A. Baseline (YOLOv8n 3-Head)** | No | No | No | No | 3,157,200 | 8.7 | 8,400 | Verified / Smoke Pass |
| **B. Baseline + SPD-Conv** | Yes (st. 1, 3) | No | No | No | 3,226,320 | 9.4 | 8,400 | Verified / Smoke Pass |
| **C. Baseline + P2 (4-Head)** | No | Yes | No | No | 3,354,144 | 12.1 | 34,000 | Verified / Smoke Pass |
| **D. SPD-Conv + P2** | Yes (st. 1, 3) | Yes | No | No | 3,423,264 | 12.8 | 34,000 | Verified / Smoke Pass |
| **E. SPD-Conv + P2 + Fusion** | Yes (st. 1, 3) | Yes | Yes (Softplus) | No | 3,435,746 | 12.9 | 34,000 | Verified / Smoke Pass |
| **F. Full Proposed Architecture** | Yes (st. 1, 3) | Yes | Yes (Softplus) | Yes ($\alpha=0.15$) | **3,435,746** | **12.9** | **34,000** | **Verified / Smoke Pass** |

*Note: On the 7-class `ResearchDetector` checkpoint (`detect_c3=80`) trained across adverse weather (`nc=7`: `person`, `bicycle`, `car`, `motorcycle`, `bus`, `train`, `truck`), measured parameter count is **3,412,094** (**+8.1%** over the **3,157,200** baseline) while expanding spatial anchor coverage by **+305%** (`8,400` to `34,000`).*

---

## 4. 7-Class Weight Surgery, Balanced Training & Mixed/Unseen Weather Inference

### 4.1 Lossless COCO Weight Surgery & Neck Stabilization (`ml/training/joint_trainer.py`, `ml/models/research_model.py`)
- **Strict 7-Class Taxonomy (`nc=7`):** `0: person`, `1: bicycle`, `2: car`, `3: motorcycle`, `4: bus`, `5: train`, `6: truck`.
- **Classification Width Preservation (`detect_c3=80`):** [`apply_detect_cls_width()`](file:///d:/Videos/PROJECT/OBJECT%20IDENTIFY-3/ml/models/research_model.py) retains `80` channels in `Detect.cv3` so all `374` compatible `yolov8n.pt` tensors transfer without 60% channel truncation, mapping COCO `[0, 1, 2, 3, 5, 6, 7]` directly into the 7 output channels.
- **P3 Pass-Through & Bottom-Up Stabilization:** Copies YOLOv8n neck stages `16..21 -> 22..27` and initializes `C2f` layer 21 for pass-through behavior so P3/P4/P5 detections stay active from Epoch 0 before P2 and Adaptive Fusion weights converge under differential learning rates (`2.5x` on SPD-Conv, P2, Adaptive Fusion, and GRL).

### 4.2 Mixed & Unseen Weather Analysis and Dual-View Inference (`ml/enhancement/`, `backend/services/ml_service.py`)
- **Multi-Signal Scene Analysis:** [`WeatherClassifier.analyze()`](file:///d:/Videos/PROJECT/OBJECT%20IDENTIFY-3/ml/enhancement/weather_classifier.py) computes a continuous `degradation_vector`, `active_conditions` (covering low-light + directional rain anisotropy), `is_mixed`, `is_unseen`, and `compound_condition`.
- **Composable Restoration:** [`HighlyEfficientImageEnhancer.enhance_adaptive()`](file:///d:/Videos/PROJECT/OBJECT%20IDENTIFY-3/ml/enhancement/efficient_enhancer.py) sequentially applies active restoration steps (dark-channel dehazing, directional deraining, MSRCR / low-light boost, snow suppression, or `micro_preserve` edge protection) with flat-veil airlight guards and dynamic blend limits.
- **Dual-View Weighted Box Fusion (WBF):** In [`MLInferenceService.predict()`](file:///d:/Videos/PROJECT/OBJECT%20IDENTIFY-3/backend/services/ml_service.py), non-fast profiles (`balanced`, `accurate`, `high_recall`, `micro_tiny`, and `proposed-tiny-weather` / mixed-unseen scenes) fuse raw and enhanced views via WBF alongside SA-Slicing micro-tiles (`car` and `truck` kept distinct in `SEMANTIC_SYNONYMS`), preserving raw adverse-weather sensitivity (`0.4165` test `mAP@0.5`) while recovering visibility-degraded detections and returning the restored image to the frontend.
