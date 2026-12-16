# PROJECT REPORT: Weather-Invariant Tiny Object Detection via Domain-Adversarial Learning

## Abstract
This project proposes a novel approach to learning weather-invariant representations from source weather domains for robust tiny object detection. It is evaluated by testing generalization to unseen weather conditions without using any target-domain annotations. Key components include a P2 stride-4 scale-aware feature pyramid, Slicing Aided Hyper Inference (SAHI) for tiling, Gradient Reversal Layer (GRL) for domain-adversarial training, and advanced weather enhancement preprocessing techniques.

## 1. Introduction & Problem Statement
Detecting tiny objects under adverse weather conditions is a significant challenge for computer vision systems. While models trained on clear weather datasets perform poorly on rainy or foggy images, collecting exhaustive annotations across all possible weather combinations is impractical. This work focuses on domain generalization: we train our model on a set of source weather domains and evaluate its performance on entirely unseen and compound domains, strictly without utilizing any target annotations during training.

## 2. Object Size Classification Protocol
To rigorously evaluate detection performance on tiny objects, we define the following size thresholds based on bounding box area ratio relative to the full image:
- **Tiny**: Area Ratio ≤ 0.0015
- **Small**: 0.0015 < Area Ratio ≤ 0.01
- **Medium**: 0.01 < Area Ratio ≤ 0.05
- **Large**: Area Ratio > 0.05

## 3. Proposed Architecture & Methodology
The architecture integrates deep spatial feature preservation and domain-adversarial learning to enforce weather-invariant, tiny-object feature extraction.

### Core Tiny-Object Feature-Preservation Components:
1. **SPD-Conv (Space-to-Depth Convolution)**: Slices 2x2 spatial neighborhoods into channel depth ($[B, C, H, W] \to [B, 4C, H/2, W/2] \to [B, C_{out}, H/2, W/2]$), retaining non-redundant spatial sub-pixel information and replacing standard strided convolution in backbone stages 1 and 3.
2. **P2 High-Resolution Feature Extraction**: Taps stride-4 (160x160 at 640x640) backbone features into an expanded 4-scale detection pyramid (, P_3, P_4, P_5$), scaling anchor resolution from 8,400 to 34,000 spatial locations.
3. **Adaptive Multi-Scale Feature Fusion**: Combines shallow $ fine spatial details with upsampled $ deep semantics using learnable non-negative normalized fusion weights ( = \text{Softplus}(\alpha_i)$):
   F = \frac{w_1 \cdot P_2 + w_2 \cdot \text{Upsample}(P_3)}{w_1 + w_2 + \epsilon}
   followed by a 3x3 Conv-BN-SiLU refinement layer.
4. **Scale-Aware Tiny-Object Loss**: Dynamically scales positive ground-truth bounding box regression using normalized area-dependent weights:
   w_i = 1 + \frac{\alpha}{\sqrt{a_i} + \epsilon}
   where  = \frac{w_{gt} \cdot h_{gt}}{W \cdot H}$, clamped to $[1.0, 10.0]$ with $\alpha=0.15$.

`	ext
       Input Image (640x640, Adverse Weather)
                     |
       Weather-Aware Enhancement & Augmentation
                     |
       SPD-Conv Backbone (Stages 1 & 3: SpaceToDepth + Conv)
         |-- P2 (160x160, Stride 4)  --------------+
         |-- P3 (80x80, Stride 8)   ---+          |
         |-- P4 (40x40, Stride 16)     | (Upsample)|
         |-- P5 (20x20, Stride 32)     v          v
                     |          [Adaptive Fusion: w1*P2 + w2*Up(P3)]
         Gradient Reversal (GRL)       |
                     |          4-Scale Neck (P2, P3, P4, P5)
             Domain Classifier         |
                     |          4-Head Anchor-Free Detector (P2..P5)
                     v                 |
             Domain Loss (L_dom)       v
                               Scale-Aware Box Loss (w_i * L_box) + L_cls + L_dfl
`

## 4. Weather Domain Protocol

### Source Domains (Training)
- Normal
- Rain
- Fog
- Haze

### Unseen Domains (Evaluation Only)
- Night
- Low Light

### Compound Domains (Evaluation Only)
- Rain+Fog
- Night+Rain
- Fog+LowLight
- Rain+Haze
- Blur+Rain

> **Critical Rule**: No target-domain annotations are used during training. Unseen and compound weather conditions are used ONLY for final evaluation.

## 5. Experimental Results

### Ablation Study
| Configuration | SPD-Conv | P2 (Stride 4) | Adaptive Fusion | Scale-Aware Loss | Parameters | GFLOPs (640x640) | Anchor Count | Status |
|---|---|---|---|---|---|---|---|---|
| **A. Baseline (YOLOv8n 3-Head)** | No | No | No | No | 3,157,200 | 8.7 | 8,400 | Verified / Smoke Pass |
| **B. Baseline + SPD-Conv** | Yes (stages 1, 3) | No | No | No | 3,226,320 | 9.4 | 8,400 | Verified / Smoke Pass |
| **C. Baseline + P2 (4-Head)** | No | Yes (P2..P5) | No | No | 3,354,144 | 12.1 | 34,000 | Verified / Smoke Pass |
| **D. SPD-Conv + P2** | Yes (stages 1, 3) | Yes (P2..P5) | No | No | 3,423,264 | 12.8 | 34,000 | Verified / Smoke Pass |
| **E. SPD-Conv + P2 + Adaptive Fusion** | Yes (stages 1, 3) | Yes (P2..P5) | Yes (Softplus) | No | 3,435,746 | 12.9 | 34,000 | Verified / Smoke Pass |
| **F. Complete Proposed Architecture** | Yes (stages 1, 3) | Yes (P2..P5) | Yes (Softplus) | Yes (alpha=0.15) | **3,435,746** | **12.9** | **34,000** | **Verified / Smoke Pass** |

*Note: Training execution is designated as NOT RUN (Smoke Pass Verified). Run python scripts/run_ablation.py --epochs 50 on GPU to populate final trained evaluation metrics.*

### Domain Generalization Results
| Category | mAP@0.5 | AP_Tiny | Recall |
|----------|---------|---------|--------|
| Seen Weather | NOT EVALUATED | NOT EVALUATED | NOT EVALUATED |
| Unseen Weather | NOT EVALUATED | NOT EVALUATED | NOT EVALUATED |
| Compound Weather | NOT EVALUATED | NOT EVALUATED | NOT EVALUATED |

## 6. Weather Enhancement (Preprocessing)
The pipeline optionally employs classical computer vision preprocessing techniques to enhance images prior to model inference. These components include:
- CLAHE (Contrast Limited Adaptive Histogram Equalization)
- Dark Channel Dehazing
- Gamma Low-Light Boost
- Bilateral Filter Rain Smoothing
- Snow Glare Removal

*These techniques are explicitly classical CV preprocessing steps and are fundamentally distinct from the weather-invariant representation learning process.*

## 7. Limitations & Future Work
- **Domain Gap**: Reliance on synthetic or mixed datasets may leave a residual reality gap when deployed in extreme, unbounded real-world environments.
- **Compute Overhead**: The combined P2 branch, SAHI tiling, and adversarial training introduce computational complexity, significantly extending CPU training time and elevating inference latency.
- **Future Directions**: Exploring lightweight attention mechanisms, extending source domains to include dynamic artifacts like snow, and optimizing the inference pipeline for real-time edge deployment.
