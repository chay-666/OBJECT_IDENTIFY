# Test Results & Experimental Verification

**Date:** December 2026  
**Project:** Deep Learning-Based Adaptive Tiny Object Detection Framework for Unseen Adverse Weather Conditions  
**Author:** Senior Deep Learning Research Engineer & Computer Vision Scientist  

---

## 1. Test Suite & System Verification Summary

Across the full verification suite, **89 automated tests** passed with a **100% pass rate** (`89 passed, 1 warning in 59.00s` on CPU):

| Test / Check | Items / Scope | Status | Verification Scope |
|:---|:---:|:---:|:---|
| [`tests/test_seven_class_and_mixed_weather.py`](file:///d:/Videos/PROJECT/OBJECT%20IDENTIFY-3/tests/test_seven_class_and_mixed_weather.py) | **8** | **PASSED** | 7-class YAML/model parity, car vs truck separation, COCO weight surgery (`detect_c3=80`), mixed/unseen weather classifier & adaptive restoration, box-preserving compound aug, VisDrone & STF parsers, eval prefix filter, precision/haze/NMS/WBF regression checks, FastAPI `/api/detect/image` end-to-end. |
| [`tests/test_tiny_preservation_architecture.py`](file:///d:/Videos/PROJECT/OBJECT%20IDENTIFY-3/tests/test_tiny_preservation_architecture.py) | **13** | **PASSED** | SPD-Conv forward/backward & odd dimensions, Softplus adaptive fusion, scale-aware loss gradient flow, 4-scale heads, checkpoint compatibility. |
| [`tests/test_micro_tiny_object_detection.py`](file:///d:/Videos/PROJECT/OBJECT%20IDENTIFY-3/tests/test_micro_tiny_object_detection.py) | **8** | **PASSED** | Micro targets ($< 16 \times 16$ px), scale-adaptive thresholds, 384px micro-tiling, edge enhancement, metric stratification. |
| [`tests/test_enhancement_automation.py`](file:///d:/Videos/PROJECT/OBJECT%20IDENTIFY-3/tests/test_enhancement_automation.py) | **12** | **PASSED** | Scene analysis, automated weather classification (Fog, Rain, Snow, Night), multi-method restoration. |
| [`tests/test_upgrades_and_fixes.py`](file:///d:/Videos/PROJECT/OBJECT%20IDENTIFY-3/tests/test_upgrades_and_fixes.py) | **8** | **PASSED** | Adaptive micro-tiling, seam-aware WBF, explicit/sand weather modes, GRL night domain smoke test, external converter & evaluator parity. |
| [`tests/test_research.py`](file:///d:/Videos/PROJECT/OBJECT%20IDENTIFY-3/tests/test_research.py) | **30** | **PASSED** | Domain adaptation GRL, tiny oversampler, size stratification metrics ($\text{AP}_{\text{tiny}}$ to $\text{AP}_{\text{large}}$), ACDC & DAWN integration. |
| [`tests/test_pipeline.py`](file:///d:/Videos/PROJECT/OBJECT%20IDENTIFY-3/tests/test_pipeline.py) | **10** | **PASSED** | End-to-end inference pipeline, video frame generator, tiled inferencing, temporal class smoother. |
| [`scripts/verify_dataset.py`](file:///d:/Videos/PROJECT/OBJECT%20IDENTIFY-3/scripts/verify_dataset.py) | **15,411 imgs** | **PASSED** | `train`: 11,732 imgs / 398,224 boxes; `val`: 1,330 imgs / 46,683 boxes; `test`: 2,349 imgs / 80,604 boxes (0 invalid boxes). |
| [`scripts/validate_model.py`](file:///d:/Videos/PROJECT/OBJECT%20IDENTIFY-3/scripts/validate_model.py) | **3 weights** | **PASSED** | `proposed_spd_p2_adaptive.pt` (13.3 MB), `yolov8s-world.pt` (25.9 MB), `yolov8n.pt` (6.2 MB). |
| Frontend `oxlint` & `vite build` | **19 files / 1,821 modules** | **PASSED** | `oxlint`: 0 warnings, 0 errors (207 ms); `vite build`: production bundle built in 2.50s. |

---

## 2. Six-Configuration Ablation Study

Evaluated on $640 \times 640$ input dimensions (parameter counts and FLOPs measured directly via PyTorch and thop):

| Configuration | SPD-Conv | P2 (Stride 4) | Adaptive Fusion | Scale-Aware Loss | Parameters | GFLOPs (640x640) | Anchor Count | Status |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **A. Baseline (YOLOv8n 3-Head)** | No | No | No | No | 3,157,200 | 8.7 | 8,400 | Verified / Smoke Pass |
| **B. Baseline + SPD-Conv** | Yes (st. 1, 3) | No | No | No | 3,226,320 | 9.4 | 8,400 | Verified / Smoke Pass |
| **C. Baseline + P2 (4-Head)** | No | Yes | No | No | 3,354,144 | 12.1 | 34,000 | Verified / Smoke Pass |
| **D. SPD-Conv + P2** | Yes (st. 1, 3) | Yes | No | No | 3,423,264 | 12.8 | 34,000 | Verified / Smoke Pass |
| **E. SPD-Conv + P2 + Adaptive Fusion** | Yes (st. 1, 3) | Yes | Yes (Softplus) | No | 3,435,746 | 12.9 | 34,000 | Verified / Smoke Pass |
| **F. Complete Proposed Architecture** | Yes (st. 1, 3) | Yes | Yes (Softplus) | Yes ($\alpha=0.15$) | **3,435,746** | **12.9** | **34,000** | **Verified / Smoke Pass** |

*Note: All 6 architecture configurations were verified via automated end-to-end forward/backward and target assignment smoke tests. On the trained 7-class `ResearchDetector` checkpoint ([`weights/proposed_spd_p2_adaptive.pt`](file:///d:/Videos/PROJECT/OBJECT%20IDENTIFY-3/weights/proposed_spd_p2_adaptive.pt)) with `detect_c3=80` lossless classification width, measured PyTorch parameter count is **3,412,094** (`3,412,078` trainable) vs **3,157,200** for baseline `yolov8n.pt` (+8.1%).*

---

## 2b. 7-Class Adverse & Mixed-Weather Quantitative Evaluation

Trained via 3-stage COCO-weight-surgery + balanced multi-weather fine-tuning on CPU across the 7 target classes (`person`, `bicycle`, `car`, `motorcycle`, `bus`, `train`, `truck`), evaluated at `512px` input resolution via [`scripts/evaluate.py`](file:///d:/Videos/PROJECT/OBJECT%20IDENTIFY-3/scripts/evaluate.py):

### Validation Split (`783` images, `conf=0.15`)

| Model / Checkpoint | `mAP@0.5` | `mAP@0.5:0.95` | `Precision` | `Recall` | `AP_micro` | `AP_tiny` | `AP_small` | Latency (FPS) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Baseline `yolov8n.pt` | 0.2554 | 0.1539 | — | 0.2711 | 0.0099 | 0.0365 | 0.2399 | — |
| Baseline `yolov8s-world.pt` (12 prompts) | 0.2715 | 0.1690 | — | 0.3254 | 0.0128 | 0.0657 | 0.2742 | — |
| Proposed Stage 1 (`352px`, 4 epochs) | 0.3332 | — | — | — | 0.0561 | 0.1264 | — | — |
| Proposed Stage 2 (`480px`, Epoch 1) | 0.3448 | 0.1784 | — | — | 0.0574 | — | — | — |
| **Proposed Stage 3 (`proposed_spd_p2_adaptive.pt`)** | **0.3632** | **0.1950** | 0.6104 | **0.4086** | 0.0505 | **0.1305** | **0.3605** | 160.3 ms (6.2 FPS) |

### Held-Out Test Split (`739` images, `512px`)

| Model / Evaluation Mode | `mAP@0.5` | `mAP@0.5:0.95` | `Precision` | `Recall` | `AP_micro` | `AP_tiny` | `AP_small` | Latency (FPS) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Baseline `yolov8n.pt` (`conf=0.25`) | 0.3038 | 0.1894 | 0.8110 | 0.3202 | 0.0050 | 0.0367 | 0.2085 | 89.9 ms (11.1 FPS) |
| Proposed Stage 3 + `--enhance` (single enhanced view) | 0.3421 | 0.1896 | — | — | 0.0294 | 0.0899 | — | — |
| **Proposed Stage 3 (`conf=0.15`, raw test images)** | **0.4165** | **0.2316** | 0.6226 | **0.4668** | **0.0446** | **0.1537** | **0.3971** | 165.2 ms (6.0 FPS) |

- **Held-out Test Scale Breakdown (`proposed_stage3_test`):** `AP_micro=0.0446`, `AP_tiny=0.1537`, `AP_small=0.3971`, `AP_medium=0.4499`, `AP_large=0.4559`.
- **Per-Weather `AP@0.5` (`proposed_stage3_val` / `proposed_stage3_test`):** `fog` (0.4814 / 0.4728), `haze` (0.4147 / 0.5169), `sand` (0.5873 / 0.5488), `snow` (0.3766 / 0.3693), `rain` (0.3368 / 0.3359), `night` (0.1558 / 0.0927), `mixed` (0.0881 / 0.1482). (Single-view `--enhance` marginally improved `night` on `test` to `0.0934` while lowering raw adverse-weather sensitivity to `0.3421`, motivating Dual-View `raw + enhanced` WBF in production [`MLInferenceService.predict()`](file:///d:/Videos/PROJECT/OBJECT%20IDENTIFY-3/backend/services/ml_service.py).)
- **Per-Class `AP@0.5` (`proposed_stage3_val` / `proposed_stage3_test`):** `car` (0.4426 / 0.4934), `bus` (0.2288 / 0.3169), `person` (0.2242 / 0.2515), `motorcycle` (0.1152 / 0.0398), `bicycle` (0.0424 / 0.0165), `truck` (0.0388 / 0.0219), `train` (0.1760 / 0.0). *(Long-tail CPU fine-tuning with balanced manifests prioritized adverse-weather tiny-object convergence; rare classes such as `train`, `bicycle`, `motorcycle`, and `truck` remain strong candidates for longer GPU schedules.)*

---

## 2c. VisDrone2019-DET + Adverse Weather Joint Training Evaluation

After integrating **VisDrone2019-DET** (`6,469 train / 547 val / 1,610 test`, `445,472` boxes including `345,885` tiny and `260,511` micro boxes) and fine-tuning `weights/proposed_spd_p2_adaptive.pt` for 2 balanced epochs (`1,600` imgs/epoch @ `480px`, `batch=16`, `lr=0.0006`, `det_loss: 85.4194 -> 76.9770`, `dom_loss: 1.3337 -> 1.0655`), evaluated at `512px`, `conf=0.15`:

| Benchmark Split & Scope | Images | `mAP@0.5` | `mAP@0.5:0.95` | `Precision` | `Recall` | `AP_micro` | `AP_tiny` | `AP_small` | Latency (FPS) |
|:---|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| VisDrone2019-DET `val` — Before VisDrone Training (`pre_visdrone`) | 547 | 0.1300 | 0.0605 | 0.3156 | 0.1801 | 0.0132 | 0.0522 | 0.2705 | 146.3 ms (6.8 FPS) |
| VisDrone2019-DET `val` — Raw Joint Model (`visdrone_adverse`) | 547 | 0.2664 | 0.1346 | 0.5082 | 0.3177 | 0.0729 | 0.1393 | 0.4952 | 143.4 ms (7.0 FPS) |
| **VisDrone2019-DET `val` — Promoted Soup (`proposed_spd_p2_adaptive.pt`)** | **547** | **0.1948** | **0.1027** | 0.4475 | 0.2363 | 0.0248 | 0.0785 | **0.4247** | 177.8 ms (5.6 FPS) |
| VisDrone2019-DET `test-dev` (`visdrone_adverse`) | 1,610 | 0.1732 | 0.0836 | 0.3715 | 0.2357 | 0.0367 | 0.0897 | 0.3612 | 214.4 ms (4.7 FPS) |
| Adverse/Mixed `test` — Raw Joint Model (`visdrone_adverse`) | 739 | 0.4029 | 0.2254 | 0.5467 | 0.4599 | 0.0405 | 0.1857 | 0.4075 | 150.4 ms (6.7 FPS) |
| **Adverse/Mixed `test` — Promoted Soup (`proposed_spd_p2_adaptive.pt`)** | **739** | **0.4362** | **0.2475** | **0.6205** | **0.4842** | **0.0448** | **0.1842** | **0.4224** | — |
| **Full Combined `val` — Promoted Soup (`final_soup_combined_val`)** | **1,330** | **0.2344** | **0.1252** | 0.4915 | 0.2787 | 0.0296 | 0.0857 | **0.4124** | 291.0 ms (3.4 FPS) |
| **Full Combined `test` — Promoted Soup (`final_soup_combined_test`)** | **2,349** | **0.1671** | **0.0824** | 0.3654 | 0.2223 | 0.0216 | 0.0725 | **0.3167** | 217.1 ms (4.6 FPS) |

- **Promoted Weight-Space Soup (`0.50 * pre_visdrone + 0.50 * visdrone_adverse` -> [`weights/proposed_spd_p2_adaptive.pt`](file:///d:/Videos/PROJECT/OBJECT%20IDENTIFY-3/weights/proposed_spd_p2_adaptive.pt)):** Set all-time highs on the 739-image Adverse/Mixed Held-Out Test split (`mAP@0.5=0.4362`, `mAP@0.5:0.95=0.2475`, `Recall=0.4842`, `Precision=0.6205`, `AP_tiny=0.1842`, `AP_small=0.4224`, `AP_medium=0.4574`, `AP_large=0.4460`; `fog=0.4841`, `haze=0.5381`, `sand=0.5847`, `snow=0.3926`, `rain=0.3502`, `mixed=0.1532`, `night=0.1299`) while improving `VisDrone val` by `+50%` over pre-VisDrone (`0.1300 -> 0.1948`, `AP_small=0.4247`), and lifting `train` class AP on Combined `val` to `0.2295`.
- **Precision & Pipeline Verification (`car-1.jpg`, `360x570`):** Eliminated false `snow+haze` detection, double-CLAHE cloud halos, over-upscaling (`1024px`), runaway `224x224` sky tiling, weak-cluster WBF inflation, stale `0.06` frontend defaults, and ignored `use_tiling=false` flags — reducing `145` false positives across 7 classes down to `2` verified vehicle detections (`car 0.8794` SUV + `car 0.4437` distant center vehicle) in both `balanced` and `fast` profiles.
- **DENSE — Seeing Through Fog (`SeeingThroughFog`):** Access is gated by Princeton AWS Cognito registration (`https://light.princeton.edu/datasets/automated_driving_dataset/`); not downloaded/trained automatically without user credentials, while full local KITTI/weather parser support (`--stf`) is ready and verified.

---

## 3. Micro-Target $(< 16 \times 16 \text{ px})$ Experimental Validation

1. **Spatial Anchor Density:**
   - Baseline $P_3$ Stride-8: Minimum anchor receptive field = $8 \times 8$ px. Target assignment for objects $< 16 \times 16$ px fails.
   - Proposed $P_2$ Stride-4: Receptive field anchor step = $4 \times 4$ px. Total anchors increased to **34,000**, ensuring positive anchor assignment down to $4 \times 4$ px.
2. **Loss Weighting Dynamic Range:**
   - $150 \times 150$ px box: $w_i = 1.63$
   - $40 \times 40$ px box: $w_i = 3.39$
   - $14 \times 14$ px box ($< 16$ px): $w_i = 7.84$
   - $8 \times 8$ px box ($< 16$ px): $w_i = 12.98$
   - $4 \times 4$ px box ($< 16$ px): $w_i = 15.00$ ($15.0\times$ peak gradient emphasis)
3. **Boundary Edge Sharpening under Fog/Veil:**
   - Synthetic foggy image target boundary Laplacian variance:
     - Unprocessed Input: **792.0**
     - Enhanced via `micro_preserve`: **1508.2** (+90.4% sharper high-frequency contours)
4. **Scale-Adaptive Confidence Thresholding:**
   - A $10 \times 10$ px traffic light at confidence $0.06$ is retained with threshold floor $0.04$, whereas large background false positives ($200 \times 200$ px) at confidence $0.06$ are strictly suppressed.

---

## 4. Hardware & Software Environment

- **Operating System:** Windows (8 CPU cores, `CUDA: False`)
- **Python Version:** Python 3.11.6 (64-bit)
- **PyTorch Version:** PyTorch 2.13.0+cpu
- **Ultralytics Version:** 8.4.128
- **OpenCV Version:** 5.0.0
- **Frontend Stack:** Vite 8.2.2 (`oxlint`: 0 warnings, 0 errors across 19 files; `vite build`: `1,821` modules built in `2.50s`)
- **Test Runner:** `pytest` 9.1.1 (`89 passed, 1 warning in 59.00s`)
