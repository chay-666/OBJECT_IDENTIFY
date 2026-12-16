# Training & Evaluation Guide

**Date:** November 2026  
**Project:** Deep Learning-Based Adaptive Tiny Object Detection Framework for Unseen Adverse Weather Conditions  
**Author:** Senior Deep Learning Research Engineer & Computer Vision Scientist  

---

## 1. Dataset Preparation & Ingestion

The framework operates on standard normalized YOLO-format annotations (`class_id cx cy w h`) mapped strictly to the **7 target classes** (`0: person`, `1: bicycle`, `2: car`, `3: motorcycle`, `4: bus`, `5: train`, `6: truck`). Multi-source adverse, mixed, and dense tiny-object data is integrated from **ACDC (Official GT)**, **DAWN**, **HazyDet Real-World**, **RESIDE RTTS**, **AIWD6**, and **VisDrone2019-DET** (`11,732 train / 1,330 val / 2,349 test`, `525,511` valid boxes), with local/offline support also ready for **DENSE Seeing Through Fog (`stf`)** and **Open Images V7**.

### 1.1 Ingest ACDC Benchmark
```bash
# Expand or re-ingest ACDC splits
python scripts/prepare_acdc_dataset.py --train-limit 100 --val-limit 25 --test-limit 25
```

### 1.2 Ingest External Datasets (DAWN, HazyDet, VisDrone, Open Images)
Use [`scripts/convert_external_datasets.py`](file:///d:/Videos/PROJECT/OBJECT%20IDENTIFY-3/scripts/convert_external_datasets.py):
```bash
# 1. Ingest DAWN (Vehicle Detection in Adverse Weather)
python scripts/convert_external_datasets.py --source /path/to/DAWN --dataset dawn --weather rain --split train

# 2. Ingest HazyDet (Hazy Driving Scenes)
python scripts/convert_external_datasets.py --source /path/to/HazyDet --dataset hazydet --weather haze --split train

# 3. Ingest VisDrone (Dense Tiny Drone Targets)
python scripts/convert_external_datasets.py --source /path/to/VisDrone --dataset visdrone --weather normal --split train

# 4. Ingest Open Images V7
python scripts/convert_external_datasets.py --source /path/to/OpenImages --dataset openimages --weather normal --split train
```

### 1.3 Ingest DAWN, Multi-Weather Datasets & Balanced Manifests
```bash
# Ingest DAWN with explicit 80/10/10 sequence split (from local project raw archive)
python scripts/ingest_dawn.py --source data/external/dawn --val-ratio 0.10 --test-ratio 0.10

# Download & ingest HazyDet, RESIDE RTTS, AIWD6 (transitional/mixed weather), and VisDrone2019-DET
python scripts/download_adverse_datasets.py --all

# Ingest VisDrone2019-DET directly (train, val, test-dev)
python scripts/download_adverse_datasets.py --visdrone

# Ingest DENSE Seeing Through Fog locally after downloading from the Princeton portal
# (https://light.princeton.edu/datasets/automated_driving_dataset/)
python scripts/download_adverse_datasets.py --stf --stf-source data/external/seeing_through_fog
```

### 1.4 Validate Dataset Integrity & Build Balanced Manifests
```bash
python scripts/verify_dataset.py
python scripts/build_visdrone_adverse_manifest.py --visdrone-count 800 --adverse-count 800
```

---

## 2. Training the Proposed Research Detector

### 2.1 Smoke Test (Single-Batch Verification)
Before launching lengthy training runs, verify that forward propagation, backward gradients, and domain-adversarial layers run cleanly without errors:
```bash
python scripts/train_research.py --smoke
```
*Expected output: `[SUCCESS] Smoke test passed! Architecture forward & backward propagation verified.`*

### 2.2 Full GPU Training (Proposed Model)
Train the complete proposed detector (SPD-Conv + P2 Head + Adaptive Fusion + Scale-Aware Loss + GRL Domain Adaptation):
```bash
python scripts/train_research.py \
    --experiment-name proposed_tiny_weather_v1 \
    --epochs 50 \
    --batch 8 \
    --lr 0.001 \
    --device cuda
```

### 2.3 Training on CPU (Fallback / Testing)
```bash
python scripts/train_research.py \
    --experiment-name proposed_cpu_run \
    --epochs 5 \
    --batch 2 \
    --device cpu
```

### 2.4 Balanced Multi-Stage Fine-Tuning & Checkpoint Resume
Use curated class/weather balanced manifests ([`data/balanced_dataset.yaml`](file:///d:/Videos/PROJECT/OBJECT%20IDENTIFY-3/data/balanced_dataset.yaml) and [`data/balanced_stage2_dataset.yaml`](file:///d:/Videos/PROJECT/OBJECT%20IDENTIFY-3/data/balanced_stage2_dataset.yaml)) and resume across stages without losing COCO 7-class weight surgery or `detect_c3=80` classification heads:
```bash
# Resume training onto the full balanced Stage-2 manifest or custom checkpoint
python scripts/train_research.py \
    --data data/balanced_stage2_dataset.yaml \
    --resume-from weights/proposed_spd_p2_adaptive.pt \
    --experiment-name proposed_spd_p2_7class_finetune \
    --epochs 5 \
    --batch 8 \
    --imgsz 480
```

---

## 3. Running Ablation Studies

The framework provides an automated ablation script [`scripts/run_ablation.py`](file:///d:/Videos/PROJECT/OBJECT%20IDENTIFY-3/scripts/run_ablation.py) to systematically evaluate the contribution of each module across configurations A through F:

```bash
# 1. Verify all 6 ablation rows in smoke test mode
python scripts/run_ablation.py --smoke --force

# 2. Run full ablation training (30 epochs per row)
python scripts/run_ablation.py --epochs 30 --batch 8 --device cuda
```

Ablation Matrix Executed:
- **Row A:** Baseline (Standard YOLOv8n 3-Head)
- **Row B:** Baseline + SPD-Conv (Stages 1 & 3)
- **Row C:** Baseline + P2 Stride-4 Head (4-Head Detector)
- **Row D:** SPD-Conv + P2 Head
- **Row E:** SPD-Conv + P2 Head + Adaptive Multi-Scale Fusion
- **Row F:** Complete Proposed Architecture (+ Scale-Aware Loss)

---

## 4. Checkpoint Handling & Partial Weight Transfer

Because the upgraded architecture includes SPD-Conv downsampling and a 4th prediction head ($P_2$), standard checkpoints with 3 heads cannot be loaded with strict dictionary checks.

The framework provides [`ResearchDetector.load_compatible_state_dict()`](file:///d:/Videos/PROJECT/OBJECT%20IDENTIFY-3/ml/models/research_model.py#L90-L135), which:
1. Compares parameter names and tensor dimensions.
2. Loads compatible pretrained weights from standard YOLO checkpoints (e.g. CSP stages).
3. Safely initializes new SPD-Conv convolutions and $P_2$ head layers using Kaiming normal initialization.
4. Logs missing and unexpected keys without crashing or overwriting the original checkpoint.

---

## 5. Evaluation & Benchmarking

### 5.1 Multi-Weather & Subset Evaluation
Evaluate model performance stratified across seen, unseen, and compound weather conditions (with `--exclude-prefixes` / `--include-prefixes` for adverse-only vs VisDrone breakdown, or `--enhance` for single-view restoration):
```bash
python scripts/evaluate.py --model weights/proposed_spd_p2_adaptive.pt --split test --imgsz 512 --conf 0.15
python scripts/evaluate.py --model weights/proposed_spd_p2_adaptive.pt --split test --imgsz 512 --conf 0.15 --exclude-prefixes normal_visdrone
python scripts/evaluate.py --model weights/proposed_spd_p2_adaptive.pt --split val --imgsz 512 --conf 0.15 --include-prefixes normal_visdrone
```

### 5.2 Size-Stratified Metric Breakdown
Evaluates $m\text{AP}@0.5$, $m\text{AP}@0.5:0.95$, $\text{AP}_{\text{micro}}$ ($< 16 \times 16$ px), $\text{AP}_{\text{tiny}}$ ($\le 24 \times 24$ px), $\text{AP}_{\text{small}}$, $\text{AP}_{\text{medium}}$, and $\text{AP}_{\text{large}}$:
```bash
python -m pytest tests/test_micro_tiny_object_detection.py -k test_metrics_evaluation_micro_stratification
```
