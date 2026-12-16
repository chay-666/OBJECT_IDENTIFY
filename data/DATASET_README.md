# Adverse Weather Object Detection Dataset (ACDC)

This project is configured with the **ACDC (Adverse Conditions Dataset with Correspondences)** benchmark dataset stored locally in `data/processed/` (optional raw archive path: `data/external/acdc`).

## Dataset Structure
The dataset in `data/processed/` contains YOLO-format annotations generated from the ACDC archive:
```
data/processed/
  images/
    train/  # Standardized weather-prefixed images (fog_*, night_*, rain_*, snow_*, normal_*)
    val/
    test/
  labels/
    train/  # Matching YOLO .txt bounding box files (class cx cy w h)
    val/
    test/
```

## Weather Domains
- **fog**: Adverse fog/mist driving scenes
- **night**: Low-light and night driving conditions
- **rain**: Heavy rain and wet road reflections
- **snow**: Blizzard and snowy road scenes
- **normal**: Corresponding clear daylight reference driving scenes

## Ingestion & Management
To ingest or expand splits from `data/external/acdc`:
```bash
python scripts/prepare_acdc_dataset.py --train-limit 50 --val-limit 15 --test-limit 15
```

To validate the dataset integrity:
```bash
python scripts/verify_dataset.py
```
