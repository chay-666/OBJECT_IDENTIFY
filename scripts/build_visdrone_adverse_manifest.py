#!/usr/bin/env python3
"""
Builds a class-, size-, and weather-balanced training manifest pairing
VisDrone2019-DET (dense tiny/micro aerial targets) with adverse & mixed weather
datasets (ACDC, DAWN, HazyDet, RESIDE RTTS, AIWD6).

Outputs:
  - data/balanced_visdrone_adverse_train.txt
  - data/balanced_visdrone_adverse_dataset.yaml
"""
import argparse
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set

ROOT = Path(__file__).resolve().parents[1]
IMG_DIR = ROOT / "data" / "processed" / "images" / "train"
LBL_DIR = ROOT / "data" / "processed" / "labels" / "train"


def _weather_group(stem: str) -> str:
    low = stem.lower()
    if "_visdrone_" in low:
        return "visdrone"
    if low.startswith("mixed_"):
        return "mixed"
    for w in ("fog", "haze", "night", "rain", "sand", "snow", "low_light"):
        if low.startswith(w + "_") or low.startswith(w + "-"):
            return w
    return "other"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build balanced VisDrone2019-DET + Adverse Weather train manifest.")
    parser.add_argument("--visdrone-count", type=int, default=800, help="Number of VisDrone images to include (default: 800)")
    parser.add_argument("--adverse-count", type=int, default=800, help="Number of adverse/mixed images to include (default: 800)")
    parser.add_argument("--output-stem", type=str, default="balanced_visdrone_adverse", help="Output filename stem under data/")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)

    # Index images quickly in one pass
    img_by_stem: Dict[str, Path] = {}
    with os.scandir(IMG_DIR) as it:
        for entry in it:
            if entry.is_file():
                p = Path(entry.path)
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                    img_by_stem[p.stem] = p

    visdrone_records = []
    adverse_records = []
    cls_totals = Counter()
    weather_totals = Counter()

    with os.scandir(LBL_DIR) as it:
        lbl_entries = [Path(e.path) for e in it if e.is_file() and e.name.endswith(".txt")]

    print(f"[Manifest] Scanning {len(lbl_entries)} label files in {LBL_DIR}...", flush=True)
    for idx, lbl_path in enumerate(lbl_entries, 1):
        stem = lbl_path.stem
        img_path = img_by_stem.get(stem)
        if img_path is None:
            continue
        classes: Set[int] = set()
        micro_cnt = 0
        tiny_cnt = 0
        box_cnt = 0
        try:
            text = lbl_path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for line in text.splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cid = int(float(parts[0]))
            bw = float(parts[3])
            bh = float(parts[4])
            area = bw * bh
            classes.add(cid)
            cls_totals[cid] += 1
            box_cnt += 1
            if area <= 0.000625:
                micro_cnt += 1
            if area <= 0.0015:
                tiny_cnt += 1
        if box_cnt == 0:
            continue

        wg = _weather_group(stem)
        weather_totals[wg] += 1
        # Prioritize underrepresented classes (train=5, bicycle=1, motorcycle=3, truck=6, bus=4) + tiny targets
        rarity_score = (
            (500 if 5 in classes else 0)
            + (120 if 1 in classes else 0)
            + (100 if 3 in classes else 0)
            + (90 if 6 in classes else 0)
            + (70 if 4 in classes else 0)
            + (30 if 0 in classes else 0)
            + min(micro_cnt, 30) * 3
            + min(tiny_cnt, 40) * 1.5
            + rng.random() * 5.0
        )
        rec = {
            "path": img_path,
            "stem": stem,
            "wg": wg,
            "classes": classes,
            "micro_cnt": micro_cnt,
            "tiny_cnt": tiny_cnt,
            "score": rarity_score,
        }
        if wg == "visdrone":
            visdrone_records.append(rec)
        else:
            adverse_records.append(rec)

        if idx % 3000 == 0:
            print(f"  Scanned {idx}/{len(lbl_entries)}...", flush=True)

    print(f"[Manifest] Full train weather breakdown: {dict(sorted(weather_totals.items()))}")
    print(f"[Manifest] Full train box classes:       {dict(sorted(cls_totals.items()))}")

    # 1. Select balanced high-value VisDrone2019-DET subset covering all VisDrone classes & tiny targets
    visdrone_records.sort(key=lambda r: r["score"], reverse=True)
    selected_vd: List[dict] = []
    seen_vd: Set[str] = set()
    # First guarantee strong representation of rare VisDrone classes (1:bicycle, 3:motorcycle, 4:bus, 6:truck)
    for rare_cid in (1, 3, 4, 6):
        quota = max(120, args.visdrone_count // 6)
        picked = 0
        for rec in visdrone_records:
            if rec["stem"] in seen_vd:
                continue
            if rare_cid in rec["classes"]:
                selected_vd.append(rec)
                seen_vd.add(rec["stem"])
                picked += 1
                if picked >= quota:
                    break
    for rec in visdrone_records:
        if len(selected_vd) >= args.visdrone_count:
            break
        if rec["stem"] not in seen_vd:
            selected_vd.append(rec)
            seen_vd.add(rec["stem"])

    # 2. Select balanced Adverse & Mixed Weather subset (always keep class 5 'train', then stratify by weather)
    selected_adv: List[dict] = []
    seen_adv: Set[str] = set()
    for rec in sorted(adverse_records, key=lambda r: r["score"], reverse=True):
        if 5 in rec["classes"] and len(selected_adv) < args.adverse_count:
            selected_adv.append(rec)
            seen_adv.add(rec["stem"])

    by_weather: Dict[str, List[dict]] = defaultdict(list)
    for rec in adverse_records:
        if rec["stem"] not in seen_adv:
            by_weather[rec["wg"]].append(rec)
    for wlist in by_weather.values():
        wlist.sort(key=lambda r: r["score"], reverse=True)

    weather_keys = sorted(by_weather.keys())
    pos = {k: 0 for k in weather_keys}
    while len(selected_adv) < args.adverse_count and weather_keys:
        progressed = False
        for k in weather_keys:
            if len(selected_adv) >= args.adverse_count:
                break
            idx_k = pos[k]
            if idx_k < len(by_weather[k]):
                selected_adv.append(by_weather[k][idx_k])
                seen_adv.add(by_weather[k][idx_k]["stem"])
                pos[k] += 1
                progressed = True
        if not progressed:
            break

    combined = selected_vd + selected_adv
    rng.shuffle(combined)

    manifest_txt = ROOT / "data" / f"{args.output_stem}_train.txt"
    manifest_txt.write_text(
        "\n".join(str(r["path"]).replace("\\", "/") for r in combined) + "\n",
        encoding="utf-8",
    )

    dataset_yaml = ROOT / "data" / f"{args.output_stem}_dataset.yaml"
    dataset_yaml.write_text(
        f"path: {str(ROOT / 'data' / 'processed').replace(chr(92), '/')}\n"
        f"train: {str(manifest_txt).replace(chr(92), '/')}\n"
        "val: images/val\n"
        "test: images/test\n\n"
        "nc: 7\n"
        "names:\n"
        "  - person\n"
        "  - bicycle\n"
        "  - car\n"
        "  - motorcycle\n"
        "  - bus\n"
        "  - train\n"
        "  - truck\n",
        encoding="utf-8",
    )

    sel_wg = Counter(r["wg"] for r in combined)
    sel_cls = Counter(c for r in combined for c in r["classes"])
    sel_micro = sum(r["micro_cnt"] for r in combined)
    sel_tiny = sum(r["tiny_cnt"] for r in combined)
    print(f"[Manifest] Wrote {len(combined)} images -> {manifest_txt}")
    print(f"[Manifest] Selected weather distribution: {dict(sorted(sel_wg.items()))}")
    print(f"[Manifest] Images containing each class:  {dict(sorted(sel_cls.items()))}")
    print(f"[Manifest] Micro (<16px) boxes: {sel_micro} | Tiny (<=24px) boxes: {sel_tiny}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
