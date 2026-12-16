import sys, os
sys.path.insert(0, os.path.abspath("."))
import cv2, glob, time
from backend.services.ml_service import MLInferenceService

svc = MLInferenceService()
for _ in range(25):
    if svc.is_ready and svc.model is not None:
        break
    time.sleep(0.4)

print("=== BENCHMARKING OPTIMIZED PIPELINE (FAST & ACCURATE) ===")
total_time = 0
total_dets = 0
total_tiny = 0

weather_stats = {}

for w in ['fog', 'night', 'rain', 'snow']:
    files = glob.glob(f'data/processed/images/val/{w}_*.*')
    if not files:
        continue
    f = files[0]
    img = cv2.imread(f)
    t0 = time.time()
    res = svc.predict(
        image_np=img,
        enhancement_mode='auto',
        weather_condition='auto',
        use_tiling=True,
        profile='balanced',
        filename_hint=f
    )
    elap = (time.time() - t0) * 1000
    total_time += elap
    total_dets += res['object_count']
    total_tiny += res['size_counts']['tiny']
    enh_ms = res['timings_ms']['enhancement']
    inf_ms = res['timings_ms']['inference']
    oc = res['object_count']
    tc = res['size_counts']['tiny']
    ew = res['estimated_weather']
    weather_stats[w] = {
        'total_ms': round(elap, 1),
        'enh_ms': enh_ms,
        'inf_ms': inf_ms,
        'dets': oc,
        'tiny': tc,
        'weather': ew
    }
    print(f"[{w.upper():5s}] Total: {elap:6.1f}ms (Enh: {enh_ms:5.1f}ms, Inf: {inf_ms:6.1f}ms) | Dets: {oc:2d} (Tiny: {tc:2d}) | Weather: {ew}")

avg_time = total_time / max(1, len(weather_stats))
print(f"\n=== SUMMARY: {total_time:.1f}ms across {len(weather_stats)} HD images | Average: {avg_time:.1f}ms/image | Total Dets: {total_dets} (Tiny: {total_tiny}) ===")
