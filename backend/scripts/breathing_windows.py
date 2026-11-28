#!/usr/bin/env python3
"""Pencere pencere döküm: hangi pencerede hangi yapılandırma, neden başarılı/başarısız?

breathing_compare.py ile aynı dört seriyi kurar (A sabit, B sabit−arka plan, C baş takipli,
D baş takipli−arka plan) ve her pencere için referans hızı, her yapılandırmanın tahminini ve
pencere içindeki baş kaymasını yazar. Mevcut dosyalara dokunmaz.

  python backend/scripts/breathing_windows.py \
      --npz data/validation/lcas/Jaime/kayit.npz \
      --reference /home/acar/Downloads/Ground_Truth/2016-11-22-14-39-46-Jaime_respiration.csv \
      --roi 196,170,32,20 --json data/validation/lcas/Jaime/windows_nostril.json

Hücre: tahmin (nefes/dk).  * = algılandı (periyodik sinyal bulundu)   ✓ = referansa ±tolerans içinde
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.services.breathing_validation import (  # noqa: E402
    auto_roi_from_mean, celsius_from_raw, head_shifts, hot_track, parse_event_times,
    static_background_series, tracked_roi_series, validate_breathing,
)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--roi", default="auto", help='"auto" ya da "x,y,w,h"')
    ap.add_argument("--window", type=float, default=40.0)
    ap.add_argument("--step", type=float, default=20.0)
    ap.add_argument("--offset", type=float, default=0.0, help="Referans saatine eklenecek saniye")
    ap.add_argument("--tolerance", type=float, default=3.0)
    ap.add_argument("--json", help="Ayrıntıyı JSON olarak yaz")
    args = ap.parse_args()

    data = np.load(args.npz)
    raw, times = data["frames"], data["bag_time_s"]
    n = len(raw)
    fps = 1.0 / float(np.median(np.diff(times)))
    mean_raw = np.zeros(raw.shape[1:], dtype=np.float64)
    for i in range(0, n, 200):
        mean_raw += raw[i:i + 200].sum(axis=0, dtype=np.float64)
    roi = auto_roi_from_mean(celsius_from_raw(mean_raw / n)) if args.roi == "auto" else tuple(int(v) for v in args.roi.split(","))
    x, y, w, h = roi
    events = parse_event_times(Path(args.reference))
    print(f"Kare: {n}, {fps:.1f} Hz, ROI (x,y,w,h): {roi}, olay: {len(events)}, offset: {args.offset:+.2f} s")

    centers, ever_hot = hot_track(raw)
    shifts = head_shifts(centers)
    fixed = celsius_from_raw(raw[:, y:y + h, x:x + w].reshape(n, -1).mean(axis=1, dtype=np.float64))
    tracked = tracked_roi_series(raw, roi, shifts)
    bg = static_background_series(raw, ever_hot)
    bg_rel = bg - bg.mean()
    series = {"A": fixed, "B": fixed - bg_rel, "C": tracked, "D": tracked - bg_rel}

    results = {k: validate_breathing(times, v, events, args.window, args.step, args.offset, args.tolerance)
               for k, v in series.items()}
    t = times - times[0]

    print(f"\n{'pencere':>11s} {'ref/dk':>7s} {'baş(px)':>8s}   " + "  ".join(f"{k:>8s}" for k in series))
    rows = []
    for i, wd in enumerate(results["A"]["windows"]):
        m = (t >= wd["start_s"]) & (t < wd["end_s"])
        sh = shifts[m]
        head = float(max(np.nanmax(sh[:, j]) - np.nanmin(sh[:, j]) for j in (0, 1))) if m.any() and np.isfinite(sh).any() else float("nan")
        ref = wd["reference_per_min"]
        cells, per_cfg = [], {}
        for k in series:
            wk = results[k]["windows"][i]
            est, err = wk["estimated_per_min"], wk["abs_error_per_min"]
            ok = err is not None and err <= args.tolerance
            cells.append("       —" if est is None else f"{est:6.1f}{'*' if wk['detected'] else ' '}{'✓' if ok else ' '}")
            per_cfg[k] = {"estimated_per_min": est, "abs_error_per_min": err, "detected": wk["detected"],
                          "within_tolerance": bool(ok), "peak_to_trend_db": wk["peak_to_trend_db"]}
        print(f"{wd['start_s']:5.0f}-{wd['end_s']:<4.0f}s {('—' if ref is None else f'{ref:.1f}'):>7s} {head:8.1f}   " + "  ".join(cells))
        rows.append({"start_s": wd["start_s"], "end_s": wd["end_s"], "reference_per_min": ref,
                     "head_shift_ptp_px": None if np.isnan(head) else round(head, 1), "configs": per_cfg})
    print("\n* algılandı   ✓ referansa ±%.1f/dk içinde   baş(px): penceredeki en büyük baş kayması (x ya da y)" % args.tolerance)

    if args.json:
        Path(args.json).write_text(json.dumps({"roi": list(roi), "fps": round(fps, 2), "offset_s": args.offset,
                                               "tolerance_per_min": args.tolerance, "windows": rows},
                                              indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Yazıldı: {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
