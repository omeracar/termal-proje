#!/usr/bin/env python3
"""LCAS kaydında solunum yöntemlerini aynı pencereler ve ölçütlerle yan yana karşılaştırır.

Önce rosbag'i dönüştürün:  python tools/lcas_rosbag_to_npz.py KAYIT.bag --out kayit.npz
Sonra:
  python scripts/breathing_methods_compare.py --npz kayit.npz --reference KISI_respiration.csv --out-dir sonuc/

Yöntemler (TÜMÜ raporlanır; en iyisini seçmek seçim yanlılığı yaratır, karar birkaç kişide tutarlı sonuca göre verilmeli):
  M0  sabit ROI ortalaması + mevcut algılayıcı (taban çizgisi; README'deki sonucu yeniden üretir)
  M1  M0 + basamak onarımı (uzlaşı kapısı yok)
  M2  M1 + üç yöntemli uzlaşı kapısı (Welch / özilinti / sıfır geçiş)
  M3  M2 + arka plan serisi çıkarma (ortak kamera kayması)
  M4  tutarlı karo birleştirme (kaydın diğer yarısında seçilir, bu yarıda sınanır) + M2
  M5  M4, uzlaşı kapısı olmadan

M4/M5'te karo ve işaret seçimi, sınanan yarıdan BAĞIMSIZ yarıda yapılır (çapraz-parça); aksi halde gürültüden bile
solunum bandı tepesi üretilir (bkz. tests/test_breathing_methods.py::test_selection_bias_is_real...).
Bu yöntemler gerçek LCAS kaydında henüz doğrulanmamıştır; çıktılar nefes ya da yaşam kanıtı değildir.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.services.breathing_methods import (  # noqa: E402
    apply_coherent_weights, block_means, fit_coherent_weights, regress_common_mode, repair_steps,
    robust_estimator, summarize_windows,
)
from app.services.breathing_validation import (  # noqa: E402
    auto_roi_from_mean, celsius_from_raw, parse_event_times, validate_breathing,
)


def roi_tile_mask(roi, tile, th, tw):
    x, y, w, h = roi
    cols = (np.arange(tw) * tile + tile / 2)
    rows = (np.arange(th) * tile + tile / 2)
    return ((rows[:, None] >= y) & (rows[:, None] < y + h) & (cols[None, :] >= x) & (cols[None, :] < x + w))


def evaluate(times, series, events, args, estimator=None):
    return validate_breathing(times, series, events, args.window, args.step, args.offset,
                              args.tolerance, estimator=estimator)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--roi", default="auto", help='"auto" ya da "x,y,w,h" (piksel)')
    ap.add_argument("--tile", type=int, default=4, help="Karo (blok) kenarı, piksel")
    ap.add_argument("--window", type=float, default=40.0)
    ap.add_argument("--step", type=float, default=20.0)
    ap.add_argument("--offset", type=float, default=0.0, help="Referans saatine eklenecek saniye")
    ap.add_argument("--tolerance", type=float, default=3.0)
    ap.add_argument("--min-jump", type=float, default=0.2, help="Basamak sayılacak en küçük sıçrama (°C)")
    ap.add_argument("--top-k", type=int, default=16, help="Tutarlı birleştirmede karo sayısı")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = np.load(args.npz)
    raw, times = data["frames"], np.asarray(data["bag_time_s"], dtype=np.float64)
    n = len(raw)
    fps = 1.0 / float(np.median(np.diff(times)))
    events = parse_event_times(Path(args.reference))
    print(f"Kare: {n}, {fps:.1f} Hz, referans nefes olayı: {len(events)}")

    cube = block_means(raw, args.tile, convert=lambda a: celsius_from_raw(a))
    _, th, tw = cube.shape
    mean_frame = cube.mean(axis=0)
    if args.roi == "auto":
        full_mean = celsius_from_raw(raw[:: max(1, n // 400)].astype(np.float64).mean(axis=0))
        roi = auto_roi_from_mean(full_mean)
    else:
        roi = tuple(int(v) for v in args.roi.split(","))
    in_roi = roi_tile_mask(roi, args.tile, th, tw)
    if not in_roi.any():
        print("UYARI: ROI içinde karo yok; ROI'yi kontrol edin:", roi)
        return 2
    roi_series = cube[:, in_roi].mean(axis=1).astype(np.float64)
    cold = mean_frame <= np.percentile(mean_frame, 30)
    background = cube[:, cold].mean(axis=1).astype(np.float64)
    print(f"ROI (x,y,w,h): {roi}; ROI karo sayısı: {int(in_roi.sum())}; arka plan karo sayısı: {int(cold.sum())}")
    _, steps_roi = repair_steps(roi_series, min_jump=args.min_jump)
    _, steps_bg = repair_steps(background, min_jump=args.min_jump)
    print(f"Onarılan basamak: ROI serisi {int(steps_roi[0])}, arka plan {int(steps_bg[0])}")

    gated = robust_estimator(True, args.min_jump, True)
    ungated = robust_estimator(True, args.min_jump, False)
    results, windows_out = {}, {}

    def record(name, res):
        results[name] = res["summary"]
        windows_out[name] = res["windows"]

    record("M0 sabit ROI + mevcut algılayıcı", evaluate(times, roi_series, events, args))
    record("M1 + basamak onarımı", evaluate(times, roi_series, events, args, ungated))
    record("M2 + uzlaşı kapısı", evaluate(times, roi_series, events, args, gated))
    record("M3 + arka plan çıkarma", evaluate(times, regress_common_mode(
        repair_steps(roi_series, min_jump=args.min_jump)[0], repair_steps(background, min_jump=args.min_jump)[0], fps),
        events, args, gated))

    # M4/M5: çapraz-parça tutarlı karo birleştirme
    half = n // 2
    folds = [(slice(0, half), slice(half, n)), (slice(half, n), slice(0, half))]  # (belirleme, sınama)
    merged = {"M4 tutarlı karo + uzlaşı (çapraz-parça)": (gated, []),
              "M5 tutarlı karo, kapısız (çapraz-parça)": (ungated, [])}
    fit_info = []
    for fit_sl, test_sl in folds:
        if (test_sl.stop - test_sl.start) / fps < args.window:
            print("UYARI: yarı kayıt pencereden kısa; M4/M5 atlandı")
            merged = {}
            break
        fit = fit_coherent_weights(cube[fit_sl], fps, top_k=args.top_k, min_jump=args.min_jump)
        series = apply_coherent_weights(cube[test_sl], fit, min_jump=args.min_jump)
        ys, xs = np.divmod(fit["idx"], tw)
        fit_info.append({"tiles_xy_px": [[int(x) * args.tile, int(y) * args.tile] for x, y in zip(xs, ys)],
                         "max_band_power_fraction": round(float(fit["frac_map"].max()), 3)})
        for name, (est, wins) in merged.items():
            res = validate_breathing(times[test_sl], series, events, args.window, args.step, args.offset,
                                     args.tolerance, estimator=est)
            wins.extend(res["windows"])
    for name, (_, wins) in merged.items():
        results[name] = summarize_windows(wins, args.tolerance)
        windows_out[name] = wins

    f = lambda v: "—" if v is None else str(v)
    print(f"\n{'yöntem':46s} {'alg.oranı':>9s} {'ort.hata/dk':>12s} {'±'+str(int(args.tolerance))+' içinde':>10s} {'pencere':>8s}")
    for name, s in results.items():
        print(f"{name:46s} {f(s['detection_rate']):>9s} {f(s['mean_abs_error_per_min']):>12s} "
              f"{f(s['within_tolerance_fraction']):>10s} {s['windows_with_reference']:>8d}")
    print("\nNot: tüm yöntemler raporlandı; yöntem seçimi tek kayda göre yapılmamalıdır.")
    (out_dir / "methods_compare.json").write_text(json.dumps(
        {"fps": round(fps, 2), "roi": list(roi), "tile": args.tile, "min_jump_c": args.min_jump,
         "steps_repaired": {"roi": int(steps_roi[0]), "background": int(steps_bg[0])},
         "coherent_fit": fit_info, "summary": results, "windows": windows_out},
        indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Yazıldı: {out_dir / 'methods_compare.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
