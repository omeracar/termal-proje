#!/usr/bin/env python3
"""Nefesle bağlı sinyalin NEREDE olduğunu gösterir: otomatik ROI ile en iyi kareleri aynı görüntüde çizer.

breathing_triggered.py ile aynı hesabı (aynı tohum, aynı kaydırma yöntemi) yapar; üstüne şunları ekler:
  * ROI kutusu ve en yüksek z'li 10 kare, ortalama kare üstünde işaretlenir.
  * p değerini belirleyen kare (en büyük genlikli kare) ayrıca işaretlenir; z listesinde olmayabilir.
  * Üç ayrı soru, aynı kaydırmalı boş dağılımla sınanır:
        1) tüm kareler   2) yalnızca ROI içindeki kareler   3) ROI ortalaması (tek sinyal)
    3. madde, ROI ortalamasından oran tahmin eden algılayıcının görebileceği şeye karşılık gelir.
  * Seçili karelerin ortalama eğrileri ayrı bir grafiğe çizilir.

Kullanım (backend/scripts/ içine koyun):
  python backend/scripts/breathing_locate.py \
      --npz data/validation/lcas/Jaime/kayit.npz \
      --reference /home/acar/Downloads/Ground_Truth/2016-11-22-14-39-46-Jaime_respiration.csv \
      --tile 4 --shuffles 1000 --out data/validation/lcas/Jaime/locate.png
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.services.breathing_validation import (  # noqa: E402
    auto_roi_from_mean, celsius_from_raw, parse_event_times,
)
from breathing_triggered import amplitude, tile_means, triggered_average  # noqa: E402


def p_value(observed_max, null_max):
    return (1 + int(np.sum(np.asarray(null_max) >= observed_max))) / (1 + len(null_max))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--tile", type=int, default=4)
    ap.add_argument("--pre", type=float, default=1.5)
    ap.add_argument("--post", type=float, default=3.5)
    ap.add_argument("--shuffles", type=int, default=1000)
    ap.add_argument("--roi", default="auto", help='"auto" ya da "x,y,w,h"')
    ap.add_argument("--scale", type=int, default=3, help="Çıktı görüntüsü büyütme katı")
    ap.add_argument("--out", required=True, help="Çıktı PNG; eğri grafiği ..._egriler.png olarak yazılır")
    ap.add_argument("--json", help="Özeti JSON olarak yaz")
    args = ap.parse_args()

    data = np.load(args.npz)
    raw, times = data["frames"], data["bag_time_s"]
    fps = 1.0 / float(np.median(np.diff(times)))
    pre, post = int(args.pre * fps), int(args.post * fps)
    height, width = raw.shape[1:]
    th, tw = height // args.tile, width // args.tile
    n_tiles = th * tw

    mean_raw = np.zeros(raw.shape[1:], dtype=np.float64)
    for i in range(0, len(raw), 200):
        mean_raw += raw[i:i + 200].sum(axis=0, dtype=np.float64)
    mean_c = celsius_from_raw(mean_raw / len(raw))
    roi = auto_roi_from_mean(mean_c) if args.roi == "auto" else tuple(int(v) for v in args.roi.split(","))
    rx, ry, rw, rh = roi

    tiles = tile_means(raw, args.tile)
    rr, cc = np.divmod(np.arange(n_tiles), tw)
    cx, cy = cc * args.tile + args.tile / 2, rr * args.tile + args.tile / 2
    in_roi = (cx >= rx) & (cx < rx + rw) & (cy >= ry) & (cy < ry + rh)
    if not in_roi.any():
        print("UYARI: ROI içinde hiç kare yok; ROI'yi kontrol edin:", roi)
        return 2
    # Son sütun: ROI ortalaması (oran tahmin eden bir algılayıcının göreceği tek sinyal)
    ext = np.hstack([tiles, tiles[:, in_roi].mean(axis=1, keepdims=True)])

    events = parse_event_times(Path(args.reference))
    curve, used = triggered_average(ext, times, events, pre, post)
    if curve is None:
        print("Yeterli olay yok:", used)
        return 2
    amp = amplitude(curve)
    print(f"Kare: {len(times)}, {fps:.1f} Hz, olay: {used}/{len(events)}, ROI (x,y,w,h): {roi}, ROI içi kare: {int(in_roi.sum())}/{n_tiles}")

    rng = np.random.default_rng(0)          # breathing_triggered.py ile aynı tohum ve yöntem
    span = times[-1] - times[0]
    null_amps = []
    for _ in range(args.shuffles):
        shift = rng.uniform(0.1 * span, 0.9 * span)
        shifted = times[0] + np.mod(events - times[0] + shift, span)
        c, _ = triggered_average(ext, times, np.sort(shifted), pre, post)
        null_amps.append(amplitude(c))
    null_amps = np.asarray(null_amps)
    amp_t, amp_roi_mean = amp[:n_tiles], amp[n_tiles]
    nul_t = null_amps[:, :n_tiles]
    mu, sd = nul_t.mean(axis=0), nul_t.std(axis=0) + 1e-9
    z = (amp_t - mu) / sd

    p_all = p_value(amp_t.max(), nul_t.max(axis=1))
    p_in = p_value(amp_t[in_roi].max(), nul_t[:, in_roi].max(axis=1))
    p_out = p_value(amp_t[~in_roi].max(), nul_t[:, ~in_roi].max(axis=1)) if (~in_roi).any() else float("nan")
    p_mean = p_value(amp_roi_mean, null_amps[:, n_tiles])
    floor = 1 / (1 + args.shuffles)

    lags = np.arange(-pre, post + 1) / fps
    k_max = int(np.argmax(amp_t))
    top = np.argsort(z)[::-1][:10]
    k_roi = int(np.flatnonzero(in_roi)[np.argmax(z[in_roi])])

    def describe(k):
        r, c = divmod(int(k), tw)
        j = int(np.argmax(np.abs(curve[:, k])))
        return {"x": c * args.tile, "y": r * args.tile, "in_roi": bool(in_roi[k]), "amplitude_c": round(float(amp_t[k]), 3),
                "z": round(float(z[k]), 2), "peak_lag_s": round(float(lags[j]), 2), "peak_sign": "+" if curve[j, k] > 0 else "-"}

    print(f"\nSınama (en küçük mümkün p = {floor:.4f}):")
    print(f"  tüm kareler            p = {p_all:.4f}   en büyük genlik {amp_t.max():.3f} °C")
    print(f"  yalnızca ROI içi       p = {p_in:.4f}   en büyük genlik {amp_t[in_roi].max():.3f} °C")
    print(f"  yalnızca ROI dışı      p = {p_out:.4f}   en büyük genlik {amp_t[~in_roi].max():.3f} °C")
    print(f"  ROI ortalaması (tek)   p = {p_mean:.4f}   genlik {amp_roi_mean:.3f} °C  (boş dağılım ort. {null_amps[:, n_tiles].mean():.3f})")
    d = describe(k_max)
    print(f"\np'yi belirleyen kare (en büyük genlik): {d}")
    print(f"z listesindeki ilk 10 kareden ROI içinde olan: {int(in_roi[top].sum())}/10")
    print("  sıra  (x,y)       ROI   genlik   z      gecikme  işaret")
    tops = []
    for n, k in enumerate(top, 1):
        d = describe(k)
        tops.append(d)
        print(f"  {n:>2}   ({d['x']:3d},{d['y']:3d})   {'evet' if d['in_roi'] else 'hayır':4s}  {d['amplitude_c']:.3f}   {d['z']:5.1f}  {d['peak_lag_s']:+.2f} s   {d['peak_sign']}")
    d_in = describe(k_roi)
    print(f"ROI içindeki en iyi kare (z'ye göre): {d_in}")

    # --- Görüntü: ortalama kare + z ısı haritası (yalnızca z>4) + işaretler
    s = args.scale
    gray = cv2.normalize(mean_c, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    base = cv2.resize(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    zi = np.clip(z.reshape(th, tw), -2, 12)
    heat = cv2.applyColorMap(((zi + 2) / 14 * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    heat = cv2.resize(heat, (tw * args.tile * s, th * args.tile * s), interpolation=cv2.INTER_NEAREST)
    mask = cv2.resize((zi > 4).astype(np.uint8), (tw * args.tile * s, th * args.tile * s), interpolation=cv2.INTER_NEAREST) > 0
    vis = base.copy()
    region = vis[:th * args.tile * s, :tw * args.tile * s]
    blend = cv2.addWeighted(region, 0.4, heat, 0.6, 0)
    region[mask] = blend[mask]
    cv2.rectangle(vis, (rx * s, ry * s), ((rx + rw) * s, (ry + rh) * s), (255, 255, 255), 2)
    cv2.putText(vis, "ROI", (rx * s + 4, ry * s + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    for n, k in enumerate(top, 1):
        r, c = divmod(int(k), tw)
        p0 = (c * args.tile * s, r * args.tile * s)
        cv2.rectangle(vis, p0, (p0[0] + args.tile * s, p0[1] + args.tile * s), (0, 255, 0), 1)
        cv2.putText(vis, str(n), (p0[0], max(10, p0[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1, cv2.LINE_AA)
    r, c = divmod(k_max, tw)
    p0 = (c * args.tile * s, r * args.tile * s)
    cv2.rectangle(vis, (p0[0] - 2, p0[1] - 2), (p0[0] + args.tile * s + 2, p0[1] + args.tile * s + 2), (255, 0, 255), 2)
    cv2.putText(vis, "max", (p0[0] + 14, p0[1] + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1, cv2.LINE_AA)
    cv2.imwrite(args.out, vis)

    # --- Eğriler
    egri = str(Path(args.out).with_suffix("")) + "_egriler.png"
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 3.8))
        ax.plot(lags, curve[:, n_tiles], "k", lw=2, label="ROI ortalaması")
        ax.plot(lags, curve[:, k_max], "m", lw=1.3, label="p'yi belirleyen kare")
        ax.plot(lags, curve[:, k_roi], "c", lw=1.3, label="ROI içindeki en iyi kare")
        for n, k in enumerate(top[:3], 1):
            ax.plot(lags, curve[:, k], lw=0.9, alpha=0.8, label=f"z sırası {n}")
        ax.axvline(0, color="k", ls=":")
        ax.set_xlabel("Nefes olayına göre zaman (s)")
        ax.set_ylabel("Ortalamaya göre sıcaklık (°C)")
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(egri, dpi=130)
    except Exception as exc:
        print("Eğri grafiği yazılamadı:", exc)

    if args.json:
        Path(args.json).write_text(json.dumps({
            "roi": list(roi), "events_used": used, "shuffles": args.shuffles, "p_floor": round(floor, 5),
            "p_all": p_all, "p_roi_tiles": p_in, "p_outside_roi": p_out, "p_roi_mean": p_mean,
            "roi_mean_amplitude_c": round(float(amp_roi_mean), 3),
            "max_amplitude_tile": describe(k_max), "best_in_roi": d_in, "top_by_z": tops,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nYazıldı: {args.out} ve {egri}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
