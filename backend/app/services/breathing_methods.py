"""Solunum analizi için alternatif klasik sinyal işleme yöntemleri (yapay zekâ / makine öğrenmesi YOKTUR).

Neden: sabit ROI ortalaması + Welch zinciri, LCAS kayıtlarında referansı yakalayamadı (bkz. README).
Gözlenen iki sorun: (1) 1–1,5 °C'lik ani basamaklar (kamera kayması / yeniden kalibrasyon olabilir),
(2) "en sıcak bileşen" ROI'sinin solunumla bağlı bölgeyi (burun çevresi) bulamaması.

Bu modül şunları sağlar (hepsi NumPy/SciPy):
  * repair_steps          : ani basamakları, birinci farkta MAD tabanlı aykırı sıçramaları kırparak giderir
  * regress_common_mode   : tüm görüntüyü etkileyen ortak kaymayı (arka plan serisi) doğrusal olarak çıkarır
  * block_decimate        : blok ortalamasıyla ~4 Hz'e indirger (gürültü ve işlem yükü düşer)
  * rate_welch / rate_autocorr / rate_zero_cross : birbirinden bağımsız üç hız kestirimi
  * consensus_rate        : kestirimlerin uyumu; uyumsuzsa sonuç "belirsiz"dir
  * band_power_fraction   : piksel/karo başına solunum bandı güç oranı haritası (adımlar onarıldıktan sonra)
  * fit_coherent_weights / apply_coherent_weights : en tutarlı karoların faz hizalı ağırlıklı ortalaması

SEÇİM YANLILIĞI UYARISI: ROI/piksel/işaret seçimi, sınanan sinyalle AYNI veriden yapılırsa gürültüden bile
"solunum bandı tepesi" üretilir (dairesel analiz). `fit_*` işlevleri bu yüzden ayrı bir veri parçasında
(örn. kaydın diğer yarısı) çalıştırılmalı, `apply_*` ise sınanan parçaya uygulanmalıdır
(bkz. scripts/breathing_methods_compare.py, tests/test_breathing_methods.py).

Bu yöntemler gerçek LCAS kaydında DOĞRULANMAMIŞTIR; yalnızca birim testleriyle matematiksel doğrulukları
sınanmıştır. Sonuçlar nefes alındığının ya da yaşamın kanıtı değildir.
"""
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import butter, detrend, sosfiltfilt

from app.services.vital_signs import VitalSignsService, with_finding

RESP_BAND = (0.10, 0.70)  # Hz (6–42 nefes/dk)


# --------------------------------------------------------------------------
# Ön işleme
# --------------------------------------------------------------------------
def repair_steps(x: np.ndarray, k: float = 5.0, min_jump: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Ani basamakları giderir. `x` (n,) ya da (n, m); zaman ekseni 0.

    Birinci farkta, ortancadan `k` * (MAD * 1,4826) ve `min_jump` değerinin ikisinden de büyük sapmalar
    "sıçrama" sayılır; sıçrama yerine ortanca fark konur ve seri kümülatif toplamla yeniden kurulur.
    Yavaş (solunum benzeri) değişimlerin birinci farkı küçük olduğundan korunur.
    Döndürür: (onarılmış seri, sütun başına sıçrama sayısı).
    """
    arr = np.asarray(x, dtype=np.float64)
    one_d = arr.ndim == 1
    if one_d:
        arr = arr[:, None]
    if arr.shape[0] < 3:
        return (arr[:, 0] if one_d else arr).copy(), np.zeros(arr.shape[1], dtype=int)
    d = np.diff(arr, axis=0)
    med = np.median(d, axis=0, keepdims=True)
    mad = np.median(np.abs(d - med), axis=0, keepdims=True) * 1.4826
    thr = np.maximum(k * mad, max(min_jump, 1e-9))
    big = np.abs(d - med) > thr
    d_fixed = np.where(big, med, d)
    out = np.vstack([arr[:1], arr[:1] + np.cumsum(d_fixed, axis=0)])
    counts = big.sum(axis=0)
    return (out[:, 0], counts) if one_d else (out, counts)


def block_decimate(x: np.ndarray, fps: float, target_hz: float = 4.0) -> Tuple[np.ndarray, float]:
    """Zaman ekseninde (0) blok ortalaması alarak ~`target_hz`'e indirger. Döndürür: (seri, yeni fps)."""
    arr = np.asarray(x, dtype=np.float64)
    factor = max(1, int(round(fps / target_hz)))
    if factor == 1:
        return arr, float(fps)
    n = (arr.shape[0] // factor) * factor
    blocks = arr[:n].reshape(n // factor, factor, *arr.shape[1:])
    return blocks.mean(axis=1), float(fps) / factor


def bandpass(x: np.ndarray, fps: float, band: Tuple[float, float] = RESP_BAND, order: int = 2) -> np.ndarray:
    """Sıfır fazlı Butterworth bant geçiren (zaman ekseni 0). Seri çok kısaysa ValueError."""
    nyq = fps / 2.0
    lo, hi = band[0] / nyq, min(band[1], 0.9 * nyq) / nyq
    if not 0 < lo < hi < 1:
        raise ValueError("Bant, örnekleme hızına göre geçersiz")
    sos = butter(order, [lo, hi], btype="band", output="sos")
    return sosfiltfilt(sos, np.asarray(x, dtype=np.float64), axis=0)


def regress_common_mode(x: np.ndarray, reference: np.ndarray, fps: float,
                        band: Tuple[float, float] = (0.03, 1.5)) -> np.ndarray:
    """`x`'ten `reference` (örn. arka plan ortalaması) ile ortak hareketi çıkarır.

    Katsayı yalnızca `band` içinde (bant geçirilmiş seriler üzerinden, en küçük kareler) bulunur; böylece
    çok yavaş sürüklenmeler katsayıyı belirlemez. Katsayı negatif/aşırı çıkabilir; sınırlama yapılmaz.
    """
    x = np.asarray(x, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    xb, rb = bandpass(x, fps, band), bandpass(ref, fps, band)
    denom = float(np.dot(rb, rb))
    if denom <= 1e-18:
        return x.copy()
    beta = float(np.dot(xb, rb)) / denom
    return x - beta * (ref - ref.mean())


# --------------------------------------------------------------------------
# Hız kestirimleri (birbirinden bağımsız üç yaklaşım)
# --------------------------------------------------------------------------
def _parabolic(y: np.ndarray, i: int) -> float:
    """y[i] çevresinde parabolik ara değerleme; tepe konumu (kesirli indeks)."""
    if i <= 0 or i >= len(y) - 1:
        return float(i)
    a, b, c = y[i - 1], y[i], y[i + 1]
    denom = a - 2 * b + c
    return float(i) if abs(denom) < 1e-18 else float(i + 0.5 * (a - c) / denom)


def rate_welch(x: np.ndarray, fps: float, band: Tuple[float, float] = RESP_BAND,
               min_cycles: float = 3.0) -> Dict[str, Optional[float]]:
    """Hann pencereli, sıfır-dolgulu periyodogramdan baskın solunum hızı ve tepe/arka plan oranı (dB)."""
    x = detrend(np.asarray(x, dtype=np.float64), type="linear")
    n = len(x)
    duration = n / fps
    lo = max(band[0], min_cycles / duration)
    if n < 8 or lo >= band[1] or np.std(x) < 1e-12:
        return {"rate_per_min": None, "snr_db": None}
    nfft = int(2 ** np.ceil(np.log2(n * 8)))
    spec = np.abs(np.fft.rfft(x * np.hanning(n), nfft)) ** 2
    freqs = np.fft.rfftfreq(nfft, 1.0 / fps)
    in_band = (freqs >= lo) & (freqs <= band[1])
    if not in_band.any():
        return {"rate_per_min": None, "snr_db": None}
    idx = np.where(in_band)[0]
    peak = int(idx[np.argmax(spec[idx])])
    df = float(freqs[1] - freqs[0])
    peak_pos = _parabolic(np.log(spec + 1e-300), peak) if 0 < peak < len(spec) - 1 else float(peak)
    peak_f = float(np.clip(peak_pos * df, lo, band[1]))
    near = np.abs(freqs - freqs[peak]) <= 0.03
    ref_range = (freqs >= 0.05) & (freqs <= min(1.5, 0.9 * fps / 2.0)) & ~(np.abs(freqs - freqs[peak]) <= 0.08)
    if not ref_range.any() or spec[ref_range].mean() <= 0:
        return {"rate_per_min": 60.0 * peak_f, "snr_db": None}
    snr = 10.0 * np.log10(spec[near].mean() / max(float(np.median(spec[ref_range])), 1e-300))
    return {"rate_per_min": 60.0 * peak_f, "snr_db": float(snr)}


def rate_autocorr(x: np.ndarray, fps: float, band: Tuple[float, float] = RESP_BAND,
                  min_cycles: float = 3.0) -> Dict[str, Optional[float]]:
    """Bant geçirilmiş serinin özilinti (ACF) en büyük tepesinden periyot; hız = 60 / periyot."""
    n = len(x)
    duration = n / fps
    lo = max(band[0], min_cycles / duration)
    if lo >= band[1]:
        return {"rate_per_min": None, "strength": None}
    try:
        xb = bandpass(x, fps, (lo, band[1]))
    except ValueError:
        return {"rate_per_min": None, "strength": None}
    xb = xb - xb.mean()
    if np.std(xb) < 1e-12:
        return {"rate_per_min": None, "strength": None}
    nfft = int(2 ** np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(xb, nfft)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf = acf / acf[0]
    lag_min, lag_max = int(np.ceil(fps / band[1])), min(n - 2, int(np.floor(fps / lo)))
    if lag_max <= lag_min + 1:
        return {"rate_per_min": None, "strength": None}
    seg = acf[lag_min:lag_max + 1]
    peaks = [i for i in range(1, len(seg) - 1) if seg[i] >= seg[i - 1] and seg[i] > seg[i + 1]]
    if not peaks:
        return {"rate_per_min": None, "strength": None}
    best = max(peaks, key=lambda i: seg[i])
    lag = lag_min + _parabolic(seg, best)
    return {"rate_per_min": 60.0 * fps / lag, "strength": float(seg[best])}


def rate_zero_cross(x: np.ndarray, fps: float, band: Tuple[float, float] = RESP_BAND,
                    min_cycles: float = 3.0, hysteresis: float = 0.15) -> Dict[str, Optional[float]]:
    """Bant geçirilmiş serinin histerezisli yukarı geçişleri; hız = ortanca aralıktan. `cv` aralık değişkenliğidir."""
    n = len(x)
    lo = max(band[0], min_cycles / (n / fps))
    if lo >= band[1]:
        return {"rate_per_min": None, "cv": None, "n_cycles": 0}
    try:
        xb = bandpass(x, fps, (lo, band[1]))
    except ValueError:
        return {"rate_per_min": None, "cv": None, "n_cycles": 0}
    sd = float(np.std(xb))
    if sd < 1e-12:
        return {"rate_per_min": None, "cv": None, "n_cycles": 0}
    up, armed, times = hysteresis * sd, False, []
    for i in range(1, n):
        if xb[i] < -up:
            armed = True
        if armed and xb[i - 1] < 0 <= xb[i]:
            frac = -xb[i - 1] / (xb[i] - xb[i - 1] + 1e-18)
            times.append((i - 1 + frac) / fps)
            armed = False
    if len(times) < 4:
        return {"rate_per_min": None, "cv": None, "n_cycles": max(0, len(times) - 1)}
    intervals = np.diff(times)
    return {"rate_per_min": float(60.0 / np.median(intervals)),
            "cv": float(np.std(intervals) / np.mean(intervals)), "n_cycles": len(intervals)}


def consensus_rate(rates: Sequence[Optional[float]], abs_tol: float = 1.5,
                   rel_tol: float = 0.12) -> Dict[str, Any]:
    """Kestirimlerin uyumu: ortancaya `max(abs_tol, rel_tol*ortanca)` içindeki kestirim sayısı.

    En az iki bağımsız yöntem uyuşuyorsa `agreed` doğrudur ve hız, uyuşanların ortalamasıdır.
    """
    valid = [float(r) for r in rates if r is not None and np.isfinite(r)]
    if len(valid) < 2:
        return {"agreed": False, "rate_per_min": None, "n_agree": len(valid), "n_valid": len(valid)}
    med = float(np.median(valid))
    tol = max(abs_tol, rel_tol * med)
    close = [r for r in valid if abs(r - med) <= tol]
    agreed = len(close) >= 2
    return {"agreed": agreed, "rate_per_min": round(float(np.mean(close)), 2) if agreed else None,
            "n_agree": len(close), "n_valid": len(valid)}


def estimate_rate(series: Sequence[float], fps: float, *, steps: bool = True, min_jump: float = 0.0,
                  reference: Optional[Sequence[float]] = None, target_hz: float = 4.0) -> Dict[str, Any]:
    """Tek bir seriden tüm hız kestirimleri ve uzlaşı. Ön işleme: basamak onarımı, (ops.) ortak hareket
    çıkarma, ~4 Hz'e indirgeme. `reference` ortak hareket için arka plan serisidir (aynı uzunlukta)."""
    x = np.asarray(series, dtype=np.float64)
    if x.ndim != 1 or not np.all(np.isfinite(x)) or fps <= 0:
        return {"status": "insufficient_data", "reason": "invalid_signal"}
    n_steps = 0
    if steps:
        x, counts = repair_steps(x, min_jump=min_jump)
        n_steps = int(counts[0] if np.ndim(counts) else counts)
    if reference is not None:
        ref = np.asarray(reference, dtype=np.float64)
        if len(ref) == len(x) and np.all(np.isfinite(ref)):
            if steps:
                ref, _ = repair_steps(ref, min_jump=min_jump)
            x = regress_common_mode(x, ref, fps)
    xd, fd = block_decimate(x, fps, target_hz)
    if len(xd) / fd < 10.0:
        return {"status": "insufficient_data", "reason": "too_short"}
    w, a, z = rate_welch(xd, fd), rate_autocorr(xd, fd), rate_zero_cross(xd, fd)
    cons = consensus_rate([w["rate_per_min"], a["rate_per_min"], z["rate_per_min"]])
    return {"status": "ok", "steps_repaired": n_steps, "welch": w, "autocorr": a, "zero_cross": z,
            "consensus": cons, "duration_s": round(len(xd) / fd, 2)}


# --------------------------------------------------------------------------
# Uzamsal: karo/piksel bazlı solunum bandı haritası ve tutarlı birleştirme
# --------------------------------------------------------------------------
def block_means(frames: np.ndarray, tile: int = 4, chunk: int = 200, convert=None) -> np.ndarray:
    """(n, h, w) kareleri tile x tile bloklarına ortalayıp (n, h//tile, w//tile) float32 döndürür.

    `convert`: ham değerden °C'ye işlev (örn. lambda a: (a - 1000) / 10); blok ortalamasından SONRA uygulanır
    (doğrusal olduğundan sonuç aynıdır, bellek daha azdır).
    """
    n, h, w = frames.shape
    th, tw = h // tile, w // tile
    out = np.empty((n, th, tw), dtype=np.float32)
    for s in range(0, n, chunk):
        blk = frames[s:s + chunk, :th * tile, :tw * tile].astype(np.float32)
        m = blk.reshape(len(blk), th, tile, tw, tile).mean(axis=(2, 4))
        out[s:s + chunk] = convert(m) if convert else m
    return out


def band_power_fraction(cube: np.ndarray, fps: float, band: Tuple[float, float] = RESP_BAND,
                        k: float = 5.0, min_jump: float = 0.0, target_hz: float = 4.0,
                        chunk_pixels: int = 2048) -> np.ndarray:
    """(n, th, tw) küpte her karonun solunum bandı güç oranını (band gücü / 0,03–1,5 Hz toplam güç) döndürür.

    Her karo için sıra: basamak onarımı → ~4 Hz'e blok indirgeme → doğrusal eğilim çıkarma → Hann'lı FFT.
    """
    n, th, tw = cube.shape
    flat = cube.reshape(n, th * tw)
    frac = np.zeros(th * tw, dtype=np.float64)
    for s in range(0, th * tw, chunk_pixels):
        x, _ = repair_steps(flat[:, s:s + chunk_pixels], k=k, min_jump=min_jump)
        x, fd = block_decimate(x, fps, target_hz)
        x = detrend(x, axis=0, type="linear")
        m = x.shape[0]
        spec = np.abs(np.fft.rfft(x * np.hanning(m)[:, None], axis=0)) ** 2
        freqs = np.fft.rfftfreq(m, 1.0 / fd)
        tot = (freqs >= 0.03) & (freqs <= min(1.5, 0.9 * fd / 2))
        inb = (freqs >= max(band[0], 3.0 / (m / fd))) & (freqs <= band[1])
        denom = spec[tot].sum(axis=0)
        frac[s:s + chunk_pixels] = np.where(denom > 0, spec[inb].sum(axis=0) / np.maximum(denom, 1e-300), 0.0)
    return frac.reshape(th, tw)


def fit_coherent_weights(cube: np.ndarray, fps: float, top_k: int = 16, warm_percentile: float = 70.0,
                         band: Tuple[float, float] = RESP_BAND, min_jump: float = 0.0,
                         target_hz: float = 4.0) -> Dict[str, Any]:
    """`cube` (BELİRLEME parçası) üzerinde en tutarlı solunum karolarını ve işaretlerini belirler.

    Karolar yalnızca sıcak bölgeden (ortalama kare ≥ `warm_percentile`) seçilir; en yüksek güç oranlı `top_k`
    karo alınır. İşaret/faz hizası, en yüksek güç oranlı karoyla bant geçirilmiş korelasyonun işaretidir.
    Döndürür: {"idx": (k,) düz karo indeksi, "weights": (k,) işaretli ağırlık, "frac_map": (th,tw)}.
    """
    n, th, tw = cube.shape
    frac = band_power_fraction(cube, fps, band, min_jump=min_jump, target_hz=target_hz)
    mean_frame = cube.mean(axis=0)
    warm = mean_frame >= np.percentile(mean_frame, warm_percentile)
    score = np.where(warm, frac, -1.0).ravel()
    k = int(min(top_k, np.count_nonzero(warm)))
    idx = np.argsort(score)[::-1][:k]
    flat = cube.reshape(n, th * tw)
    x, _ = repair_steps(flat[:, idx], min_jump=min_jump)
    x, fd = block_decimate(x, fps, target_hz)
    try:
        xb = bandpass(x, fd, band)
    except ValueError:
        xb = x - x.mean(axis=0)
    ref = xb[:, 0]
    signs = np.sign((xb * ref[:, None]).sum(axis=0))
    signs[signs == 0] = 1.0
    w = np.sqrt(np.maximum(frac.ravel()[idx], 1e-12))
    return {"idx": idx, "weights": signs * w / w.sum(), "frac_map": frac}


def apply_coherent_weights(cube: np.ndarray, fit: Dict[str, Any], min_jump: float = 0.0) -> np.ndarray:
    """Önceden belirlenmiş karo/işaret ağırlıklarını (başka bir veri parçasında) uygulayıp tek seri üretir.

    Her karo basamak onarımından geçirilir ve ortalaması çıkarılır; sonuç seviyesizdir (°C farkı).
    """
    n = cube.shape[0]
    flat = cube.reshape(n, -1)
    x, _ = repair_steps(flat[:, fit["idx"]], min_jump=min_jump)
    return (x - x.mean(axis=0)) @ fit["weights"]


def summarize_windows(windows: List[Dict[str, Any]], tolerance_per_min: float = 3.0) -> Dict[str, Any]:
    """Pencere listesinden özet ölçütler (validate_breathing özetiyle aynı alanlar)."""
    scored = [w for w in windows if w.get("abs_error_per_min") is not None]
    detected_scored = [w for w in scored if w["detected"]]
    errors = [w["abs_error_per_min"] for w in scored]
    return {
        "windows_total": len(windows),
        "windows_with_reference": len(scored),
        "windows_detected": sum(bool(w["detected"]) for w in windows),
        "detection_rate": round(len(detected_scored) / len(scored), 3) if scored else None,
        "mean_abs_error_per_min": round(float(np.mean(errors)), 2) if errors else None,
        "median_abs_error_per_min": round(float(np.median(errors)), 2) if errors else None,
        "within_tolerance_fraction": round(float(np.mean([e <= tolerance_per_min for e in errors])), 3) if errors else None,
        "tolerance_per_min": tolerance_per_min,
    }


def robust_estimator(steps: bool = True, min_jump: float = 0.2, require_consensus: bool = True):
    """`validate_breathing(estimator=...)` ile uyumlu, çok yöntemli bir kestirici üretir.

    Karar: (1) basamak onarımından sonra VitalSignsService'in (1/f arka plana karşı tepe) testi, VE
    (2) `require_consensus` iken Welch/ACF/sıfır geçişten en az ikisinin uyuşması. Bildirilen hız,
    uyuşma varsa uyuşanların ortalaması, yoksa Welch hızıdır (ölçüt hesabı için; karar "algılanmadı").
    `min_jump` °C cinsindendir (ham DN serileri için uygun değeri verin).
    """
    service = VitalSignsService()

    def run(series: Sequence[float], fps: float) -> Dict[str, Any]:
        x = np.asarray(series, dtype=np.float64)
        info = estimate_rate(x, fps, steps=steps, min_jump=min_jump)
        if info["status"] != "ok":
            return with_finding({"status": "insufficient_data", "message": "Analiz için yeterli veri yok.",
                                 "details": {}})
        repaired = repair_steps(x, min_jump=min_jump)[0] if steps else x
        base = service.analyze_temperature_series(repaired.tolist(), fps)
        details = dict(base.get("details") or {})
        cons = info["consensus"]
        rate = cons["rate_per_min"] if cons["agreed"] else info["welch"]["rate_per_min"]
        detected = base["status"] == "periodic_signal_detected" and (cons["agreed"] or not require_consensus)
        details.update({
            "respiratory_band_rate_per_min": None if rate is None else round(float(rate), 1),
            "method_rates_per_min": {k: (None if info[k]["rate_per_min"] is None else round(info[k]["rate_per_min"], 1))
                                     for k in ("welch", "autocorr", "zero_cross")},
            "consensus": cons, "steps_repaired": info["steps_repaired"],
            "algorithm": "step-repair+detrend+Welch/ACF/zero-cross consensus",
        })
        status = "periodic_signal_detected" if detected else (
            "not_detected" if base["status"] in ("periodic_signal_detected", "not_detected") else base["status"])
        return with_finding({"status": status, "message": base.get("message", ""), "details": details,
                             "limitations": base.get("limitations", [])})

    return run
