"""breathing_methods birim testleri.

NOT: Bu testlerdeki sinyaller SENTETİKTİR ve yalnızca algoritmaların matematiksel doğruluğunu ve
yöntemsel tuzakları (seçim yanlılığı) sınar. Gerçek termal kamera verisiyle başarım kanıtı DEĞİLDİR
(gerçek doğrulama: scripts/breathing_methods_compare.py, LCAS veri seti).
"""
import numpy as np
import pytest

from app.services.breathing_methods import (
    apply_coherent_weights, band_power_fraction, block_decimate, block_means, consensus_rate,
    estimate_rate, fit_coherent_weights, rate_autocorr, rate_welch, rate_zero_cross, regress_common_mode,
    repair_steps, robust_estimator, summarize_windows,
)

FPS = 26.7


def _sine(rate_per_min=15.0, seconds=40.0, fps=FPS, amp=0.3, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * fps)) / fps
    return t, amp * np.sin(2 * np.pi * rate_per_min / 60.0 * t) + noise * rng.standard_normal(len(t))


def test_repair_steps_removes_jumps_and_keeps_breathing():
    t, clean = _sine(noise=0.03)
    stepped = clean.copy()
    stepped[int(15 * FPS):] += 1.2
    stepped[int(30 * FPS):] -= 1.0
    repaired, counts = repair_steps(stepped, min_jump=0.3)
    assert int(counts[0]) == 2
    # Basamaklar giderilmiş: onarılmış seri, temiz seriye (sabit ofset hariç) yakın.
    err = (repaired - repaired.mean()) - (clean - clean.mean())
    assert float(np.std(err)) < 0.05
    # Basamaksız seri bozulmaz.
    same, c0 = repair_steps(clean, min_jump=0.3)
    assert int(c0[0]) == 0 and np.allclose(same, clean)


def test_repair_steps_handles_matrix_and_short_input():
    x = np.zeros((200, 3))
    x[100:, 1] += 2.0
    _, counts = repair_steps(x, min_jump=0.5)
    assert counts.tolist() == [0, 1, 0]
    out, c = repair_steps(np.array([1.0, 2.0]))
    assert out.shape == (2,) and int(c[0]) == 0


@pytest.mark.parametrize("rate", [10.0, 15.0, 22.0])
def test_rate_estimators_recover_known_rate(rate):
    _, x = _sine(rate_per_min=rate, seconds=60.0)
    xd, fd = block_decimate(x, FPS)
    for fn in (rate_welch, rate_autocorr, rate_zero_cross):
        est = fn(xd, fd)["rate_per_min"]
        assert est is not None and abs(est - rate) < 1.0, (fn.__name__, est)
    info = estimate_rate(x, FPS)
    assert info["status"] == "ok" and info["consensus"]["agreed"]
    assert abs(info["consensus"]["rate_per_min"] - rate) < 1.0


def test_estimate_rate_rejects_invalid_and_short_signal():
    assert estimate_rate([1.0, np.nan, 2.0], FPS)["status"] == "insufficient_data"
    assert estimate_rate(np.random.default_rng(0).standard_normal(int(5 * FPS)), FPS)["status"] == "insufficient_data"


def test_consensus_rate_logic():
    assert consensus_rate([15.0, 15.6, 14.8])["agreed"]
    assert consensus_rate([15.0, 30.0, None])["agreed"] is False
    c = consensus_rate([15.0, 15.5, 40.0])
    assert c["agreed"] and c["n_agree"] == 2 and 15.0 <= c["rate_per_min"] <= 15.5
    assert consensus_rate([15.0, None, None])["agreed"] is False


def test_common_mode_regression_removes_shared_drift():
    rng = np.random.default_rng(1)
    t = np.arange(int(60 * FPS)) / FPS
    drift = 0.4 * np.sin(2 * np.pi * 0.05 * t) + 0.05 * rng.standard_normal(len(t))  # ortak kayma
    breath = 0.2 * np.sin(2 * np.pi * 0.25 * t)
    x = breath + 1.0 * drift
    cleaned = regress_common_mode(x, drift, FPS)
    assert np.std(cleaned - breath) < np.std(x - breath) * 0.5


def test_consensus_gate_never_adds_false_positives_and_steps_are_bounded():
    """Hiç solunum yokken (gürültü + rastgele sürüklenme + tek basamak):

    * Uzlaşı kapısı yalnızca algılamaları eler; hiçbir zaman yenisini eklemez.
    * Yanlış pozitif oranı sınırlı kalır. Ölçülen (400 deneme, bu gürültü modeli): 40 sn ≈ %5, 60 sn ≈ %5.
      Mevcut algılayıcı basamak varken hiç algılamaz (%0) ama basamaksız kayıtta bu modelde 40 sn'de ≈ %12
      yanlış pozitif verir; bu sayılar gerçek kamera gürültüsü için başarım değildir.
    """
    gated, ungated = robust_estimator(True, 0.3, True), robust_estimator(True, 0.3, False)
    rng = np.random.default_rng(7)
    n, trials, hit_g, hit_u = int(40 * FPS), 150, 0, 0
    for _ in range(trials):
        x = 0.1 * rng.standard_normal(n) + np.cumsum(rng.standard_normal(n)) * 0.02
        x[rng.integers(n // 4, 3 * n // 4):] += rng.choice([-1.2, 1.2])
        g = gated(x.tolist(), FPS)["status"] == "periodic_signal_detected"
        u = ungated(x.tolist(), FPS)["status"] == "periodic_signal_detected"
        assert not (g and not u)
        hit_g, hit_u = hit_g + g, hit_u + u
    assert hit_g <= hit_u
    assert hit_g / trials <= 0.12


def test_steps_blind_the_baseline_detector_but_not_the_repaired_one():
    """Temiz solunum + 1 °C'lik basamaklar: mevcut algılayıcı kaçırır, basamak onarımlı olan yakalar."""
    from app.services.vital_signs import VitalSignsService
    plain = VitalSignsService().analyze_temperature_series
    repaired = robust_estimator(True, 0.3, True)
    missed_plain = caught_robust = 0
    for seed in range(10):
        _, x = _sine(rate_per_min=15.0, seconds=60.0, amp=0.15, noise=0.08, seed=seed)
        x[int(15 * FPS):] += 1.2
        x[int(40 * FPS):] -= 1.0
        missed_plain += plain(x.tolist(), FPS)["status"] != "periodic_signal_detected"
        caught_robust += repaired(x.tolist(), FPS)["status"] == "periodic_signal_detected"
    assert missed_plain >= 8 and caught_robust >= 8


def test_robust_estimator_detects_clean_breathing_through_steps():
    t, x = _sine(rate_per_min=16.0, seconds=60.0, amp=0.25, noise=0.06, seed=5)
    x[int(20 * FPS):] += 1.3
    x[int(45 * FPS):] -= 1.1
    res = robust_estimator(steps=True, min_jump=0.3)(x.tolist(), FPS)
    assert res["status"] == "periodic_signal_detected"
    assert abs(res["details"]["respiratory_band_rate_per_min"] - 16.0) < 1.5
    assert res["finding"]


def _cube(n=int(60 * FPS), th=10, tw=12, tile=(4, 5), rate=15.0, amp=0.25, noise=0.08, seed=0, steps=True):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / FPS
    cube = 30.0 + noise * rng.standard_normal((n, th, tw))
    cube[:, 3:8, 3:9] += 4.0                                         # sıcak "baş" bölgesi
    cube[:, tile[0], tile[1]] += amp * np.sin(2 * np.pi * rate / 60.0 * t)
    if steps:                                                         # tüm görüntüyü etkileyen ani kayma
        cube[int(22 * FPS):] += 1.2
        cube[int(41 * FPS):] -= 1.0
    return cube.astype(np.float32)


def test_band_power_map_and_coherent_series_find_the_breathing_tile():
    cube = _cube()
    frac = band_power_fraction(cube, FPS, min_jump=0.4)
    assert np.unravel_index(np.argmax(frac), frac.shape) == (4, 5)
    half = cube.shape[0] // 2
    fit = fit_coherent_weights(cube[:half], FPS, top_k=6, min_jump=0.4)
    assert 4 * cube.shape[2] + 5 in fit["idx"].tolist()
    series = apply_coherent_weights(cube[half:], fit, min_jump=0.4)
    info = estimate_rate(series, FPS, steps=False)
    assert info["consensus"]["agreed"] and abs(info["consensus"]["rate_per_min"] - 15.0) < 1.5


def test_selection_bias_is_real_and_cross_fitting_removes_it():
    """Gürültü küpünde aynı veriden seçim, bant gücünü şişirir; ayrı parçadan seçim şişirmez."""
    n_trials, snr_in, snr_cross = 12, [], []
    for seed in range(n_trials):
        cube = _cube(amp=0.0, steps=False, seed=100 + seed, n=int(80 * FPS))
        half = cube.shape[0] // 2
        a, b = cube[:half], cube[half:]
        # Aynı veriden seç ve sına (dairesel)
        fit_in = fit_coherent_weights(b, FPS, top_k=6)
        s_in = apply_coherent_weights(b, fit_in)
        # Diğer yarıdan seç, b'de sına (çapraz)
        fit_x = fit_coherent_weights(a, FPS, top_k=6)
        s_x = apply_coherent_weights(b, fit_x)
        snr_in.append(estimate_rate(s_in, FPS, steps=False)["welch"]["snr_db"])
        snr_cross.append(estimate_rate(s_x, FPS, steps=False)["welch"]["snr_db"])
    assert np.nanmean(snr_in) > np.nanmean(snr_cross) + 1.0


def test_block_means_matches_manual_average():
    rng = np.random.default_rng(0)
    frames = rng.integers(1000, 1400, size=(5, 8, 12)).astype(np.uint16)
    out = block_means(frames, tile=4, convert=lambda a: (a - 1000) / 10.0)
    manual = (frames[:, :4, :4].astype(np.float64).mean(axis=(1, 2)) - 1000) / 10.0
    assert out.shape == (5, 2, 3) and np.allclose(out[:, 0, 0], manual, atol=1e-4)


def test_summarize_windows_fields():
    wins = [
        {"detected": True, "abs_error_per_min": 1.0}, {"detected": False, "abs_error_per_min": 8.0},
        {"detected": False, "abs_error_per_min": None},
    ]
    s = summarize_windows(wins, tolerance_per_min=3.0)
    assert s["windows_total"] == 3 and s["windows_with_reference"] == 2
    assert s["detection_rate"] == 0.5 and s["within_tolerance_fraction"] == 0.5
