"""Dedektör parametre duyarlılığı ve leave-one-image-out (LOO) doğrulaması.

Etiketli görüntü sayısı çok az olduğunda parametreleri hepsi üzerinde seçip aynı görüntülerde raporlamak
iyimser (aşırı uyumlu) bir sonuç verir. Bu betik her görüntü için parametreleri DİĞER görüntülerde seçer ve
seçileni dışarıda bırakılan görüntüde sınar; toplam (TP/FP/FN) bu "dışarıda" sonuçlardan hesaplanır.
Ayrıca tüm ızgaranın F1 dağılımını (duyarlılık) ve seçilen parametrelerin turlar arası kararlılığını yazar.

  python scripts/tune_detector_loo.py --images ../data/samples --truth ../data/samples/ground_truth.json --out ../data/loo_result.json
"""
import argparse
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.services.classical_detector import ClassicalPersonDetector  # noqa: E402
from app.services.image_processing import to_gray  # noqa: E402
from scripts.evaluate_detector import match  # noqa: E402

GRID = {
    "min_final": (0.55, 0.60, 0.65, 0.70),
    "w_support": (0.35, 0.50, 0.65),
    "pad": ((0.0, 0.0), (0.10, 0.05), (0.15, 0.08), (0.20, 0.10)),
}


def f1(rows, names):
    tp = sum(rows[n][0] for n in names)
    fp = sum(rows[n][1] for n in names)
    fn = sum(rows[n][2] for n in names)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--out")
    args = ap.parse_args()

    truth = {k: v for k, v in json.load(open(args.truth, encoding="utf-8")).items() if not k.startswith("_")}
    gray = {}
    for name in sorted(truth):
        img = cv2.imread(str(Path(args.images) / name), cv2.IMREAD_UNCHANGED)
        if img is not None:
            gray[name] = to_gray(img)
    names = sorted(gray)
    if len(names) < 3:
        sys.exit("LOO için en az 3 etiketli görüntü gerekir.")

    results = {}
    cells = list(itertools.product(GRID["min_final"], GRID["w_support"], GRID["pad"]))
    for mf, ws, (px, py) in cells:
        det = ClassicalPersonDetector({"min_final": mf, "w_support": ws, "pad_x": px, "pad_y": py})
        results[(mf, ws, px, py)] = {
            n: match([dict(b) for b in det.detect(gray[n])], truth[n], args.iou) for n in names}

    tot, chosen = [0, 0, 0], []
    for held in names:
        train = [n for n in names if n != held]
        best = max(results, key=lambda k: (f1(results[k], train), -abs(k[0] - 0.60)))
        tot = [a + b for a, b in zip(tot, results[best][held])]
        chosen.append({"held_out": held, "params": list(best)})
    tp, fp, fn = tot
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    loo = {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 3), "recall": round(r, 3),
           "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0}
    all_f1 = sorted(f1(results[k], names) for k in results)
    resub_key = max(results, key=lambda k: f1(results[k], names))
    out = {
        "loo_summary": loo,
        "resubstitution_best": {"params": list(resub_key), "f1": round(f1(results[resub_key], names), 3)},
        "grid_f1": {"cells": len(all_f1), "min": round(all_f1[0], 3), "median": round(all_f1[len(all_f1) // 2], 3),
                    "max": round(all_f1[-1], 3)},
        "selected_params_per_fold": chosen,
        "most_common_selected": list(Counter(tuple(c["params"]) for c in chosen).most_common(1)[0][0]),
        "grid": {k: list(v) if not isinstance(v[0], tuple) else [list(x) for x in v] for k, v in GRID.items()},
        "note": "LOO: parametreler 9 görüntüde seçilip dışarıdaki görüntüde sınandı. Örneklem küçük ve tek kaynaklı.",
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
