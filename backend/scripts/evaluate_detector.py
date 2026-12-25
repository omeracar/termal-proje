"""Evaluate classical or YOLO detection against JSON or the saved YOLO validation split.

Examples (run from backend/):
  python scripts/evaluate_detector.py --dataset ../data/yolo_dataset --split val --backend yolo
  python scripts/evaluate_detector.py --images ../data/samples --truth ../data/samples/ground_truth.json --backend classical
  python scripts/evaluate_detector.py --dataset ../data/yolo_dataset --split val --backend classical --vis ../eval_vis

Metrics: Precision, Recall, F1, IoU and mean processing time. Evaluation images
must not be used for training if the reported metrics are to estimate generalization.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.services.classical_detector import LEGACY_PARAMS, ClassicalPersonDetector  # noqa: E402
from app.services.image_processing import ImageProcessingService  # noqa: E402


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = min(ax + aw, bx + bw) - max(ax, bx)
    ih = min(ay + ah, by + bh) - max(ay, by)
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / float(aw * ah + bw * bh - inter)


def match_details(pred, truth, thr):
    """Greedy one-to-one matching by descending prediction score."""
    used = set()
    tp_idx = []
    order = sorted(range(len(pred)), key=lambda i: pred[i]["score"], reverse=True)
    for pi in order:
        p = pred[pi]
        box = (p["x"], p["y"], p["w"], p["h"])
        best, best_i = 0.0, -1
        for i, target in enumerate(truth):
            if i in used:
                continue
            overlap = iou(box, tuple(target))
            if overlap > best:
                best, best_i = overlap, i
        if best >= thr:
            used.add(best_i)
            tp_idx.append(pi)
    return tp_idx, [i for i in range(len(truth)) if i not in used]


def match(pred, truth, thr):
    """Return (TP, FP, FN)."""
    tp_idx, fn_idx = match_details(pred, truth, thr)
    return len(tp_idx), len(pred) - len(tp_idx), len(fn_idx)


def draw_vis(image, pred, truth, thr):
    """TP green, FP red, FN yellow."""
    if image.ndim == 2:
        vis = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        vis = image[:, :, :3].copy()
    if vis.dtype != "uint8":
        vis = cv2.normalize(vis, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")
    tp_idx, fn_idx = match_details(pred, truth, thr)
    tp_set = set(tp_idx)
    for i, item in enumerate(pred):
        color = (0, 200, 0) if i in tp_set else (0, 0, 255)
        cv2.rectangle(vis, (item["x"], item["y"]),
                      (item["x"] + item["w"], item["y"] + item["h"]), color, 2)
    for i in fn_idx:
        x, y, w, h = truth[i]
        cv2.rectangle(vis, (int(x), int(y)), (int(x + w), int(y + h)), (0, 215, 255), 2)
    return vis


def read_yolo_truth(label_path: Path, width: int, height: int):
    """Convert normalized YOLO labels to pixel xywh boxes."""
    boxes = []
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
        values = line.split()
        if not values:
            continue
        if len(values) != 5:
            raise ValueError(f"{label_path}:{line_number}: YOLO etiketi 5 alan içermeli")
        class_id, cx, cy, bw, bh = values
        if int(class_id) != 0:
            continue
        cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
        if not all(0.0 <= value <= 1.0 for value in (cx, cy, bw, bh)) or bw <= 0 or bh <= 0:
            raise ValueError(f"{label_path}:{line_number}: YOLO kutusu geçersiz")
        x = max(0, int(round((cx - bw / 2) * width)))
        y = max(0, int(round((cy - bh / 2) * height)))
        x2 = min(width, int(round((cx + bw / 2) * width)))
        y2 = min(height, int(round((cy + bh / 2) * height)))
        if x2 > x and y2 > y:
            boxes.append([x, y, x2 - x, y2 - y])
    return boxes


def main():
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", help="JSON etiketleriyle kullanılacak görüntü klasörü")
    parser.add_argument("--truth", help="Piksel xywh kutularını içeren ground_truth.json")
    parser.add_argument("--dataset", help="data/yolo_dataset kökü; train/val klasörlerini kullanır")
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--backend", choices=("yolo", "classical"),
                        default=os.getenv("DETECTOR_BACKEND", "yolo"))
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--out", help="Sonuçları JSON olarak kaydet")
    parser.add_argument("--vis", help="TP/FP/FN görsellerinin yazılacağı klasör")
    parser.add_argument("--legacy", action="store_true", help="Klasik dedektörün v1 parametreleriyle A/B karşılaştırması")
    parser.add_argument("--exclude", nargs="*", default=[], help="Ölçüm dışında bırakılacak görüntü adları")
    args = parser.parse_args()

    if not 0.0 < args.iou <= 1.0:
        parser.error("--iou 0 ile 1 arasında olmalı")
    json_mode = bool(args.images and args.truth and not args.dataset)
    dataset_mode = bool(args.dataset and not args.images and not args.truth)
    if not (json_mode or dataset_mode):
        parser.error("JSON modu için --images ve --truth; YOLO kümesi için yalnızca --dataset verin")

    if json_mode:
        images_dir = Path(args.images)
        truth_map = {key: value for key, value in
                     json.loads(Path(args.truth).read_text(encoding="utf-8")).items()
                     if not key.startswith("_")}
    else:
        root = Path(args.dataset).resolve()
        images_dir = root / "images" / args.split
        labels_dir = root / "labels" / args.split
        if not images_dir.is_dir() or not labels_dir.is_dir():
            parser.error(f"{args.split} görüntü/etiket klasörleri bulunamadı: {root}")

    service = ImageProcessingService()
    service.requested_backend = "classical" if args.legacy else args.backend
    if args.legacy:
        service.classical_detector = ClassicalPersonDetector(LEGACY_PARAMS)

    if args.vis:
        Path(args.vis).mkdir(parents=True, exist_ok=True)

    names = sorted(truth_map) if json_mode else sorted(
        path.name for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
        and (labels_dir / f"{path.stem}.txt").exists()
    )
    if not names:
        parser.error("Değerlendirilecek görüntü bulunamadı")

    total_tp = total_fp = total_fn = 0
    times, rows, methods = [], [], set()
    print(f"{'image':24s}{'GT':>6s}{'pred':>7s}{'TP':>5s}{'FP':>5s}{'FN':>5s}{'sec':>9s}")
    for name in names:
        image = cv2.imread(str(images_dir / name), cv2.IMREAD_UNCHANGED)
        if image is None:
            print(f"{name:24s} okunamadı, atlandı")
            continue
        height, width = image.shape[:2]
        truth = (truth_map[name] if json_mode else
                 read_yolo_truth(labels_dir / f"{Path(name).stem}.txt", width, height))
        start = time.perf_counter()
        predictions, method = service.detect_people(image)
        elapsed = time.perf_counter() - start
        methods.add(method)
        tp, fp, fn = match(predictions, truth, args.iou)
        excluded = name in args.exclude
        if not excluded:
            total_tp += tp
            total_fp += fp
            total_fn += fn
        times.append(elapsed)
        if args.vis:
            output = draw_vis(image, predictions, truth, args.iou)
            cv2.imwrite(str(Path(args.vis) / f"{Path(name).stem}_evaluation.png"), output)
        rows.append({"image": name, "truth": len(truth), "predicted": len(predictions),
                     "tp": tp, "fp": fp, "fn": fn, "seconds": round(elapsed, 4),
                     "excluded": excluded})
        print(f"{name:24s}{len(truth):6d}{len(predictions):7d}{tp:5d}{fp:5d}{fn:5d}{elapsed:9.3f}")

    if not rows:
        parser.error("Hiç görüntü değerlendirilemedi")
    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    summary = {
        "images": sum(not row["excluded"] for row in rows),
        "iou_threshold": args.iou,
        "backend": "classical-legacy-v1" if args.legacy else args.backend,
        "methods": sorted(methods),
        "excluded_images": list(args.exclude),
        "tp": total_tp, "fp": total_fp, "fn": total_fn,
        "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
        "mean_seconds_per_image": round(sum(times) / len(times), 4),
    }
    print("\nSUMMARY:", json.dumps(summary, ensure_ascii=False))
    if args.out:
        Path(args.out).write_text(
            json.dumps({"summary": summary, "per_image": rows}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
