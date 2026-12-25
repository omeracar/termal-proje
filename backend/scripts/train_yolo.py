"""Prepare a train/validation split and fine-tune YOLO on manual annotations.

Run from backend/: python scripts/train_yolo.py --model yolo11n.pt --epochs 100
"""
import argparse
import os
import random
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolo11n.pt", help="Başlangıç ağırlığı veya .pt yolu")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", default="runs/yolo")
    parser.add_argument("--name", default="thermal-person")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Ultralytics eksik. Önce: pip install -r requirements.txt") from exc

    configured_root = Path(os.getenv("YOLO_DATASET_DIR", "data/yolo_dataset"))
    root = configured_root if configured_root.is_absolute() else Path(__file__).resolve().parents[2] / configured_root
    if not 0.0 < args.val_ratio < 1.0:
        raise SystemExit("--val-ratio 0 ile 1 arasında olmalı.")
    source_images = root / "images" / "all"
    source_labels = root / "labels" / "all"
    images = sorted(p for p in source_images.glob("*") if p.suffix.lower() in
                    {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"})
    if len(images) < 2:
        raise SystemExit("Eğitim için en az iki etiketlenmiş görüntü gerekli.")

    missing = [p.name for p in images if not (source_labels / f"{p.stem}.txt").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} görüntünün etiket dosyası eksik; ilk örnek: {missing[0]}")

    random.Random(args.seed).shuffle(images)
    val_count = max(1, round(len(images) * args.val_ratio))
    val_images = images[:val_count]
    training_images = images[val_count:]
    if not training_images:
        raise SystemExit("Eğitim kümesi boş; daha fazla görüntü ekleyin veya val-ratio değerini azaltın.")

    for split, selected in (("train", training_images), ("val", val_images)):
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        if image_dir.exists():
            shutil.rmtree(image_dir)
        if label_dir.exists():
            shutil.rmtree(label_dir)
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for source in selected:
            shutil.copy2(source, image_dir / source.name)
            shutil.copy2(source_labels / f"{source.stem}.txt", label_dir / f"{source.stem}.txt")

    yaml_path = root / "thermal_person.yaml"
    yaml_path.write_text(
        f"path: {root.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n  0: person\n",
        encoding="utf-8",
    )

    model = YOLO(args.model)
    model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        patience=20,
    )
    print(f"Eğitim tamamlandı. En iyi ağırlık: {args.project}/{args.name}/weights/best.pt")
    print("Inference için YOLO_MODEL ortam değişkenini best.pt dosyasına yönlendirin.")


if __name__ == "__main__":
    main()
