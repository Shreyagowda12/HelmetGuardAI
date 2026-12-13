"""Train the 3-class helmet classifier (proper_helmet / improper_helmet / no_helmet).

Expected dataset (see TRAINING_GUIDE.md):
  <data>/train/{improper_helmet,no_helmet,proper_helmet}/*.jpg
  <data>/val/{...}/*.jpg
  <data>/test/{...}/*.jpg      (not used here; use evaluate_model.py on it)

Usage:
  python train_3class.py --data helmet_dataset --epochs 60
  python train_3class.py --data helmet_dataset --epochs 60 --device 0   # GPU

Afterwards copy the best.pt path printed at the end (under runs/classify/...) to  model/best.pt  (keep a backup of
the old 2-class file first) and run evaluate_model.py before trusting it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ultralytics import YOLO

EXPECTED = {"improper_helmet", "no_helmet", "proper_helmet"}


def check_dataset(data: Path) -> None:
    for split in ("train", "val"):
        folder = data / split
        if not folder.is_dir():
            sys.exit(f"ERROR: {folder} not found. Expected {data}/train and {data}/val with one folder per class.")
        found = {p.name for p in folder.iterdir() if p.is_dir()}
        if found != EXPECTED:
            sys.exit(f"ERROR: {folder} has class folders {sorted(found)}; expected {sorted(EXPECTED)}.")
        for cls in sorted(found):
            n = sum(1 for p in (folder / cls).rglob("*") if p.is_file())
            print(f"  {split}/{cls}: {n} images")
            if n == 0:
                sys.exit(f"ERROR: {folder / cls} is empty.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="dataset root containing train/ val/ (test/)")
    parser.add_argument("--weights", default="yolo11m-cls.pt",
                        help="starting weights; default is the ImageNet-pretrained YOLO11m classifier")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", default=None, help="e.g. 0 for the first GPU, or cpu")
    parser.add_argument("--project", default="runs_helmet")
    parser.add_argument("--name", default="yolo11m_3class")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    data = Path(args.data)
    print("Checking dataset:")
    check_dataset(data)

    model = YOLO(args.weights)
    model.train(
        data=str(data),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        seed=args.seed,
        patience=15,
        cos_lr=True,
        dropout=0.2,          # regularisation against memorising the training photos
        weight_decay=0.0005,
        # Augmentation aimed at unseen internet / phone / webcam photos:
        hsv_h=0.02,           # hue shift: different helmet colours
        hsv_s=0.7,            # saturation: different cameras and filters
        hsv_v=0.5,            # brightness: indoor / outdoor / night lighting
        scale=0.6,            # random zoom: different distances and crops
        fliplr=0.5,           # left/right mirror
        erasing=0.4,          # random occlusion: hair, hands, signs, other objects
        auto_augment="randaugment",
        plots=True,
    )
    metrics = model.val(data=str(data), split="val")
    print("\nValidation top-1 accuracy (val split, used for model selection): "
          f"{metrics.top1:.4f}")
    print(f"Best weights saved at: {Path(model.trainer.best).resolve()}")
    print("This is NOT a final result. Run evaluate_model.py on the untouched test split "
          "and on a separate set of unseen internet/phone/webcam images.")


if __name__ == "__main__":
    main()
