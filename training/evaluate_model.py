"""Evaluate a helmet classifier on a folder of labelled images it has never seen.

The same preprocessing and decision rule as the app are used (helmet_logic.py),
including "UNABLE TO DETERMINE" below the confidence threshold, so the numbers
describe what the app will actually do.

Expected folder layout (class folders named like the training classes):
  <data>/proper_helmet/*.jpg
  <data>/improper_helmet/*.jpg
  <data>/no_helmet/*.jpg
(A 2-class model can be evaluated on a folder with only the classes it knows.)

Run it separately on:
  1. the held-out test split of your dataset, and
  2. an "external" folder of internet / phone / webcam images that were never
     used for training, validation or model selection.

Usage:
  python evaluate_model.py --model ../model/best.pt --data helmet_dataset/test --out eval_test
  python evaluate_model.py --model ../model/best.pt --data external_images  --out eval_external

Note: mAP is a detection metric. This is an image classifier, so top-1
accuracy, per-class precision / recall / F1 and the confusion matrix are
reported instead.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import helmet_logic as hl  # noqa: E402

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default="eval_output")
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--threshold", type=float, default=hl.UNDETERMINED_THRESHOLD,
                        help="top-class probability (%%) below which the result is UNABLE TO DETERMINE")
    parser.add_argument("--preprocess", choices=["center_crop", "pad_square"], default=hl.PREPROCESS_MODE)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model, task="classify")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = Path(args.data)

    rows: list[dict] = []
    detail: list[dict] = []
    for class_dir in sorted(p for p in data.iterdir() if p.is_dir()):
        truth = hl.STORED_LABEL.get(hl.canonical_class(class_dir.name))
        if truth is None or truth == hl.STORED_LABEL[hl.UNDETERMINED]:
            print(f"Skipping folder {class_dir.name}: not a helmet class")
            continue
        for path in sorted(p for p in class_dir.rglob("*") if p.suffix.lower() in EXTENSIONS):
            try:
                with Image.open(path) as img:
                    image = hl.preprocess(ImageOps.exif_transpose(img).convert("RGB"), args.preprocess)
            except Exception as exc:
                print(f"Skipping unreadable image {path}: {exc}")
                continue
            res = model.predict(source=image, imgsz=args.imgsz, verbose=False, device=args.device)[0]
            names = [model.names[i] for i in range(len(res.probs.data))]
            probs = hl.probabilities_by_class(res.probs.data.cpu().tolist(), names)
            verdict = hl.decide(probs, args.threshold)
            predicted = hl.STORED_LABEL[verdict["decision"]]
            rows.append({"ground_truth": truth, "predicted_class": predicted})
            detail.append({
                "file": str(path), "ground_truth": truth, "predicted": predicted,
                "top_class": hl.STORED_LABEL.get(verdict["top_class"], verdict["top_class"]),
                "confidence": round(verdict["confidence"], 2),
                "correct": int(truth == predicted),
            })

    if not rows:
        print("No labelled images found. Expected class sub-folders such as proper_helmet/, improper_helmet/, no_helmet/.")
        return 1

    metrics = hl.compute_metrics(rows)
    decided = [r for r in rows if r["predicted_class"] != hl.STORED_LABEL[hl.UNDETERMINED]]
    undetermined = len(rows) - len(decided)
    acc_decided = (sum(r["ground_truth"] == r["predicted_class"] for r in decided) / len(decided) * 100.0) if decided else None
    report = {
        "model": args.model, "data": str(data), "images": metrics["n"],
        "threshold_percent": args.threshold, "preprocess": args.preprocess,
        "accuracy_percent": metrics["accuracy"],
        "accuracy_on_decided_percent": acc_decided,
        "unable_to_determine": undetermined,
        "macro_precision_percent": metrics["macro_precision"],
        "macro_recall_percent": metrics["macro_recall"],
        "macro_f1_percent": metrics["macro_f1"],
        "per_class": metrics["per_class"],
        "confusion_matrix": {"rows_actual": metrics["row_labels"], "columns_predicted": metrics["col_labels"],
                             "values": metrics["confusion_matrix"]},
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(detail[0].keys()))
        writer.writeheader()
        writer.writerows(detail)
    with (out / "errors.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(detail[0].keys()))
        writer.writeheader()
        writer.writerows(d for d in detail if not d["correct"])

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cm = metrics["confusion_matrix"]
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(metrics["col_labels"])), metrics["col_labels"], rotation=30, ha="right")
        ax.set_yticks(range(len(metrics["row_labels"])), metrics["row_labels"])
        for i, row in enumerate(cm):
            for j, value in enumerate(row):
                ax.text(j, i, str(value), ha="center", va="center")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"Confusion matrix ({metrics['n']} images)")
        fig.tight_layout()
        fig.savefig(out / "confusion_matrix.png", dpi=150)
    except Exception as exc:  # plotting is optional
        print(f"(confusion-matrix image skipped: {exc})")

    print(f"\nImages evaluated: {metrics['n']}   (threshold {args.threshold:.0f}%, preprocessing {args.preprocess})")
    print(f"Accuracy: {metrics['accuracy']:.2f}%   Unable to determine: {undetermined}"
          + (f"   Accuracy on decided images: {acc_decided:.2f}%" if acc_decided is not None else ""))
    print(f"Macro precision {metrics['macro_precision']:.2f}%  recall {metrics['macro_recall']:.2f}%  F1 {metrics['macro_f1']:.2f}%")
    for label, vals in metrics["per_class"].items():
        print(f"  {label:10s} precision {vals['precision']:.2f}%  recall {vals['recall']:.2f}%  "
              f"F1 {vals['f1']:.2f}%  (n={vals['support']})")
    print("Confusion matrix (rows = actual, columns = predicted):", metrics["col_labels"])
    for label, row in zip(metrics["row_labels"], metrics["confusion_matrix"]):
        print(f"  {label:10s}", row)
    print(f"Files written to {out}/ (metrics.json, predictions.csv, errors.csv, confusion_matrix.png)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
