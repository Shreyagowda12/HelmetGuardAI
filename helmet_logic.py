"""Pure decision logic for HelmetGuardAI (no Streamlit / model imports).

Kept separate from app.py so it can be unit tested. Nothing here produces a
prediction on its own: it only (a) maps the class names stored in a checkpoint
to canonical categories and (b) turns the model's real probabilities into a
final decision, returning "Unable to determine" instead of forcing a weak
prediction into IMPROPER.
"""
from __future__ import annotations

from typing import Any

from PIL import Image

# Canonical keys used inside the app.
PROPER = "PROPER"
IMPROPER = "IMPROPER"
NO_HELMET = "NO_HELMET"
UNDETERMINED = "UNABLE_TO_DETERMINE"

# Values stored in the database / shown in tables (existing rows keep
# "PROPER" and "IMPROPER", so history stays compatible).
STORED_LABEL = {
    PROPER: "PROPER",
    IMPROPER: "IMPROPER",
    NO_HELMET: "NO HELMET",
    UNDETERMINED: "UNABLE TO DETERMINE",
}
FROM_STORED_LABEL = {v: k for k, v in STORED_LABEL.items()}

# Messages required by the project specification.
DISPLAY_MESSAGE = {
    PROPER: "Proper Helmet Detected.",
    IMPROPER: "Helmet is being worn improperly.",
    NO_HELMET: "No Helmet Detected",
    UNDETERMINED: "Unable to determine",
}

SPEECH_MESSAGE = {
    PROPER: "The helmet is being worn properly.",
    IMPROPER: "The helmet is not being worn properly.",
    NO_HELMET: "No helmet was detected.",
    UNDETERMINED: "Unable to determine the helmet status from this image.",
}

# Class-name aliases (after upper-casing and replacing spaces/hyphens with "_").
_ALIASES = {
    "PROPER": PROPER,
    "PROPER_HELMET": PROPER,
    "IMPROPER": IMPROPER,
    "IMPROPER_HELMET": IMPROPER,
    "NO_HELMET": NO_HELMET,
    "NOHELMET": NO_HELMET,
    "WITHOUT_HELMET": NO_HELMET,
    "HELMETLESS": NO_HELMET,
    "NO_HELMET_DETECTED": NO_HELMET,
}

# A prediction below this top-class probability (in %) is reported as
# "Unable to determine" instead of being forced into a class.
UNDETERMINED_THRESHOLD = 60.0
# Between UNDETERMINED_THRESHOLD and this value the result is shown with a
# "manual review recommended" warning.
REVIEW_THRESHOLD = 70.0

# "center_crop" = Ultralytics' default classification preprocessing (the same
# transform the checkpoint was validated with). "pad_square" keeps the whole
# image by padding it to a square first; it changes the input distribution, so
# only switch to it after measuring it with training/evaluate_model.py.
PREPROCESS_MODE = "center_crop"


def canonical_class(raw_name: Any) -> str:
    """Map a checkpoint class name (e.g. 'proper_helmet') to a canonical key."""
    key = str(raw_name).strip().upper().replace("-", "_").replace(" ", "_")
    return _ALIASES.get(key, key)


def supports_no_helmet(canonical_names: list[str] | set[str]) -> bool:
    return NO_HELMET in set(canonical_names)


def probabilities_by_class(prob_vector: list[float], raw_names: list[str]) -> dict[str, float]:
    """Return {canonical_class: probability %} from the model's real output."""
    if len(prob_vector) != len(raw_names):
        raise ValueError("Probability vector and class-name list differ in length.")
    return {canonical_class(n): float(p) * 100.0 for n, p in zip(raw_names, prob_vector)}


def decide(probabilities: dict[str, float], threshold: float = UNDETERMINED_THRESHOLD) -> dict[str, Any]:
    """Turn real class probabilities (in %) into the final category.

    Returns a dict with:
      decision     - PROPER / IMPROPER / NO_HELMET / UNABLE_TO_DETERMINE
      top_class    - the model's most probable class (even when undetermined)
      confidence   - that class's probability in %
      margin       - top probability minus runner-up probability, in %
    """
    if not probabilities:
        raise ValueError("No class probabilities were provided.")
    ranked = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
    top_class, confidence = ranked[0]
    runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
    decision = top_class if confidence >= threshold else UNDETERMINED
    return {
        "decision": decision,
        "top_class": top_class,
        "confidence": float(confidence),
        "margin": float(confidence - runner_up),
    }


def pad_to_square(image: Image.Image, fill: tuple[int, int, int] = (114, 114, 114)) -> Image.Image:
    """Pad an RGB image to a square canvas without resizing or cropping it."""
    width, height = image.size
    side = max(width, height)
    if width == height:
        return image
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(image, ((side - width) // 2, (side - height) // 2))
    return canvas


def preprocess(image: Image.Image, mode: str = PREPROCESS_MODE) -> Image.Image:
    if mode == "pad_square":
        return pad_to_square(image)
    return image


def metric_classes(rows: list[dict[str, Any]]) -> list[str]:
    """Classes to average over: those that appear as a verified ground truth."""
    present = {r["ground_truth"] for r in rows}
    return [c for c in ("PROPER", "IMPROPER", "NO HELMET") if c in present]


def compute_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Accuracy, macro precision/recall/F1 and confusion matrix (percentages).

    Rows hold 'ground_truth' and 'predicted_class' using stored labels
    ('PROPER', 'IMPROPER', 'NO HELMET', 'UNABLE TO DETERMINE'). An 'UNABLE TO
    DETERMINE' prediction counts as not correct and appears as its own
    confusion-matrix column. Macro averages cover only classes that actually
    occur as verified ground truth, so an absent class is not scored as 0%.
    """
    n = len(rows)
    if n == 0:
        return {
            "n": 0, "correct": 0, "accuracy": None, "macro_precision": None,
            "macro_recall": None, "macro_f1": None, "confusion_matrix": None,
            "row_labels": [], "col_labels": [], "per_class": {},
        }
    classes = metric_classes(rows)
    correct = sum(int(r["ground_truth"] == r["predicted_class"]) for r in rows)
    per_class = []
    per_class_detail: dict[str, dict[str, float]] = {}
    for label in classes:
        tp = sum(r["ground_truth"] == label and r["predicted_class"] == label for r in rows)
        fp = sum(r["ground_truth"] != label and r["predicted_class"] == label for r in rows)
        fn = sum(r["ground_truth"] == label and r["predicted_class"] != label for r in rows)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class.append((precision, recall, f1))
        per_class_detail[label] = {
            "precision": precision * 100.0, "recall": recall * 100.0, "f1": f1 * 100.0,
            "support": sum(r["ground_truth"] == label for r in rows),
        }
    col_labels = list(classes)
    for extra in ("PROPER", "IMPROPER", "NO HELMET", "UNABLE TO DETERMINE"):
        if extra not in col_labels and any(r["predicted_class"] == extra for r in rows):
            col_labels.append(extra)
    cm = [[sum(r["ground_truth"] == a and r["predicted_class"] == p for r in rows) for p in col_labels]
          for a in classes]
    return {
        "n": n,
        "correct": correct,
        "accuracy": correct / n * 100.0,
        "macro_precision": sum(x[0] for x in per_class) / len(per_class) * 100.0,
        "macro_recall": sum(x[1] for x in per_class) / len(per_class) * 100.0,
        "macro_f1": sum(x[2] for x in per_class) / len(per_class) * 100.0,
        "confusion_matrix": cm,
        "row_labels": classes,
        "col_labels": col_labels,
        "per_class": per_class_detail,
    }
