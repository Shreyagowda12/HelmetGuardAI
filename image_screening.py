"""Decode uploads and screen for a supported single-person scene."""
from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError

from helmet_logic import IMPROPER, NO_HELMET, PROPER

# Ultralytics may wrap Image.open to install an optional decoder on invalid input.
_open_image = Image.open

MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 24_000_000
PERSON_CANDIDATE_CONFIDENCE = 0.25
PERSON_CONFIDENCE = 0.55


class ImageInputError(ValueError):
    """The uploaded bytes cannot be accepted as an image."""


def decode_image(data: bytes) -> Image.Image:
    if len(data) > MAX_BYTES:
        raise ImageInputError("Choose an image under 20 MB.")
    try:
        with _open_image(BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as image:
            if image.format not in {"JPEG", "PNG", "WEBP"}:
                raise ImageInputError("Choose a JPG, PNG, or WEBP image.")
            if image.width * image.height > MAX_PIXELS:
                raise ImageInputError("Choose an image with at most 24 megapixels.")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as exc:
        raise ImageInputError("The file is corrupt, unsupported, or too large to decode.") from exc


def screen_image(detector, image: Image.Image, device: str, classes: set[str], *, head_status=None, allow_group=False) -> dict | None:
    """Return a screening decision, or None when the classifier can run."""
    uncertain = "UNABLE TO DETERMINE"
    if detector is None:
        return {"screening": uncertain, "reason": "Person detection is unavailable. Helmet status could not be checked."}
    person_ids = [index for index, name in detector.names.items() if str(name).strip().lower() == "person"]
    results = detector.predict(image, classes=person_ids, conf=PERSON_CANDIDATE_CONFIDENCE, device=device, verbose=False)
    boxes = results[0].boxes
    if len(boxes) == 0:
        if head_status is not None and head_status.helmet_object(image, device):
            if classes == {PROPER, IMPROPER}:
                crop = recover_helmet_wearer(detector, head_status, image, device, person_ids)
                if crop is not None:
                    return {"head_status": "helmet", "crop": crop}
            return {"screening": "HELMET DETECTED", "reason": "A helmet is visible. Fit assessment requires a visible wearer."}
        return {"screening": "INVALID IMAGE", "reason": "No person or supported helmet was detected."}
    if len(boxes) > 1:
        if allow_group:
            candidates = [box.tolist() for box, score in zip(boxes.xyxy, boxes.conf) if float(score) >= 0.40]
            if len(candidates) >= 2:
                return {"people": sorted(candidates, key=lambda box: box[0])}
        return {"screening": uncertain, "reason": "The detector found multiple possible people."}
    left, top, right, bottom = boxes.xyxy[0].tolist()
    if min(right - left, bottom - top) < 96 or (head_status is None and float(boxes.conf[0]) < PERSON_CONFIDENCE):
        return {"screening": uncertain, "reason": "The person is too small or unclear. Upload a closer, clearer image."}
    two_class = classes == {PROPER, IMPROPER}
    if classes != {PROPER, IMPROPER, NO_HELMET} and not two_class:
        return {
            "screening": uncertain,
            "reason": "The loaded checkpoint does not have supported helmet classes.",
        }
    if two_class and head_status is not None:
        status, crop, score = head_status.classify(image, (left, top, right, bottom), device)
        if status == "bare":
            return {"head_status": "bare", "score": score}
        if status == "helmet":
            return {"head_status": "helmet", "crop": crop}
        return {"screening": uncertain, "reason": "Helmet presence could not be verified for this person."}
    return None


def match_group_helmets(people, helmets):
    pairs = []
    for person_index, (left, top, right, bottom) in enumerate(people):
        width, height = right - left, bottom - top
        if width <= 0 or height <= 0:
            continue
        for helmet_index, (x1, y1, x2, y2) in enumerate(helmets):
            x, y = (x1 + x2) / 2, (y1 + y2) / 2
            if left <= x <= right and top - 0.12 * height <= y <= top + 0.45 * height:
                distance = abs(x - (left + right) / 2) / width + abs(y - (top + height * 0.15)) / height
                pairs.append((distance, person_index, helmet_index))
    matches = {}
    used = set()
    for _, person_index, helmet_index in sorted(pairs):
        if person_index not in matches and helmet_index not in used:
            matches[person_index] = helmets[helmet_index]
            used.add(helmet_index)
    return matches



def recover_helmet_wearer(detector, head_status, image, device, person_ids):
    """Recover a missed wearer only if two scales agree and both support helmet presence."""
    regions = []
    for size in (640, 896):
        boxes = detector.predict(image, imgsz=size, classes=person_ids, conf=0.10, device=device, verbose=False)[0].boxes
        if len(boxes) != 1:
            return None
        region = boxes.xyxy[0].tolist()
        if min(region[2] - region[0], region[3] - region[1]) < 96:
            return None
        regions.append(region)
    a, b = regions
    overlap = (max(0, min(a[2], b[2]) - max(a[0], b[0]))
               * max(0, min(a[3], b[3]) - max(a[1], b[1])))
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    if overlap < 0.5 * (area_a + area_b - overlap):
        return None
    best_crop = None
    best_score = 0.0
    for region in regions:
        status, crop, score = head_status.classify(image, region, device)
        if status != "helmet" or crop is None or score is None or score < 0.80:
            return None
        if score > best_score:
            best_crop, best_score = crop, score
    return best_crop
