"""Build or audit the 3-class helmet dataset.

Two modes:

  split  - take raw images in  <raw>/<class>/*.jpg  and write a leakage-safe
           train / val / test split to <out>.
  audit  - check an existing  <dataset>/{train,val,test}/<class>/  folder for
           class balance and for the same (or near-identical) image appearing
           in more than one split. Leakage makes test results look better
           than they really are.

Class folders must be named: proper_helmet, improper_helmet, no_helmet.

Images from the same source (the same person, video, or web page) must not end
up in different splits. Name files  <source>__<number>.jpg  (double underscore),
e.g.  rider01__000.jpg, rider01__001.jpg. All files sharing the text before
"__" are kept together in one split. Files without "__" are treated as
independent sources.

Usage:
  python prepare_dataset.py split --raw raw_images --out helmet_dataset
  python prepare_dataset.py audit --dataset helmet_dataset
"""
from __future__ import annotations

import argparse
import hashlib
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image

CLASSES = ["improper_helmet", "no_helmet", "proper_helmet"]
SPLITS = ["train", "val", "test"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in EXTENSIONS and p.is_file())


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def average_hash(path: Path, size: int = 8) -> int | None:
    """64-bit perceptual hash; near-duplicates differ by only a few bits."""
    try:
        with Image.open(path) as img:
            small = img.convert("L").resize((size, size), Image.Resampling.LANCZOS)
            pixels = list(small.tobytes())  # "L" mode: one byte per pixel
    except Exception:
        return None
    mean = sum(pixels) / len(pixels)
    value = 0
    for pixel in pixels:
        value = (value << 1) | int(pixel >= mean)
    return value


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def source_key(path: Path) -> str:
    stem = path.stem
    return stem.split("__", 1)[0] if "__" in stem else stem


def cmd_split(args: argparse.Namespace) -> int:
    raw, out = Path(args.raw), Path(args.out)
    if out.exists() and any(out.iterdir()):
        print(f"ERROR: {out} already exists and is not empty. Choose a new --out folder.")
        return 1
    ratios = {"train": args.train, "val": args.val, "test": 1.0 - args.train - args.val}
    if not all(0 < ratio < 1 for ratio in ratios.values()):
        print("ERROR: --train and --val must be positive and sum to less than 1.")
        return 1
    rng = random.Random(args.seed)
    summary: dict[str, dict[str, int]] = {s: {} for s in SPLITS}
    seen_hashes: set[str] = set()
    planned: list[tuple[Path, Path]] = []
    for cls in CLASSES:
        folder = raw / cls
        if not folder.is_dir():
            print(f"ERROR: missing class folder {folder}")
            return 1
        groups: dict[str, list[Path]] = defaultdict(list)
        dropped = 0
        for path in list_images(folder):
            digest = sha256_of(path)
            if digest in seen_hashes:
                dropped += 1  # exact duplicate of an earlier file
                continue
            seen_hashes.add(digest)
            groups[source_key(path)].append(path)
        keys = sorted(groups)
        rng.shuffle(keys)
        total = sum(len(groups[k]) for k in keys)
        targets = {s: ratios[s] * total for s in SPLITS}
        counts = {s: 0 for s in SPLITS}
        for key in keys:
            # put the whole source group in the split that is furthest below its target
            split = max(SPLITS, key=lambda s: targets[s] - counts[s])
            dest = out / split / cls
            for path in groups[key]:
                planned.append((path, dest / path.name))
            counts[split] += len(groups[key])
        for s in SPLITS:
            summary[s][cls] = counts[s]
        print(f"{cls}: {total} images kept, {dropped} exact duplicates dropped")
    print("\nSplit summary (images per class):")
    for s in SPLITS:
        print(f"  {s:5s}", summary[s])
    if any(count == 0 for counts in summary.values() for count in counts.values()):
        print("ERROR: each train, validation and test split needs images from every class. Add more independent sources.")
        return 1
    for source, destination in planned:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    print(f"\nDataset written to {out}. Now run:  python prepare_dataset.py audit --dataset {out}")
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    root = Path(args.dataset)
    problems = 0
    print("Class balance (images per split / class):")
    entries: list[tuple[str, str, Path]] = []
    for split in SPLITS:
        row = {}
        for cls in CLASSES:
            folder = root / split / cls
            imgs = list_images(folder) if folder.is_dir() else []
            row[cls] = len(imgs)
            entries.extend((split, cls, p) for p in imgs)
        print(f"  {split:5s}", row)
        if any(v == 0 for v in row.values()):
            print(f"  PROBLEM: {split} has an empty class folder")
            problems += 1
        if split == "train" and min(row.values()) > 0 and max(row.values()) > 3 * min(row.values()):
            print("  WARNING: train classes are imbalanced by more than 3x; collect more of the smallest class.")
    if not entries:
        print("No images found. Expected <dataset>/{train,val,test}/<class>/ folders.")
        return 1

    by_hash: dict[str, list[tuple[str, str, Path]]] = defaultdict(list)
    for entry in entries:
        by_hash[sha256_of(entry[2])].append(entry)
    for digest, items in by_hash.items():
        if len({i[0] for i in items}) > 1:
            problems += 1
            print("LEAKAGE (identical file in several splits): " + ", ".join(f"{i[0]}/{i[1]}/{i[2].name}" for i in items))
        elif len({i[1] for i in items}) > 1:
            problems += 1
            print("LABEL CONFLICT (identical file in several classes): " + ", ".join(f"{i[0]}/{i[1]}/{i[2].name}" for i in items))

    print("Checking near-duplicates across splits (perceptual hash)...")
    hashes = [(e, average_hash(e[2])) for e in entries]
    hashes = [(e, h) for e, h in hashes if h is not None]
    near = 0
    train_like = [(e, h) for e, h in hashes if e[0] == "train"]
    for entry, h in hashes:
        if entry[0] == "train":
            continue
        for other, oh in train_like:
            if hamming(h, oh) <= args.max_distance:
                near += 1
                if near <= 25:
                    print(f"  NEAR-DUPLICATE: {entry[0]}/{entry[1]}/{entry[2].name}  ~  train/{other[1]}/{other[2].name}")
                break
    if near:
        problems += 1
        print(f"  {near} val/test images look almost identical to a training image. "
              "Test results will be optimistic until these are removed or moved to train.")
    print("\nAudit finished: " + ("no problems found." if not problems else f"{problems} problem(s) to fix."))
    return 1 if problems else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("split", help="make a leakage-safe train/val/test split")
    sp.add_argument("--raw", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--train", type=float, default=0.7)
    sp.add_argument("--val", type=float, default=0.15)
    sp.add_argument("--seed", type=int, default=42)
    sp.set_defaults(func=cmd_split)
    au = sub.add_parser("audit", help="check balance and train/val/test leakage")
    au.add_argument("--dataset", required=True)
    au.add_argument("--max-distance", type=int, default=4, help="max perceptual-hash bit difference counted as near-duplicate")
    au.set_defaults(func=cmd_audit)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
