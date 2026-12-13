"""Train a fit candidate on folder labels with entire helmet styles held out."""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parents[1]
SPLITS = {"Full-Face": "train", "Half-Face": "train", "Modular": "validation", "Off-Road": "test"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proper", type=Path, required=True)
    parser.add_argument("--improper", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-folder", type=int, default=64)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    seen = set()
    rows = []
    for label, folder in enumerate((args.improper, args.proper)):
        for style, split in SPLITS.items():
            files = sorted(p for p in folder.rglob("*.jpg") if p.parent.name.startswith(style))
            rng.shuffle(files)
            count = 0
            for p in files:
                digest = hashlib.sha256(p.read_bytes()).hexdigest()
                if digest in seen:
                    continue
                seen.add(digest)
                rows.append((split, label, style, str(p), digest))
                count += 1
                if count == args.per_folder:
                    break
            if count != args.per_folder:
                raise ValueError(f"Insufficient unique images in {folder} for {style}")
    with (args.out/"manifest.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(("split","label_0_improper_1_proper","style","file","sha256"))
        w.writerows(rows)
    torch.set_num_threads(3)
    model = resnet18()
    model.load_state_dict(torch.load(ROOT/"model/helmet-context.pth",weights_only=True))
    model.fc = torch.nn.Identity()
    model.eval()
    transform = ResNet18_Weights.DEFAULT.transforms()

    @torch.inference_mode()
    def encode(paths):
        features = []
        for i in range(0,len(paths),12):
            batch = []
            for p in paths[i:i+12]:
                with Image.open(p) as im:
                    batch.append(transform(ImageOps.exif_transpose(im).convert("RGB")))
            features.append(torch.nn.functional.normalize(model(torch.stack(batch))).numpy())
        return np.concatenate(features)

    x = encode([r[3] for r in rows])
    labels = np.array([r[1] for r in rows])
    split = np.array([r[0] for r in rows])
    train = split == "train"
    val = split == "validation"
    test = split == "test"
    def fit(lam):
        return np.linalg.solve(x[train].T@x[train] + lam*np.eye(x.shape[1]), x[train].T@(labels[train]*2-1))
    candidates = [fit(v) for v in (.01,.1,1,10)]
    coef = max(candidates,key=lambda w: np.mean((x[val]@w>=0)==labels[val]))
    result = {}
    for part in ("train","validation","test"):
        mask = split == part
        pred = (x[mask]@coef >= 0).astype(int)
        result[part] = {"n":int(mask.sum()),"accuracy":float(np.mean(pred==labels[mask])),
                        "matrix_actual_rows_improper_proper":[[int(np.sum((labels[mask]==a)&(pred==b))) for b in (0,1)] for a in (0,1)]}
    references = x[train]
    threshold = float(np.quantile((x[val]@references.T).max(axis=1),.05))
    np.savez(args.out/"candidate.npz",coef=coef,references=references,threshold=threshold)
    result["reference_similarity_threshold"] = threshold
    result["external"] = {}
    for glob in ("*smiling-man*", "*_helmet.jpg", "*thumbs*", "*876e66f7*"):
        p = next((ROOT/"data/uploads").glob(glob),None)
        if p:
            feature = encode([p])
            result["external"][p.name] = {"fit": "PROPER" if (feature@coef).item()>=0 else "IMPROPER",
                                          "similarity":float((feature@references.T).max())}
    (args.out/"metrics.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)


if __name__ == "__main__":
    main()
