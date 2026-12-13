"""Train a helmet-presence candidate from public EdgeVision head boxes."""
import argparse
import csv
import hashlib
import io
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
import requests
import torch
from PIL import Image, ImageOps
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parents[1]
REVISION = "ffda2bb050e85edbde4c00d35d9096b11e9c6284"
BASE = ("https://raw.githubusercontent.com/AarohiAgarwal/helmet_detection/" + REVISION
        + "/dataset/EdgeVision%20Dataset/EdgeVision-Dataset/")
CDN = ("https://cdn.jsdelivr.net/gh/AarohiAgarwal/helmet_detection@" + REVISION
       + "/dataset/EdgeVision%20Dataset/EdgeVision-Dataset/")


def fetch(relative_path, destination):
    if not destination.exists():
        for attempt, base in enumerate((BASE, CDN, BASE)):
            try:
                response = requests.get(base + quote(relative_path), timeout=25)
                response.raise_for_status()
                destination.write_bytes(response.content)
                break
            except requests.RequestException:
                if attempt == 2:
                    raise
    return destination.read_bytes()


def perceptual_hash(image):
    gray = np.asarray(image.convert("L").resize((32, 32)), dtype=np.float32)
    freq = cv2.dct(gray)[:8, :8].ravel()[1:]
    return sum(int(value > np.median(freq)) << index for index, value in enumerate(freq))


def scores(y, pred):
    matrix = [[int(np.sum((y == a) & (pred == b))) for b in (0, 1)] for a in (0, 1)]
    recalls = [row[index] / sum(row) for index, row in enumerate(matrix)]
    return {"n":len(y), "accuracy":float(np.mean(y == pred)),
            "balanced_accuracy":sum(recalls)/2, "recall_bare_helmet":recalls,
            "matrix_actual_rows_bare_helmet":matrix}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-block", type=int, default=12)
    args = parser.parse_args()
    files = args.out / "images"
    files.mkdir(parents=True, exist_ok=True)
    annotations = json.loads(fetch("labels/coco/annotations.json", args.out/"annotations.json"))
    category_ids = {c["name"].casefold():c["id"] for c in annotations["categories"]}
    labels = {category_ids["nohelmet"]:0, category_ids["helmet"]:1}
    boxes = {}
    for mark in annotations["annotations"]:
        if mark["category_id"] in labels:
            boxes.setdefault(mark["image_id"], []).append(mark)
    images = sorted((r for r in annotations["images"] if r["id"] in boxes), key=lambda r:r["file_name"])
    rng = random.Random(187)
    tasks = []
    for index, block in enumerate(np.array_split(images, 24)):
        split = "test" if index % 6 == 5 else "validation" if index % 6 == 4 else "train"
        for image in rng.sample(list(block), min(len(block), args.per_block)):
            tasks.append((split,index,image))
    def get(item):
        split, block, entry = item
        name = Path(entry["file_name"]).name
        return split, block, entry, fetch("images/"+name, files/name)
    with ThreadPoolExecutor(12) as pool:
        downloaded = list(pool.map(get,tasks))
    print("Downloaded",len(downloaded),"images",flush=True)
    torch.set_num_threads(3)
    model = resnet18()
    model.load_state_dict(torch.load(ROOT/"model/helmet-context.pth",weights_only=True))
    model.fc = torch.nn.Identity()
    model.eval()
    transform = ResNet18_Weights.DEFAULT.transforms()
    hashes = {}
    digests = set()
    rows = []
    tensors = []
    # Keep held-out images first when an exact or near duplicate spans two partitions.
    order = {"test":0, "validation":1, "train":2}
    for split,block,entry,data in sorted(downloaded,key=lambda item:order[item[0]]):
        im = Image.open(io.BytesIO(data)).convert("RGB")
        digest = hashlib.sha256(data).hexdigest()
        signature = perceptual_hash(im)
        if digest in digests or any(other != split and bin(signature ^ h).count("1") <= 6
                                    for h, other in hashes.items()):
            continue
        digests.add(digest)
        hashes[signature] = split
        for mark in boxes[entry["id"]]:
            x,y,w,h = mark["bbox"]
            if min(w,h) < 12:
                continue
            margin = max(w,h)*0.12
            crop = im.crop((max(0,x-margin),max(0,y-margin),
                            min(im.width,x+w+margin),min(im.height,y+h+margin)))
            tensors.append(transform(ImageOps.pad(crop,(224,224),color=(124,116,104))))
            rows.append((split,block,entry["file_name"],mark["id"],labels[mark["category_id"]],digest))
    with (args.out/"manifest.csv").open("w",newline="",encoding="utf8") as stream:
        writer=csv.writer(stream)
        writer.writerow(("split","filename_block","image","annotation_id","0_bare_1_helmet","image_sha256"))
        writer.writerows(rows)
    with torch.inference_mode():
        features=torch.cat([torch.nn.functional.normalize(model(torch.stack(tensors[i:i+16])))
                            for i in range(0,len(tensors),16)]).numpy()
    split = np.array([r[0] for r in rows])
    target = np.array([r[4] for r in rows])
    fit = split=="train"
    val = split=="validation"
    x = np.column_stack((features,np.ones(len(features))))
    class_counts = np.bincount(target[fit],minlength=2)
    weights = np.sqrt(1/class_counts[target[fit]])
    a = x[fit]*weights[:,None]
    b = (target[fit]*2-1)*weights
    models = [np.linalg.solve(a.T@a + strength*np.eye(x.shape[1]),a.T@b) for strength in (.0001,.001,.01,.1)]
    coef = max(models,key=lambda w:scores(target[val],x[val]@w>=0)["balanced_accuracy"])
    report = {part:scores(target[split==part],x[split==part]@coef>=0) for part in order}
    report["images"] = {part:len({r[2] for r in rows if r[0]==part}) for part in order}
    report["source"] = "https://doi.org/10.17632/j82bnw7gsr.1"
    report["mirror_revision"] = REVISION
    report["scope"] = "Binary presence on annotated head crops; filename-block splits and approximate deduplication."
    np.savez(args.out/"candidate.npz",coef=coef)
    (args.out/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps(report,indent=2),flush=True)


if __name__ == "__main__":
    main()
