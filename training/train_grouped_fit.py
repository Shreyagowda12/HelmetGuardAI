"""Benchmark helmet-fit classifiers with a different helmet style held out per fold."""
import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parents[1]
STYLES = ("Full-Face", "Half-Face", "Modular", "Off-Road")


def select_images(dataset, limit):
    groups = defaultdict(list)
    by_hash = defaultdict(set)
    paths_seen = set()
    for label, folder_name in enumerate(("Incorrect way", "Correct way")):
        for path in sorted((dataset/folder_name).rglob("*")):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".webp", ".png"}:
                continue
            style = next((key for key in STYLES if path.parent.name.startswith(key)), None)
            if style is None:
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            by_hash[digest].add((label, style))
            if (digest, label, style) not in paths_seen:
                groups[label, style].append((path, digest))
                paths_seen.add((digest, label, style))
    rng = random.Random(42)
    rows = []
    for label in range(2):
        for style in STYLES:
            eligible = [(path, digest) for path, digest in groups[label, style] if len(by_hash[digest]) == 1]
            if len(eligible) < limit:
                raise ValueError(f"Only {len(eligible)} unique, unambiguous files for {style} label {label}")
            for path, digest in rng.sample(eligible, limit):
                rows.append((str(path), digest, label, style))
    return rows, len(by_hash), sum(len(values) > 1 for values in by_hash.values())


def encode_features(rows):
    model = resnet18()
    model.load_state_dict(torch.load(ROOT/"model/helmet-context.pth", map_location="cpu", weights_only=True))
    model.fc = torch.nn.Identity()
    model.eval()
    transform = ResNet18_Weights.DEFAULT.transforms()
    features = []
    with torch.inference_mode():
        for start in range(0,len(rows),24):
            batch = []
            for path, *_ in rows[start:start+24]:
                with Image.open(path) as image:
                    image = ImageOps.exif_transpose(image).convert("RGB")
                    batch.append(transform(ImageOps.pad(image, (224,224), color=(124,116,104))))
            features.append(torch.nn.functional.normalize(model(torch.stack(batch))).numpy())
            if start % 192 == 0:
                print("Encoded", min(start+24,len(rows)), "of", len(rows), flush=True)
    return np.concatenate(features)


def metrics(actual, pred):
    matrix = [[int(np.sum((actual == a) & (pred == b))) for b in (0,1)] for a in (0,1)]
    return {"n": len(actual), "accuracy": float(np.mean(actual == pred)),
            "improper_recall": matrix[0][0]/sum(matrix[0]),
            "proper_recall": matrix[1][1]/sum(matrix[1]),
            "matrix_actual_rows_improper_proper": matrix}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-style-class", type=int, default=128)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    rows, digests, conflicts = select_images(args.dataset, args.per_style_class)
    print("Sampled",len(rows),"from",digests,"distinct hashes. Excluded",conflicts,"ambiguous digests.",flush=True)
    with (args.out/"manifest.csv").open("w",encoding="utf8",newline="") as stream:
        w=csv.writer(stream)
        w.writerow(("file","sha256","0_improper_1_proper","style"))
        w.writerows(rows)
    x=encode_features(rows)
    y=np.array([r[2] for r in rows])
    styles=np.array([r[3] for r in rows])
    candidates = {
        "logistic_c1": lambda: LogisticRegression(C=1,max_iter=300),
        "logistic_c10": lambda: LogisticRegression(C=10,max_iter=300),
        "rbf_c1": lambda: SVC(C=1,kernel="rbf"),
        "rbf_c10": lambda: SVC(C=10,kernel="rbf"),
    }
    by_style = {}
    out_of_fold = np.empty(len(rows),dtype=int)
    for i,test_style in enumerate(STYLES):
        validation_style=STYLES[(i+1)%len(STYLES)]
        test=styles==test_style
        val=styles==validation_style
        train=~(test|val)
        fitted={name: build().fit(x[train],y[train]) for name,build in candidates.items()}
        selected=max(fitted,key=lambda name: fitted[name].score(x[val],y[val]))
        classifier=fitted[selected]
        out_of_fold[test]=classifier.predict(x[test])
        by_style[test_style]={"training_styles":[s for s in STYLES if s not in (test_style,validation_style)],
                              "validation_style":validation_style,"selected":selected,
                              "validation_accuracy":float(classifier.score(x[val],y[val])),
                              **metrics(y[test],out_of_fold[test])}
        print(test_style, by_style[test_style],flush=True)
    # Export a refit candidate only after measuring generalization. Train on all sampled styles.
    # Select the most frequently chosen model family from validation, independent of test scores.
    names=[fold["selected"] for fold in by_style.values()]
    selected=max(candidates,key=names.count)
    candidate=candidates[selected]().fit(x,y)
    if selected.startswith("logistic"):
        np.savez(args.out/"candidate.npz",family=selected,coef=candidate.coef_[0],bias=candidate.intercept_[0])
    else:
        np.savez(args.out/"candidate.npz",family=selected,support_vectors=candidate.support_vectors_,
                 dual_coef=candidate.dual_coef_[0],bias=candidate.intercept_[0],gamma=candidate._gamma)
    result={"by_test_style":by_style,"out_of_fold":metrics(y,out_of_fold),"refit_family":selected,
            "distinct_folder_image_hashes":digests,"excluded_ambiguous_hashes":conflicts,
            "scope":"Folder labels, exact hash deduplication, held-out helmet styles. Capture sessions and real-world fit are unverified."}
    (args.out/"metrics.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    with (args.out/"held_out_predictions.csv").open("w",encoding="utf8",newline="") as stream:
        w=csv.writer(stream)
        w.writerow(("image","style","expected","actual"))
        for (path,_,actual,style),pred in zip(rows,out_of_fold):
            w.writerow((path,style,("IMPROPER","PROPER")[actual],("IMPROPER","PROPER")[pred]))
    print(json.dumps(result,indent=2),flush=True)


if __name__ == "__main__":
    main()
