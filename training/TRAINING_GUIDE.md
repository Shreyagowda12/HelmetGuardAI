# HelmetGuardAI — adding NO HELMET and improving real-world accuracy

## What was found in the existing project

| Item | Finding |
|---|---|
| Model | `model/best.pt` is a YOLO11m **classification** model (`yolo11m-cls`, 10.4 M parameters, 224 px input). |
| Classes | Only two: `IMPROPER` (index 0) and `PROPER` (index 1). **There is no NO HELMET class.** |
| Prediction logic | The app takes the highest of the two probabilities. A classifier with two outputs must pick one, so a photo of a bare head is forced into `PROPER` or `IMPROPER` — usually `IMPROPER`, which is the bug you saw. This is a model limitation, not a display bug, so it cannot be fixed by changing a label. |
| Training data | The checkpoint records `/content/helmet_dataset`. That dataset was not in the zip, so its contents (how many images, whether bare heads were in `IMPROPER`, how the splits were made) could not be inspected. |
| Reported result | 99.9 % on 2,876 held-out images (your figure; not recomputed). A score this close to perfect, combined with poor results on internet images, usually means the test images look very similar to the training images (same sources, near-duplicate frames) rather than that the model generalises. `prepare_dataset.py audit` checks this. |
| Preprocessing | Ultralytics resizes the short side to 224 px and **centre-crops**. On wide photos the head can be cropped out. `evaluate_model.py --preprocess pad_square` lets you measure whether padding instead of cropping helps; it is off by default in the app because it is unmeasured. |

## What the app does now

* Reports `PROPER`, `IMPROPER`, `NO HELMET`, or `UNABLE TO DETERMINE`, with confidence and per-class probabilities.
* `NO HELMET` appears **only if the loaded model has a no-helmet class**. With the current 2-class model the app says so in a warning and never invents that result.
* Below 60 % top probability (`UNDETERMINED_THRESHOLD` in `helmet_logic.py`) the app reports `UNABLE TO DETERMINE` instead of guessing.
* It is a whole-image classifier: one result per image. It does not find or count several people. Multi-person support needs a detection model (see "Optional later step").

## Step 1 — collect data (this is what actually fixes generalisation)

You need real photos, not just augmentation. Aim for at least a few hundred per class to start; more is better, and the classes should be roughly balanced.

| Class folder | What the photo shows |
|---|---|
| `proper_helmet` | Helmet on the head, strap fastened, covering the head correctly. |
| `improper_helmet` | A helmet **is present** but worn wrongly: unfastened strap, pushed back off the forehead, tilted, held on top, hanging from an arm only if you define it as improper. Write the rule down and apply it consistently. |
| `no_helmet` | Bare head, cap, turban, hood, hair — no helmet at all. Include people on motorbikes with no helmet, pedestrians, close-ups, and a helmet carried in the hand or on the bike. |

Variety to include in **every** class: internet images, phone photos, webcam snapshots, indoor/outdoor, day/night, front/side/back views, near/far, low and high resolution, many helmet colours and designs (full-face, open-face, half, construction/hard hats if you want them counted), several people of different ages and head coverings.

Rules that keep your results honest:
* Move any image that appears in the old `PROPER`/`IMPROPER` dataset into the new folders by re-checking its label. Old bare-head images sitting in `IMPROPER` must go into `no_helmet`.
* Keep a separate **external test set** of internet/phone/webcam images that are never used for training or choosing settings.
* Name files `<source>__<number>.jpg` (for example `rider01__003.jpg`) so images of one person/video stay in one split.

Raw layout:

```
raw_images/
  proper_helmet/     rider01__000.jpg  ...
  improper_helmet/   ...
  no_helmet/         ...
```

## Step 2 — split and audit

```
pip install -r ../requirements.txt
python prepare_dataset.py split --raw raw_images --out helmet_dataset
python prepare_dataset.py audit --dataset helmet_dataset
```

Fix anything the audit reports (empty classes, strong imbalance, the same or near-identical image in train and test) before training. The resulting structure is exactly what training expects:

```
helmet_dataset/
  train/  improper_helmet/  no_helmet/  proper_helmet/
  val/    improper_helmet/  no_helmet/  proper_helmet/
  test/   improper_helmet/  no_helmet/  proper_helmet/
external_images/                      # separate unseen set, same class folder names
  improper_helmet/  no_helmet/  proper_helmet/
```

## Step 3 — train

```
python train_3class.py --data helmet_dataset --epochs 60            # CPU is slow
python train_3class.py --data helmet_dataset --epochs 60 --device 0 # GPU (Colab works)
```

It starts from the ImageNet-pretrained `yolo11m-cls.pt` and trains with colour/brightness jitter, random zoom, flips, random erasing, RandAugment, dropout and early stopping. The script prints the exact path of the finished `best.pt` at the end (Ultralytics places it under `runs/classify/...`); use that path in the next steps. If results on the external set are weak, the usual fix is more varied photos in the weak class, not more epochs. Tune `hsv_*`, `scale`, `dropout` only after looking at `errors.csv`.

## Step 4 — evaluate on images the model has never seen

```
python evaluate_model.py --model <path printed by train_3class.py> --data helmet_dataset/test --out eval_test
python evaluate_model.py --model <path printed by train_3class.py> --data external_images       --out eval_external
```

You get accuracy, per-class precision/recall/F1, a confusion matrix (including an `UNABLE TO DETERMINE` column), the list of mistakes (`errors.csv`) and a picture of the matrix. mAP does not apply to a classifier. Report the numbers exactly as printed; the external-set numbers are the ones that describe real-world behaviour, and they will normally be lower than the test-split numbers. Try `--threshold 50|60|70` and `--preprocess pad_square` here and keep whichever measures better on the **validation**-style data, then confirm once on the external set.

## Step 5 — put the new model into the app

1. Copy `model/best.pt` to a backup name (for example `model/best_2class_backup.pt`).
2. Copy the new `best.pt` to `model/best.pt`.
3. Restart the app. If the class names are `proper_helmet`, `improper_helmet`, `no_helmet`, the app detects the new class automatically and enables NO HELMET results and the third probability. No code changes are needed. History in `data/` is kept.

## Optional later step: several people in one image

Per-person results need a detector that finds each head/person first (for example a YOLO11 detection model trained on helmet / no-helmet / improper boxes), then classifies each one. That requires bounding-box-labelled data and is a separate project; it is not part of this change.
