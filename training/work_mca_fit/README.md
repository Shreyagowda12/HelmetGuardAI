# C work MCA helmet fit training

The training run uses the Incorrect way and Correct way folders under
C:\work_mca. It samples a balanced set from the four helmet styles after
excluding duplicate hashes and hashes associated with multiple style or
label combinations. The filename and dataset labels come from the folders.

Each fold trains on two helmet styles, selects a classifier using a third
style, and tests it on the fourth. The metrics use one held-out prediction
per image. The candidate weights are then refit on the sampled images from
all four styles. The held-out scores measure the fold models and estimate
cross-style generalization for this method. The refit weights have no
separate labeled test set.

Reproduce from the HelmetGuardAI project directory in PowerShell:

    python -m pip install scikit-learn
    python -B training/train_grouped_fit.py --dataset C:/work_mca --out training/work_mca_fit --per-style-class 128

The labels are folder-level fit labels. Capture sessions, strap visibility,
and real weather are not independently annotated in this run.

## Run result

The two folders contained 28,716 files and 11,486 distinct image hashes.
One ambiguous digest was excluded. The benchmark used 1,024 images, with
128 per class and style. It correctly classified 465 of 1,024 held-out
images (45.41%). It identified 209 of 512 improper images (40.82%).
The candidate remains in this training folder because its held-out accuracy
is below the 50% baseline for these equally represented classes.

| Held-out helmet style | Accuracy | Improper recall |
| --- | ---: | ---: |
| Full-Face | 58.59% | 72.66% |
| Half-Face | 39.06% | 44.53% |
| Modular | 39.84% | 13.28% |
| Off-Road | 44.14% | 32.81% |

- metrics.json contains the split-level scores and confusion matrices.
- held_out_predictions.csv contains the expected and predicted label for every example.
- manifest.csv records the file paths and hashes.
- candidate.npz contains the refit classifier head weights.
