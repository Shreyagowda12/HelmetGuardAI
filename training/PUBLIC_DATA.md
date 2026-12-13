# Public helmet presence training

Source: Gajjar, Kandarp; Patel, Nancy; Patel, Ridham; Patel, Krutika;
Dabhi, Chrisha; Trivedi, Himani; Goyani, Mahesh; Bhatt, Chintan (2026),
EdgeVision Dataset, Mendeley Data V1, DOI 10.17632/j82bnw7gsr.1.
The publisher lists CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). The script reads the public GitHub mirror at commit ffda2bb050e85edbde4c00d35d9096b11e9c6284 and crops heads using the published COCO annotations.

Reproduce from the project directory:

    python -m pip install requests
    python -B training/train_public_presence.py --out training/public_presence

The script creates a manifest, fits a class-balanced linear head on frozen
ResNet18 features, and selects regularization on the validation partition.
Filename blocks keep neighboring images together and image hashes exclude
exact and detected near-duplicates across partitions. Capture-session IDs
are unavailable, so session independence remains unverified.

The no-helmet class includes uncovered heads and other head coverings. The experiment measures the classifier
on publisher-annotated crops. It does not measure person detection, head
localization, correct fit, fastening, or bicycle-helmet performance.


## First training run

The run used 288 public traffic images and 535 annotated head crops. The
held-out test contained 48 images and 82 crops. The trained model classified
70 of 82 correctly (85.37%). It recognized 46 of 52 no-helmet crops and 24 of
30 helmet crops. The manifest has no repeated image SHA-256 or filename
block across partitions. This candidate stays in the training folder while
end-to-end localization and comparison with the app's model are pending.

- Weights: public_presence/candidate.npz
- Metrics: public_presence/metrics.json
- Source and split manifest: public_presence/manifest.csv
