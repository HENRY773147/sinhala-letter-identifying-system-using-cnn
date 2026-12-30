"""Step 1 - Preprocessing and train/validation/test split.

Input : data/raw/Sinhala-Handwritten-Letters/Letter_<Name>/*.jpg  (the dataset you downloaded)
Output: data/processed/{train,val,test}/<Class>/*.png   64x64 grayscale images
        data/processed/preprocessing_report.json, data/processed/split_manifest.csv
        data/test_upload.zip   RAW test images + labels.csv, ready to upload in the dashboard
        reports/dataset_samples.png, reports/class_distribution.png

Run:  python prepare_data.py [--src data/raw/Sinhala-Handwritten-Letters]
"""
import argparse
import csv
import json
import os
import shutil
import zipfile
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

from imaging import CLASSES, IMG, IMG_EXT, preprocess_image

SEED = 42

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/raw/Sinhala-Handwritten-Letters")
    ap.add_argument("--out", default="data/processed")
    a = ap.parse_args()
    os.makedirs("reports", exist_ok=True)

    # 1. Collect every image path with its class (class = folder name without 'Letter_')
    items, modes, sizes = [], Counter(), Counter()
    for c in CLASSES:
        folder = os.path.join(a.src, f"Letter_{c}")
        for fn in sorted(os.listdir(folder)):
            if fn.lower().endswith(IMG_EXT):
                p = os.path.join(folder, fn)
                with Image.open(p) as im:
                    modes[im.mode] += 1
                    sizes[im.size] += 1
                items.append((p, c))
    paths = [p for p, _ in items]
    labels = np.array([c for _, c in items])
    counts = Counter(labels)
    print(f"{len(items)} images, {len(counts)} classes; smallest class {min(counts.values())}, largest {max(counts.values())}")

    # 2. Stratified split 70 / 15 / 15 (every class keeps the same proportions in each part)
    idx = np.arange(len(items))
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=labels, random_state=SEED)
    va, te = train_test_split(tmp, test_size=0.50, stratify=labels[tmp], random_state=SEED)
    split_of = {**{i: "train" for i in tr}, **{i: "val" for i in va}, **{i: "test" for i in te}}

    # 3. Preprocess every image (grayscale, auto-contrast, pad to square, resize 64x64) and save as PNG
    for s in ("train", "val", "test"):
        shutil.rmtree(os.path.join(a.out, s), ignore_errors=True)
    manifest = []
    for i, (p, c) in enumerate(items):
        s = split_of[i]
        d = os.path.join(a.out, s, c)
        os.makedirs(d, exist_ok=True)
        stem = os.path.splitext(os.path.basename(p))[0]
        with Image.open(p) as im:
            Image.fromarray(preprocess_image(im)).save(os.path.join(d, stem + ".png"))
        manifest.append((s, c, p))
    with open(os.path.join(a.out, "split_manifest.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "class", "original_file"])
        w.writerows(manifest)

    # 4. Dashboard test file: the RAW test images + labels.csv (so the app runs the full pipeline)
    with zipfile.ZipFile("data/test_upload.zip", "w", zipfile.ZIP_DEFLATED) as z:
        rows = []
        for i in te:
            z.write(paths[i], "images/" + os.path.basename(paths[i]))
            rows.append((os.path.basename(paths[i]), labels[i]))
        z.writestr("labels.csv", "filename,label\n" + "\n".join(f"{f},{l}" for f, l in rows) + "\n")

    # 5. Report
    split_counts = {s: dict(Counter(labels[[i for i in idx if split_of[i] == s]])) for s in ("train", "val", "test")}
    report = {
        "raw_images": len(items), "classes": len(counts),
        "images_per_class": {c: counts[c] for c in CLASSES},
        "imbalance_ratio_largest_to_smallest": round(max(counts.values()) / min(counts.values()), 1),
        "image_modes": dict(modes), "image_sizes": {f"{w}x{h}": n for (w, h), n in sizes.items()},
        "split_sizes": {s: sum(v.values()) for s, v in split_counts.items()},
        "images_per_class_per_split": split_counts,
        "steps": ["load images from 18 class folders", "convert to grayscale", "auto-contrast (cutoff 1%)",
                  "pad to square with median paper shade", f"resize to {IMG}x{IMG}",
                  "stratified 70/15/15 split with fixed seed", "class weights used later to handle imbalance"],
    }
    json.dump(report, open(os.path.join(a.out, "preprocessing_report.json"), "w"), indent=2)
    print(json.dumps({k: report[k] for k in ("split_sizes", "imbalance_ratio_largest_to_smallest", "image_modes", "image_sizes")}, indent=1))

    # 6. Figures: class distribution and processed samples
    plt.figure(figsize=(9, 3.6))
    plt.bar(CLASSES, [counts[c] for c in CLASSES], color="#4c78a8")
    plt.title("Images per class (raw dataset)"); plt.ylabel("Images"); plt.tight_layout()
    plt.savefig("reports/class_distribution.png", dpi=130); plt.close()

    rng = np.random.RandomState(0)
    fig, ax = plt.subplots(3, 6, figsize=(9, 4.8))
    for k, c in enumerate(CLASSES):
        d = os.path.join(a.out, "train", c)
        fn = rng.choice(sorted(os.listdir(d)))
        ax.flat[k].imshow(Image.open(os.path.join(d, fn)), cmap="gray", vmin=0, vmax=255)
        ax.flat[k].set_title(c, fontsize=9); ax.flat[k].axis("off")
    plt.suptitle("Processed 64x64 samples (one per class)"); plt.tight_layout()
    plt.savefig("reports/dataset_samples.png", dpi=130); plt.close()
    print("Done. Processed images in", a.out)
