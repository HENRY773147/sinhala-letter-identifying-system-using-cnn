"""Shared image handling. The SAME preprocessing is used for training, testing and the app."""
import csv
import io
import os
import zipfile

import numpy as np
from PIL import Image, ImageOps

IMG = 64
# Folder names in the dataset are Letter_<Name>; the order below is alphabetical, as the folders sort.
CLASSES = ["A", "Ba", "Dha", "Ga", "Ha", "I", "Ka", "La", "Ma", "Na", "Pa", "Ra", "Sa", "Ta", "Tha", "U", "Wa", "Ya"]
# Sinhala letter shown in the app for each class. PLEASE VERIFY these against the dataset.
GLYPHS = {"A": "අ", "Ba": "බ", "Dha": "ද", "Ga": "ග", "Ha": "හ", "I": "ඉ", "Ka": "ක", "La": "ල", "Ma": "ම",
          "Na": "න", "Pa": "ප", "Ra": "ර", "Sa": "ස", "Ta": "ට", "Tha": "ත", "U": "උ", "Wa": "ව", "Ya": "ය"}
IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def preprocess_image(img):
    """PIL image (any size or mode) -> uint8 array (64, 64).

    1. grayscale          (the photos are RGB but colour carries no information)
    2. auto-contrast      (removes differences in lighting and paper shade; 1% of extreme pixels ignored)
    3. pad to a square    (with the median paper shade, so the letter is never stretched)
    4. resize to 64 x 64
    """
    g = ImageOps.grayscale(img.convert("RGB"))
    g = ImageOps.autocontrast(g, cutoff=1)
    g = ImageOps.pad(g, (IMG, IMG), Image.LANCZOS, color=int(np.median(np.asarray(g))))
    return np.asarray(g, dtype=np.uint8)


def to_model_input(X):
    """uint8 (N,64,64) -> float32 (N,1,64,64) with values in 0..1."""
    return (X.astype(np.float32) / 255.0)[:, None, :, :]


def load_folder(root):
    """Processed images stored as root/<class>/*.png -> (images, labels as class names)."""
    X, y = [], []
    for c in CLASSES:
        d = os.path.join(root, c)
        for fn in sorted(os.listdir(d)):
            if fn.lower().endswith(".png"):
                X.append(np.asarray(Image.open(os.path.join(d, fn)).convert("L"), dtype=np.uint8))
                y.append(c)
    return np.stack(X), np.array(y)


def _clean_label(s):
    s = str(s).strip()
    if s.lower().startswith("letter_"):
        s = s[7:]
    for c in CLASSES:  # case-insensitive match to a known class
        if s.lower() == c.lower():
            return c
    return s


def load_test_data(file, filename):
    """Raw test images -> (processed images (N,64,64), labels or None, file names).

    .zip : images (jpg/png...) plus optional labels.csv (filename,label). Without labels.csv the label is
           taken from the parent folder name (Letter_Ka/...) when it matches a class.
    .npz : array 'images' (N,H,W) or (N,H,W,3) and optional 'labels'.
    """
    ext = os.path.splitext(filename.lower())[1]
    if ext == ".npz":
        d = np.load(file, allow_pickle=False)
        if "images" not in d.files:
            raise ValueError("NPZ must contain an 'images' array")
        X = np.stack([preprocess_image(Image.fromarray(a.astype(np.uint8))) for a in d["images"]])
        y = np.array([_clean_label(v) for v in d["labels"]]) if "labels" in d.files else None
        return X, y, [f"sample_{i}" for i in range(len(X))]
    if ext != ".zip":
        raise ValueError("Unsupported file type. Upload a .zip or .npz file")

    z = zipfile.ZipFile(file)
    names = [n for n in z.namelist() if not n.endswith("/") and "__MACOSX" not in n]
    label_map = None
    for n in names:
        if os.path.basename(n).lower() == "labels.csv":
            rows = csv.DictReader(io.StringIO(z.read(n).decode("utf-8-sig")))
            label_map = {os.path.basename(r["filename"]): _clean_label(r["label"]) for r in rows}
    imgs = sorted(n for n in names if n.lower().endswith(IMG_EXT))
    if label_map is not None:
        imgs = [n for n in imgs if os.path.basename(n) in label_map]
    if not imgs:
        raise ValueError("No images found in the ZIP")
    X = np.stack([preprocess_image(Image.open(io.BytesIO(z.read(n)))) for n in imgs])
    fnames = [os.path.basename(n) for n in imgs]
    if label_map is not None:
        y = np.array([label_map[f] for f in fnames])
    else:
        parents = [_clean_label(os.path.basename(os.path.dirname(n))) for n in imgs]
        y = np.array(parents) if all(p in CLASSES for p in parents) else None
    return X, y, fnames
