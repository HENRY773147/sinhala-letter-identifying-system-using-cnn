"""Inference with the voting ensemble. torch is imported lazily so the rest can be tested without it."""
import json
import os

import numpy as np

from metrics import summarise


def load_models(models_dir="models"):
    import torch
    from model import SinhalaCNN

    meta = json.load(open(os.path.join(models_dir, "meta.json")))
    models = []
    for f in meta["member_files"]:
        ck = torch.load(os.path.join(models_dir, f), map_location="cpu")
        m = SinhalaCNN(len(ck["classes"]), tuple(ck["filters"]), ck["dropout"])
        m.load_state_dict(ck["state_dict"])
        m.eval()
        models.append(m)
    return models, meta


def predict_proba(models, X, bs=128):
    """Soft voting: average the softmax probabilities of all CNNs. X is uint8 (N,64,64)."""
    import torch
    from imaging import to_model_input

    x = torch.from_numpy(to_model_input(X))
    out = []
    with torch.no_grad():
        for m in models:
            out.append(np.concatenate([torch.softmax(m(x[i:i + bs]), 1).numpy() for i in range(0, len(x), bs)]))
    return np.mean(out, axis=0)


def evaluate(models, classes, X, y=None):
    probs = predict_proba(models, X)
    res = {"probs": probs, "pred": probs.argmax(1), "conf": probs.max(1), "labeled": y is not None}
    res["pred_names"] = [classes[i] for i in res["pred"]]
    if y is not None:
        unknown = sorted(set(map(str, y)) - set(classes))
        if unknown:
            raise ValueError(f"Unknown labels in the test data: {unknown}. Expected one of: {classes}")
        true = np.array([classes.index(c) for c in y])
        res.update(summarise(true, probs, classes), true=true, wrong=np.where(true != res["pred"])[0])
    return res
