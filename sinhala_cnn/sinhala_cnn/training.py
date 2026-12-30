"""Training helpers (PyTorch)."""
import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

from imaging import to_model_input
from model import SinhalaCNN


def to_tensor(X):
    return torch.from_numpy(to_model_input(X))


def augment(x, strength):
    """Random small rotation, zoom and shift (letters are never flipped) plus brightness/contrast jitter.
    strength 0 = no augmentation; 1 = rotate +-12 deg, zoom +-10%, shift +-8%."""
    if strength <= 0:
        return x
    b = x.size(0)
    ang = (torch.rand(b) * 2 - 1) * math.radians(12 * strength)
    sc = 1 + (torch.rand(b) * 2 - 1) * 0.10 * strength
    tx = (torch.rand(b) * 2 - 1) * 0.08 * strength
    ty = (torch.rand(b) * 2 - 1) * 0.08 * strength
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)  # (b, 2, 3)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    c = 1 + (torch.rand(b, 1, 1, 1) * 2 - 1) * 0.2 * strength
    br = (torch.rand(b, 1, 1, 1) * 2 - 1) * 0.1 * strength
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    return ((x - m) * c + m + br).clamp(0, 1)


@torch.no_grad()
def predict_probs(model, X, bs=256):
    model.eval()
    return np.concatenate([torch.softmax(model(X[i:i + bs]), 1).numpy() for i in range(0, len(X), bs)])


def train_cnn(params, Xtr, ytr, Xva, yva, n_classes, seed, epochs, patience, verbose=False):
    """Train one CNN. Early stopping on validation loss; the best epoch's weights are returned."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = SinhalaCNN(n_classes, tuple(params["filters"]), params["dropout"])
    opt = torch.optim.Adam(model.parameters(), lr=params["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    counts = torch.bincount(ytr, minlength=n_classes).float()
    loss_fn = nn.CrossEntropyLoss(weight=counts.sum() / (n_classes * counts.clamp(min=1)))  # balance classes
    bs = params["batch"]
    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best, best_state, bad = float("inf"), None, 0

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr))
        tl, tc = 0.0, 0
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:  # batch norm needs at least 2 samples
                continue
            out = model(augment(Xtr[idx], params["aug"]))
            loss = loss_fn(out, ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += loss.item() * len(idx)
            tc += (out.argmax(1) == ytr[idx]).sum().item()
        model.eval()
        with torch.no_grad():
            vout = model(Xva)
            vl = loss_fn(vout, yva).item()
            va = (vout.argmax(1) == yva).float().mean().item()
        sched.step(vl)
        for k, v in zip(hist, (tl / len(Xtr), vl, tc / len(Xtr), va)):
            hist[k].append(float(v))
        if verbose:
            print(f"   epoch {ep:02d} train loss {hist['train_loss'][-1]:.3f} acc {hist['train_acc'][-1]:.3f} | val loss {vl:.3f} acc {va:.3f}")
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, hist


def val_macro_f1(model, Xva, yva):
    return float(f1_score(yva.numpy(), predict_probs(model, Xva).argmax(1), average="macro"))
