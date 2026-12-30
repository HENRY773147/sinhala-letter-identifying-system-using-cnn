"""Step 2 - Baseline, tuned CNN and 5-CNN voting ensemble, all scored once on the test set.

Run:  python train.py            (full run; roughly 20-40 minutes on a laptop CPU)
      python train.py --quick    (small run to check that everything works, a few minutes)
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from baseline import pixels, run_baseline
from imaging import CLASSES, load_folder
from metrics import summarise
from training import predict_probs, to_tensor, train_cnn, val_macro_f1

SEED = 42
DEFAULT = {"lr": 1e-3, "dropout": 0.3, "filters": [32, 64, 128], "aug": 1.0, "batch": 32}
SPACE = {"lr": "log-uniform 3e-4 .. 3e-3", "dropout": [0.2, 0.3, 0.4, 0.5],
         "filters": [[16, 32, 64], [32, 64, 128], [48, 96, 192]], "aug": [0.5, 1.0, 1.5], "batch": [32, 64]}


def sample_params(rng):
    return {"lr": float(np.round(np.exp(rng.uniform(np.log(3e-4), np.log(3e-3))), 5)),
            "dropout": float(rng.choice(SPACE["dropout"])),
            "filters": [int(v) for v in SPACE["filters"][rng.randint(3)]],
            "aug": float(rng.choice(SPACE["aug"])), "batch": int(rng.choice(SPACE["batch"]))}


def row(name, s):
    return {"model": name, "accuracy": s["accuracy"], "macro_f1": s["macro_f1"],
            "weighted_f1": s["weighted_f1"], "top3_accuracy": s["top3_accuracy"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-iter", type=int, default=8, help="random-search configurations")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--members", type=int, default=5, help="CNNs in the voting ensemble")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.n_iter, a.epochs, a.patience, a.members = 2, 8, 4, 3
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    t0 = time.time()

    # ---------------- data ----------------
    D = {}
    for s in ("train", "val", "test"):
        X, y = load_folder(f"data/processed/{s}")
        D[s] = (X, np.array([CLASSES.index(c) for c in y]))
    (Xtr, ytr), (Xva, yva), (Xte, yte) = D["train"], D["val"], D["test"]
    print(f"train={len(ytr)} val={len(yva)} test={len(yte)}")
    Ttr, Tva, Tte = to_tensor(Xtr), to_tensor(Xva), to_tensor(Xte)
    Ytr, Yva = torch.from_numpy(ytr).long(), torch.from_numpy(yva).long()
    n_cls = len(CLASSES)

    # ---------------- 1. baseline: logistic regression on pixels ----------------
    base, bestC, tried = run_baseline(Xtr, ytr, Xva, yva, n_cls)
    summaries = {"Logistic Regression on pixels (baseline)": summarise(yte, base.predict_proba(pixels(Xte)), CLASSES)}
    print("baseline C values tried:", tried, "-> C =", bestC, f"| test acc {summaries['Logistic Regression on pixels (baseline)']['accuracy']:.3f}")

    # ---------------- 2. CNN with default settings (to show what tuning adds) ----------------
    m0, _ = train_cnn(DEFAULT, Ttr, Ytr, Tva, Yva, n_cls, SEED, a.epochs, a.patience)
    summaries["CNN, default settings"] = summarise(yte, predict_probs(m0, Tte), CLASSES)
    print(f"default CNN test acc {summaries['CNN, default settings']['accuracy']:.3f}  ({time.time() - t0:.0f}s)")

    # ---------------- 3. random search (fit on train, judged on validation macro F1) ----------------
    rng = np.random.RandomState(SEED)
    rows = []
    for i in range(a.n_iter):
        p = sample_params(rng)
        m, h = train_cnn(p, Ttr, Ytr, Tva, Yva, n_cls, SEED, a.epochs, a.patience)
        rows.append({**p, "filters": str(p["filters"]), "epochs_run": len(h["val_loss"]),
                     "val_loss": min(h["val_loss"]), "val_macro_f1": val_macro_f1(m, Tva, Yva)})
        print(f"[{i + 1}/{a.n_iter}] {p} -> val macro F1 {rows[-1]['val_macro_f1']:.3f}  ({time.time() - t0:.0f}s)")
    tuning = pd.DataFrame(rows).sort_values(["val_macro_f1", "val_loss"], ascending=[False, True]).reset_index(drop=True)
    tuning.to_csv("reports/tuning_results.csv", index=False)
    b = tuning.iloc[0]
    best = {"lr": float(b["lr"]), "dropout": float(b["dropout"]), "filters": json.loads(b["filters"]),
            "aug": float(b["aug"]), "batch": int(b["batch"])}
    print("best settings:", best)

    # ---------------- 4. final models: best settings, different random seeds ----------------
    members, hists, probs_te, member_files = [], [], [], []
    for k in range(a.members):
        m, h = train_cnn(best, Ttr, Ytr, Tva, Yva, n_cls, SEED + k, a.epochs, a.patience)
        members.append(m); hists.append(h); probs_te.append(predict_probs(m, Tte))
        f = f"cnn_member_{k}.pt"
        torch.save({"state_dict": m.state_dict(), "filters": best["filters"], "dropout": best["dropout"],
                    "classes": CLASSES}, os.path.join("models", f))
        member_files.append(f)
        print(f"member {k}: test acc {summarise(yte, probs_te[-1], CLASSES)['accuracy']:.3f}  ({time.time() - t0:.0f}s)")
    member_sums = [summarise(yte, p, CLASSES) for p in probs_te]
    summaries["CNN, tuned (single model)"] = member_sums[0]
    ens_probs = np.mean(probs_te, axis=0)  # soft voting: average the class probabilities
    ens = summarise(yte, ens_probs, CLASSES)
    summaries[f"CNN voting ensemble ({a.members} models)"] = ens

    # ---------------- results ----------------
    table = pd.DataFrame([row(n, s) for n, s in summaries.items()]).set_index("model")
    table.loc[f"Mean of the {a.members} individual tuned CNNs"] = [
        np.mean([s[c] for s in member_sums]) for c in table.columns]
    table = table.loc[["Logistic Regression on pixels (baseline)", "CNN, default settings", "CNN, tuned (single model)",
                       f"Mean of the {a.members} individual tuned CNNs", f"CNN voting ensemble ({a.members} models)"]]
    table.round(4).to_csv("reports/model_comparison.csv")
    print("\n", table.round(4).to_string())

    per_class = {c: {k: float(ens["report"][c][k]) for k in ("precision", "recall", "f1-score", "support")} for c in CLASSES}
    pd.DataFrame(per_class).T.round(3).to_csv("reports/per_class_metrics.csv")
    member_acc = [s["accuracy"] for s in member_sums]
    meta = {"classes": CLASSES, "member_files": member_files, "best_params": best, "default_params": DEFAULT,
            "search_space": SPACE, "n_tuning_configs": a.n_iter, "baseline_C": bestC, "baseline_C_tried": tried,
            "split": {"train": len(ytr), "val": len(yva), "test": len(yte)},
            "comparison": table.reset_index().round(4).to_dict(orient="records"),
            "per_class": per_class, "member_test_accuracy": member_acc,
            "member_accuracy_mean_std": [float(np.mean(member_acc)), float(np.std(member_acc))],
            "confusion_matrix": ens["cm"].tolist(), "training_minutes": round((time.time() - t0) / 60, 1)}
    json.dump(meta, open("models/meta.json", "w"), indent=2)
    json.dump(hists[0], open("models/history.json", "w"))

    # ---------------- figures ----------------
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for a_, col in zip(ax, ["accuracy", "macro_f1"]):
        t = table[col]
        a_.barh([n.replace(" (", "\n(") for n in t.index], t.values,
                color=["#8da0b6"] * (len(t) - 1) + ["#e45756"])
        a_.set_title(col.replace("_", " ") + " on the test set"); a_.set_xlim(0, 1)
    plt.tight_layout(); plt.savefig("reports/model_comparison.png", dpi=130); plt.close()

    plt.figure(figsize=(9, 7.6))
    cm = ens["cm"]
    plt.imshow(cm, cmap="Blues")
    plt.xticks(range(n_cls), CLASSES, rotation=90); plt.yticks(range(n_cls), CLASSES)
    for i in range(n_cls):
        for j in range(n_cls):
            if cm[i, j]:
                plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                         color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Confusion matrix: voting ensemble, test set")
    plt.tight_layout(); plt.savefig("reports/confusion_matrix.png", dpi=130); plt.close()

    f1 = pd.Series({c: per_class[c]["f1-score"] for c in CLASSES}).sort_values()
    plt.figure(figsize=(6, 5.2)); f1.plot.barh(color="#4c78a8"); plt.xlim(0, 1)
    plt.title("F1 score per letter (ensemble, test set)"); plt.tight_layout()
    plt.savefig("reports/per_class_f1.png", dpi=130); plt.close()

    h = hists[0]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(h["train_loss"], label="train"); ax[0].plot(h["val_loss"], label="validation"); ax[0].set_title("Loss"); ax[0].legend()
    ax[1].plot(h["train_acc"], label="train"); ax[1].plot(h["val_acc"], label="validation"); ax[1].set_title("Accuracy"); ax[1].legend()
    for x in ax: x.set_xlabel("epoch")
    plt.tight_layout(); plt.savefig("reports/training_curves.png", dpi=130); plt.close()

    wrong = np.where(ens["pred"] != yte)[0][:24]
    if len(wrong):
        cols = 8
        fig, ax = plt.subplots(int(np.ceil(len(wrong) / cols)), cols, figsize=(11, 1.7 * np.ceil(len(wrong) / cols)), squeeze=False)
        for x in ax.flat: x.axis("off")
        for x, i in zip(ax.flat, wrong):
            x.imshow(Xte[i], cmap="gray", vmin=0, vmax=255)
            x.set_title(f"{CLASSES[yte[i]]} -> {CLASSES[ens['pred'][i]]}", fontsize=8)
        plt.suptitle("Misclassified test images (true -> predicted)"); plt.tight_layout()
        plt.savefig("reports/misclassified_examples.png", dpi=130); plt.close()
    print(f"\nDone in {(time.time() - t0) / 60:.1f} minutes. Models saved in models/, figures and tables in reports/.")
