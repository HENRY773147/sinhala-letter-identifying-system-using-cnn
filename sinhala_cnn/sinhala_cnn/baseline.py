"""Baseline: Logistic Regression on the raw pixels (32x32 after 2x2 average pooling)."""
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def pixels(X):
    n = len(X)
    return X.reshape(n, 32, 2, 32, 2).mean(axis=(2, 4)).reshape(n, -1) / 255.0


def run_baseline(Xtr, ytr, Xva, yva, n_classes):
    """Choose the regularisation C on the validation set, return (model, best C, table of tried C)."""
    best, tried = None, []
    for C in (0.001, 0.01, 0.1, 1.0):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=400, class_weight="balanced"))
        m.fit(pixels(Xtr), ytr)
        f1 = f1_score(yva, m.predict(pixels(Xva)), average="macro")
        tried.append({"C": C, "val_macro_f1": round(float(f1), 4)})
        if best is None or f1 > best[0]:
            best = (f1, m, C)
    return best[1], best[2], tried
