"""Streamlit app: recognise handwritten Sinhala letters.  Run:  streamlit run app.py"""
import io
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from evaluate import evaluate, load_models, predict_proba
from imaging import GLYPHS, load_test_data, preprocess_image
# Streamlit Cloud runs from the repository root, so move to this file's folder
os.chdir(os.path.dirname(os.path.abspath(__file__)))
SAMPLE = "data/test_upload.zip"
st.set_page_config(page_title="Sinhala Handwriting Recognition", page_icon="අ", layout="wide")
st.title("Sinhala Handwritten Letter Recognition")
st.caption("A CNN ensemble trained on the Sinhala Handwritten Character Image Dataset (children's handwriting, 18 letters).")

if not os.path.exists("models/meta.json"):
    st.error("No trained models found. Run `python prepare_data.py` and `python train.py` first.")
    st.stop()


@st.cache_resource
def get_models():
    return load_models("models")


models, meta = get_models()
classes = meta["classes"]
label = lambda c: f"{GLYPHS.get(c, '')} {c}".strip()


def gallery(X, idxs, res, cols=6):
    for s in range(0, len(idxs), cols):
        for col, i in zip(st.columns(cols), idxs[s:s + cols]):
            cap = f"pred: {res['pred_names'][i]} ({res['conf'][i]:.0%})"
            if res["labeled"]:
                cap = f"true: {classes[res['true'][i]]}\n" + cap
            col.image(Image.fromarray(X[i]).resize((96, 96), Image.BICUBIC), caption=cap)


tab_one, tab_test, tab_model, tab_about = st.tabs(["Recognise a letter", "Test-set evaluation", "Model results", "About"])

# ------------------------------------------------------------ one image
with tab_one:
    st.write("Upload a photo of **one** handwritten letter (dark pencil or pen on light paper, letter filling most of the picture).")
    left, right = st.columns([1, 1.3], gap="large")
    with left:
        up = st.file_uploader("Image of a handwritten letter", type=["png", "jpg", "jpeg"])
        with st.expander("Or use the camera"):
            cam = st.camera_input("Take a photo")
        file = up or cam
    if file is not None:
        try:
            img = Image.open(file)
            arr = preprocess_image(img)
            probs = predict_proba(models, arr[None])[0]
            order = np.argsort(-probs)[:3]
            top = classes[order[0]]
            with left:
                c1, c2 = st.columns(2)
                c1.image(img, caption="Your image", width=240)
                c2.image(Image.fromarray(arr).resize((192, 192), Image.NEAREST), caption="What the model sees (64x64)")
            with right:
                st.subheader("Prediction")
                st.markdown(f"<div style='font-size:96px;line-height:1.1'>{GLYPHS.get(top, '')}</div>", unsafe_allow_html=True)
                st.metric(f"Letter: {top}", f"{probs[order[0]]:.1%} confidence")
                if probs[order[0]] < 0.5:
                    st.warning("The model is not sure. Try a clearer photo of a single letter. It only knows these 18 letters.")
                st.write("Top 3 guesses")
                st.bar_chart(pd.Series({label(classes[i]): float(probs[i]) for i in order}), horizontal=True)
        except Exception as e:
            st.error(f"Could not process the image: {e}")
    else:
        with right:
            st.info("Upload or capture an image to see the prediction.")
    st.caption("The model recognises only: " + ", ".join(label(c) for c in classes) + ".")

# ------------------------------------------------------------ test set
with tab_test:
    st.write("Upload a test file (ZIP of images with `labels.csv`, or an NPZ file), run the model and inspect the results.")
    a, b = st.columns([2, 1])
    test_file = a.file_uploader("Test data", type=["zip", "npz"], key="test")
    if os.path.exists(SAMPLE):
        with open(SAMPLE, "rb") as f:
            b.download_button("Download sample test file", f, "test_upload.zip")
    if st.button("Run model on test data", type="primary", disabled=test_file is None):
        try:
            with st.spinner("Running the ensemble..."):
                X, y, names = load_test_data(io.BytesIO(test_file.getvalue()), test_file.name)
                st.session_state["out"] = (X, y, names, evaluate(models, classes, X, y))
        except Exception as e:
            st.session_state.pop("out", None)
            st.error(f"Could not process the file: {e}")
    out = st.session_state.get("out")
    if out is not None:
        X, y, names, res = out
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Images", len(X))
        if res["labeled"]:
            c2.metric("Accuracy", f"{res['accuracy']:.2%}")
            c3.metric("Macro F1", f"{res['macro_f1']:.3f}")
            c4.metric("Top-3 accuracy", f"{res['top3_accuracy']:.2%}")
            l, r = st.columns(2)
            with l:
                st.subheader("Confusion matrix")
                fig, ax = plt.subplots(figsize=(6.5, 5.6))
                cm = res["cm"]
                ax.imshow(cm, cmap="Blues")
                ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=7)
                ax.set_yticks(range(len(classes)), classes, fontsize=7)
                ax.set_xlabel("Predicted"); ax.set_ylabel("True")
                for i in range(len(classes)):
                    for j in range(len(classes)):
                        if cm[i, j]:
                            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6,
                                    color="white" if cm[i, j] > cm.max() / 2 else "black")
                fig.tight_layout()
                st.pyplot(fig)
            with r:
                st.subheader("Per-letter metrics")
                rep = pd.DataFrame(res["report"]).T.loc[classes + ["macro avg", "weighted avg"]]
                rep["support"] = rep["support"].astype(int)
                st.dataframe(rep.round(3), height=520)
            st.subheader(f"Misclassified images ({len(res['wrong'])})")
            if len(res["wrong"]):
                gallery(X, list(res["wrong"][:18]), res)
            else:
                st.success("No misclassified images.")
        else:
            c2.metric("Labels", "not provided")
            st.warning("No labels found, so only predictions are shown.")
        st.subheader("Sample predictions")
        gallery(X, list(range(min(12, len(X)))), res)
        table = pd.DataFrame({"filename": names, "predicted": res["pred_names"], "confidence": res["conf"].round(4)})
        if res["labeled"]:
            table.insert(1, "true", [classes[i] for i in res["true"]])
            table["correct"] = res["true"] == res["pred"]
        st.download_button("Download predictions (CSV)", table.to_csv(index=False), "predictions.csv", "text/csv")

# ------------------------------------------------------------ model results
with tab_model:
    s = meta["split"]
    st.write(f"Stratified split: {s['train']} training, {s['val']} validation, {s['test']} test images. "
             "The test images were used only once, at the end.")
    comp = pd.DataFrame(meta["comparison"]).set_index("model")
    st.dataframe(comp.style.format("{:.3f}").highlight_max(axis=0, color="#d4edda"))
    st.caption(f"Average accuracy of the individual tuned CNNs: {meta['member_accuracy_mean_std'][0]:.3f} "
               f"(standard deviation {meta['member_accuracy_mean_std'][1]:.3f}).")
    imgs = [("reports/model_comparison.png", "Model comparison"), ("reports/confusion_matrix.png", "Confusion matrix (ensemble)"),
            ("reports/per_class_f1.png", "F1 per letter"), ("reports/training_curves.png", "Training curves (first CNN)"),
            ("reports/misclassified_examples.png", "Misclassified test images")]
    cols = st.columns(2)
    for k, (p, cap) in enumerate([i for i in imgs if os.path.exists(i[0])]):
        cols[k % 2].image(p, caption=cap)
    with st.expander("Hyper-parameter tuning"):
        st.write(f"Random search over {meta['n_tuning_configs']} settings, judged on validation macro F1. Search space:")
        st.json(meta["search_space"])
        st.write("Best settings (used for the final models):")
        st.json(meta["best_params"])
        if os.path.exists("reports/tuning_results.csv"):
            st.dataframe(pd.read_csv("reports/tuning_results.csv"))

# ------------------------------------------------------------ about
with tab_about:
    st.markdown("""
**Data.** Sinhala Handwritten Character Image Dataset (Kaggle), 1,866 photos of 18 letters written by primary-school students.
Please cite the dataset and check its licence on the Kaggle page.

**Pipeline.** grayscale, auto-contrast, pad to square, resize to 64x64. Five CNNs (two convolutions per block, three blocks) are trained with
class-weighted loss and random rotation, zoom and shift. Their probabilities are averaged (soft voting).

**Limitations.**
- Only 18 of the Sinhala letters are covered, so any other letter will be forced into one of them.
- The training photos are children's pencil writing on lined paper; very different styles, pens or backgrounds may be recognised less well.
- Some classes have few images (the smallest has 27), so their scores are less reliable.
- The test set is small, so accuracy has a wide margin of error.
""")
