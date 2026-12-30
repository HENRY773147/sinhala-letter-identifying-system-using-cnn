# Sinhala Handwritten Letter Recognition (CNN ensemble + Streamlit app)

Recognises 18 handwritten Sinhala letters from photos. Local (Sri Lankan) dataset, CNN models in PyTorch,
a baseline for comparison, hyper-parameter tuning, a voting ensemble and a Streamlit app.

## 1. Setup
```
python -m venv venv
venv\Scripts\activate            # Linux/Mac: source venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu     # optional: smaller CPU-only PyTorch
python -m pip install -r requirements.txt
```

Run these commands from the project directory after activating `venv`. Using `python -m pip` makes pip run through the active Python interpreter, avoiding a `pip.exe` launcher that may still reference an old location if the virtual environment was moved. If the environment itself was moved, recreate it in this directory before installing dependencies.

## 2. Data
Download the *Sinhala Handwritten Character Image Dataset* from Kaggle (check its licence and cite it), unzip it and put the folder here:
```
data/raw/Sinhala-Handwritten-Letters/Letter_A/..., Letter_Ba/..., (18 folders)
```

## 3. Run
```
python prepare_data.py       # preprocessing + 70/15/15 split (about 1 minute)
python train.py --quick      # optional: a very short run to check everything works
python train.py              # full run: baseline, tuning, 5-CNN ensemble (roughly 20-40 minutes on a laptop CPU)
streamlit run app.py
```
In the app: **Recognise a letter** (upload or camera), **Test-set evaluation** (upload `data/test_upload.zip`, then *Run model on test data*),
**Model results** (tables and figures) and **About**.

## 4. What each step does
| File | Purpose |
|---|---|
| `prepare_data.py` | Preprocessing and split. Output in `data/processed/`, report in `preprocessing_report.json`, test file `data/test_upload.zip` |
| `imaging.py` | Preprocessing function shared by training and the app, class names, Sinhala glyphs, test-file loader |
| `baseline.py` | Logistic Regression on 32x32 pixels (the baseline) |
| `model.py`, `training.py` | CNN definition, augmentation, training loop with early stopping |
| `train.py` | Baseline, default CNN, random search, final CNNs, ensemble, tables and figures in `reports/`, models in `models/` |
| `evaluate.py`, `metrics.py` | Ensemble prediction (soft voting) and metrics |
| `app.py` | Streamlit app |

## 5. Preprocessing steps (for the report)
1. 1,866 RGB photos, 128x128 (one is 128x119), 18 classes with 27 to 135 images each (imbalance 5:1).
2. Convert to grayscale (colour carries no information).
3. Auto-contrast, ignoring 1% of extreme pixels (removes lighting and paper-shade differences).
4. Pad to a square with the median paper shade, then resize to 64x64.
5. Stratified split with a fixed seed: 1,306 train / 280 validation / 280 test.
6. Class imbalance is handled with class weights in the loss, and judged with macro F1 and per-letter metrics.

## 6. Models and tuning
- **Baseline:** Logistic Regression on pixels, regularisation C chosen on the validation set. On the test set it scores
  **accuracy 0.507, macro F1 0.474** (this split, seed 42).
- **CNN:** three blocks of two 3x3 convolutions with batch norm and ReLU, max pooling, 2x2 average pooling, two dense layers with dropout.
  Trained with Adam, class-weighted cross-entropy, random rotation/zoom/shift/brightness augmentation, learning-rate reduction on plateau and early stopping.
- **Tuning:** random search (8 settings by default) over learning rate, dropout, filter widths, augmentation strength and batch size, judged on validation macro F1.
  Results in `reports/tuning_results.csv`.
- **Final model:** the best settings trained with 5 different random seeds; the five CNNs vote by averaging their probabilities.
- The test set is used once, at the end. Results are in `reports/model_comparison.csv`, `per_class_metrics.csv` and the figures.

## 7. Deployment (Streamlit Community Cloud)
1. Run training locally first, then push these to a GitHub repository: all `.py` files, `requirements.txt`, `models/` and `reports/`.
   Do not push `data/` (it holds the dataset images; check the licence).
2. In `requirements.txt` uncomment the `--extra-index-url` line so the CPU-only PyTorch is installed.
3. On share.streamlit.io choose the repository, the branch and `app.py`, then deploy. Put the app link in your report.

## 8. Limitations
Only 18 letters; children's pencil writing on lined paper; small classes (the smallest has 27 images); small test set, so accuracy has a wide margin of error.

## 9. Citation
Cite the Kaggle dataset, PyTorch, scikit-learn and Streamlit in the report.
