# Project 4 — Credit Risk Assessment

**Introduction to Data Science.** Complete project, all four members.

Dataset: UCI Statlog (German Credit) — 1,000 loan applicants, 20 features
(48 after encoding), predicting good vs bad credit risk.

---

## How to open this

Nothing needs installing. **Double-click these two files and they open in your
web browser:**

| File | What it is |
|---|---|
| `Person4/Person4_Guide_Explained.html` | **Open this first.** Explains the whole project from zero — the data, all three models, and every metric. Written for someone who hasn't seen the project before. |
| `Person4/Person4_Report.html` | The formal write-up, with all 12 charts embedded. |

Then, before the discussion, read
`Person4/VIVA_STUDY_NOTES.md` — it's every likely question with an
answer ready.

To run the code, `Person4/Person4_Evaluation.ipynb` opens in Google
Colab (File → Upload notebook).

---

## What's in each folder

### `Person1/` — Data Collection & Preprocessing
The cleaned dataset, split 800 train / 200 test. One-hot encoding of the
categorical columns (41 indicator columns), standard scaling of the 7 numeric
columns. `final_processed/` holds the four CSVs everything else reads from.

### `Person2/` — Model Building
Three trained baseline models: Logistic Regression, Random Forest, and a
Neural Network (48 → 64 → 32 → 1).

### `Person3/` — Modification & Hyperparameter Tuning
Two modified networks: one with **class weights** to handle the 70/30 class
imbalance plus early stopping, and one adding **HeNormal weight initialization**.
Learning rate and batch size experiments.

### `Person4/` — Evaluation, Importance, Visualization, Selection
Scoring all five models on the 200 unseen test rows, choosing the final model
with justification, feature importance, weight/bias visualisation, and
predictions on new applicants. See its own `README.md` for the full contents.

---

## The result

**Final model: the tuned Neural Network**, chosen on **recall for the bad-credit
class** rather than accuracy.

| | Tuned NN | HeNormal NN | Logistic Regression |
|---|---|---|---|
| Defaulters caught | **46 of 60 (77%)** | 44 of 60 (73%) | 35 of 60 (58%) |
| Bad loans approved | **14** | 16 | 25 |
| Accuracy | 0.790 | 0.785 | **0.800** |
| ROC-AUC | 0.850 | 0.839 | 0.835 |

Logistic Regression is the more accurate model. The network was chosen anyway,
because approving a defaulter costs the bank its principal while turning away a
good customer costs only the interest — and the recall advantage held across all
15 retrains under different random seeds.

---

## Three things the whole team should know before the discussion

1. **The scaler was fitted before the train/test split** — data leakage. Measured
   impact: accuracy 0.0000, ROC-AUC at most 0.001. Real error, no effect on
   conclusions.
2. **One of the three assigned modifications is still missing.** Class weights and
   weight initialization (HeNormal) are both done; `ModelCheckpoint` is not. What to
   say about it is in `Person4/VIVA_STUDY_NOTES.md` §5.2.
3. **No random seed was set**, so the neural network's reported numbers are one
   draw from a distribution — and a lucky one. Retraining 15 times gives accuracy
   0.740–0.775 against the 0.790 reported.

All three are explained in full, with what to say about each, in
`Person4/VIVA_STUDY_NOTES.md`.

---

## Grading sheet coverage

| Row | Marks | Where |
|---|---|---|
| Dataset Understanding & EDA | 2 | Person 1 |
| Data Cleaning & Preprocessing | 3 | Person 1 |
| Visualization & Before/After Comparison | 2 | Person 1 |
| Feature Selection / Engineering & ML Preparation | 2 | Person 1 |
| Implementation of 3 Different ML Models | 3 | Person 2 |
| Model Evaluation & Comparisons | 3 | **Person 4** |
| Confusion Matrix, Interpretation & Final Model Selection | 2 | **Person 4** |
| Individual Question / Discussion | 3 | everyone |
