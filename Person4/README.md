# Person 4 — Evaluation, Feature Importance, Visualization & Final Model Selection

Every file here maps to something the project brief or the cover sheet asks for.
Nothing extra.

---

## Open these

| File | What it is |
|---|---|
| `Person4_Guide_Explained.html` | The whole project explained from zero. Open in a browser. |
| `Person4_Report.html` | The formal write-up, all charts embedded. Open in a browser. |
| `Person4_Evaluation.ipynb` | The code. Opens in Google Colab. |
| `VIVA_STUDY_NOTES.md` | Discussion prep — every likely question with an answer. |

---

## The headline

**Final model: the tuned Neural Network**, chosen on **recall for the bad-credit
class** rather than accuracy.

| | Tuned NN | HeNormal NN | Logistic Regression |
|---|---|---|---|
| Defaulters caught | **46 of 60 (77%)** | 44 of 60 (73%) | 35 of 60 (58%) |
| Bad loans approved | **14** | 16 | 25 |
| Accuracy | 0.790 | 0.785 | **0.800** |
| ROC-AUC | 0.850 | 0.839 | 0.835 |

Five models were compared: Logistic Regression, Random Forest, the baseline neural
network, and Person 3's two modified networks — class weights, and HeNormal weight
initialization.

Logistic Regression is the more accurate model. The network was chosen anyway,
because approving a defaulter costs the bank the principal while turning away a
good customer costs only the interest — and the recall advantage held across all 15
retrains under different random seeds.

Both class-weighted networks take the top two places on recall, well clear of
everything without class weights. That ordering is the clearest evidence that the
class-weight modification, not the architecture, is what did the work.

---

## What each required task produced

| Required by the brief | Delivered as |
|---|---|
| Evaluate the models on the test set | `results/model_comparison.csv`, `results/classification_reports.txt`, `figures/01`, `figures/03` |
| Confusion matrix & interpretation | `figures/02_confusion_matrices.png`, `results/confusion_matrices.csv` |
| Final model selection with justification | `Person4_Report.html` §07 |
| Feature importance | `figures/06_feature_importance.png`, `results/feature_importance_consensus.csv` |
| Visualize weights and biases after training | `figures/08`, `figures/09`, `figures/10`, `results/weight_statistics.csv` |
| Predictions on unseen examples | `figures/11_unseen_predictions.png`, `results/unseen_predictions.csv` |

Figure numbers keep their original values (01, 02, 03, 06, 08, 09, 10, 11) so they
still match how the report refers to them. The gaps are supporting charts that were
removed from this submission copy.

---

## Cover sheet rows this covers

| Row | Marks |
|---|---|
| Model Evaluation & Comparisons | 3 |
| Confusion Matrix, Interpretation & Final Model Selection | 2 |
| Individual Question / Discussion | 3 |
