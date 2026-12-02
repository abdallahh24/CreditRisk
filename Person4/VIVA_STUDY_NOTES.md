# Person 4 — Discussion Study Notes

The brief is explicit: *"Any student who cannot explain the code, techniques,
models, or decisions used in the project may receive zero marks."* These notes
cover every decision in your section, plus the questions most likely to come at
you about the rest of the project.

---

## 1. The 30-second summary of your section

> "I evaluated all three baseline models plus Person 3's two modified networks — five
> models in total — on the 200-row test set. I used precision, recall, F1 and ROC-AUC rather than accuracy alone,
> because the dataset is 70/30 imbalanced and the two errors have very different
> costs. I selected the tuned neural network as our final model — it catches 77%
> of bad-credit applicants against Logistic Regression's 58%. I also retrained
> the configuration under 15 random seeds to check that advantage was real and
> not a lucky run; the recall gap held every time. I then computed feature
> importance three different ways, visualised the trained weights and biases across
> all three networks, and tested the model on six new applicants that aren't in the
> dataset."

---

## 2. Numbers you must know cold

| Model | Accuracy | Recall (Bad) | F1 (Bad) | ROC-AUC | Bad loans approved |
|---|---|---|---|---|---|
| Logistic Regression | 0.800 | 0.583 | 0.636 | 0.835 | 25 |
| Random Forest | 0.790 | 0.417 | 0.543 | 0.817 | 35 |
| NN baseline | 0.745 | 0.550 | 0.564 | 0.763 | 27 |
| NN HeNormal init | 0.785 | 0.733 | 0.672 | 0.839 | 16 |
| **NN tuned (FINAL)** | 0.790 | **0.767** | **0.687** | 0.850 | **14** |

Across 15 retrains of the tuned configuration (no seed was originally set):

| | mean | std | min | max |
|---|---|---|---|---|
| Accuracy | 0.758 | 0.010 | 0.740 | 0.775 |
| Recall (Bad) | 0.744 | 0.030 | 0.700 | 0.800 |
| ROC-AUC | 0.832 | 0.009 | 0.820 | 0.854 |

Other numbers worth memorising:

- Dataset: **1,000 rows, 20 original features → 48 after one-hot encoding**
- Split: **800 train / 200 test** (80/20)
- Class balance: **700 good / 300 bad** overall; **140/60** in the test set
- NN architecture: **48 → 64 (ReLU) → 32 (ReLU) → 1 (sigmoid)**
- Tuned hyperparameters: **learning rate 0.0005, batch size 32, early stopping patience 5**
- Class weights: **bad ≈ 1.67, good ≈ 0.71** → misclassifying a defaulter costs ~2.3× more

---

## 3. Questions about YOUR part

### "Why not just use accuracy?"

Because 70% of the applicants are good credit. A model that predicts "good" for
everyone scores 70% accuracy and catches zero defaulters — it would bankrupt the
bank while looking respectable on paper. Accuracy treats both errors as equal,
and here they are not: rejecting a good applicant costs the bank some interest,
while approving a bad one costs the principal. That is why I led with recall on
the bad-credit class and ROC-AUC.

### "Why is the tuned NN your best model when Logistic Regression has higher accuracy?"

**This is the question to get right.** The strong answer is narrow and honest:

*"Because it catches far more defaulters, and that's the error that actually costs
the bank money. The tuned network catches 46 of 60 defaulters where Logistic
Regression catches 35 — 77% versus 58%. I checked that wasn't a fluke by
retraining the same configuration under 15 different random seeds: the worst run
still caught 70%, so the gap over Logistic Regression never closed. Accuracy does
favour Logistic Regression and I'm not going to claim otherwise — 0.800 against a
0.740–0.775 range across seeds — and the two models' ROC-AUCs are
indistinguishable once you account for that variance. So the choice rests on
recall for the minority class, which is the right objective for credit risk."*

Do **not** claim the NN has the best ROC-AUC. Person 3's 0.8498 is one lucky draw;
the mean across seeds is 0.832 against Logistic Regression's 0.835.

### "Isn't picking the model on one metric cherry-picking?"

It would be if the metric were chosen after seeing the results. It wasn't — the
cost asymmetry in lending dictates the metric before you look at any model.
Approving a defaulter loses the principal; rejecting a good applicant loses only
the interest. Any sensible credit model is selected on its ability to catch bad
risk. The fact that our chosen model *loses* on accuracy is evidence we picked
the metric on principle rather than to flatter a result.

### "What's the downside of your choice?"

It rejects 28 good applicants where Logistic Regression rejects 15. That's 13
customers whose business the bank turns away. I judged that acceptable because
losing the interest on 13 loans is much cheaper than losing the principal on 11.
If the bank told me its actual cost ratio I'd re-tune the threshold to match — the
threshold analysis chart shows exactly how the trade moves.

### "What is ROC-AUC actually measuring?"

Pick one random good applicant and one random bad applicant. ROC-AUC is the
probability the model gives the good one a higher score than the bad one. 0.5 is
random guessing; 1.0 is perfect. It's useful here because it's **threshold
independent** — it measures how well the model *ranks* applicants, separately
from where you draw the approve/decline line.

### "Why did you also show a Precision-Recall curve?"

ROC can look flattering on imbalanced data because the false-positive rate has a
large denominator (140 good applicants). The PR curve for the minority class
shows the trade-off that actually matters: of the applicants we flag as risky,
what fraction really are, and what fraction of the risky ones do we catch. The
no-skill baseline on that chart is 0.30, the bad-credit prevalence.

### "Explain the confusion matrix for your final model."

Rows are actual, columns are predicted, ordered [bad, good]:

```
              Pred: Bad   Pred: Good
Actual: Bad       46          14        <- 60 real defaulters, we caught 46
Actual: Good      28         112        <- 140 real good, we approved 112
```

- 46 = true negatives (correctly declined)
- **14 = the expensive error** — defaulters we approved
- 28 = good customers we wrongly declined (lost business)
- 112 = correctly approved

### "You used three different feature importance methods. Why?"

Because each has a known bias and I didn't want to trust one blindly. Random
Forest's impurity importance favours continuous and high-cardinality features.
Logistic Regression coefficients assume a linear relationship and are only
comparable across features because the numeric columns were standardised.
Permutation importance is model-agnostic but splits credit between correlated
features. Where all three agree — checking-account status, loan duration, loan
amount, savings, past repayment — I'm confident. Where they disagree, that
disagreement is itself informative.

### "Your top feature is 'no checking account' predicting GOOD credit. Isn't that backwards?"

It surprised me too, and I checked it. In the German Credit coding,
`Account_Balance` category 1 is "checking account with a negative balance" and
category 4 is "no checking account at this bank". So the comparison isn't
"account vs no account" — it's "visibly overdrawn here vs banks somewhere else".
Someone who banks elsewhere isn't showing us any distress signal; someone
overdrawn with us is. That's why category 4 has a strongly positive coefficient.
I confirmed it with a controlled test: applicants C and D in my unseen set are
identical in all 47 other features, and switching Account_Balance from 4 to 1
drops the predicted probability from 0.946 to 0.819.

### "Why are the tuned model's weights smaller than the baseline's?"

Early stopping. The baseline trained a fixed 50 epochs, so gradient descent kept
pushing the weights outward chasing training accuracy — that's what overfitting
looks like in the parameters. The tuned model stopped at around 34 epochs when
validation loss stopped improving, so its weights never grew as large. Output
layer standard deviation went from 0.637 to 0.289, less than half. Early stopping
is acting as a regulariser here, not just saving time.

### "Why does that matter beyond overfitting?"

Smaller output weights mean the sigmoid isn't saturated, so the model produces
usable probabilities. The baseline NN outputs exactly 1.0000 for four of my six
test applicants — it has almost no middle ground, so its confidence tells you
nothing. The tuned model spreads predictions across the range, which is what
makes it usable as a risk score rather than a bare yes/no.

### "How did you make predictions on new applicants if the scaler wasn't saved?"

I recovered it. All seven numeric columns hold integers in the raw data, so any
two applicants differ by a whole number of units — which means the smallest gap
between distinct *scaled* values has to be exactly `1/scale`. That gives me the
standard deviation. Then the mean is pinned by requiring every recovered value to
land back on an integer. I verified it two ways: every reconstructed value rounds
to an integer within 3×10⁻⁵, and every column's min and max land exactly on the
documented UCI ranges — age 19–75, duration 4–72, credit amount 250–18,424.

### "Why did you include the baseline NN as a fourth model?"

Because the brief asks us to explain the *impact* of the assigned modification.
Comparing the tuned network only against Logistic Regression and Random Forest
would confound the modification with the change of model family. Baseline vs
tuned is the controlled comparison: same architecture, same data, same split —
the only differences are class weights, early stopping and the learning rate.

---

## 4. Questions about the REST of the project

You'll be asked about the whole workflow, not just your section.

### "How was the data preprocessed?"

1,000 rows, no missing values. Categorical variables one-hot encoded with
`drop_first=True`, producing 41 boolean indicator columns — the lowest category
of each variable is the reference level, represented by all zeros. The seven
numeric columns were standardised with `StandardScaler` (mean 0, std 1). Then an
80/20 train/test split.

### "Why does one-hot encoding drop the first category?"

To avoid the dummy variable trap. If you keep all *k* indicator columns they sum
to 1 for every row, so they're perfectly collinear with the intercept. That makes
the coefficients unidentifiable in a linear model. Dropping one level makes it the
baseline against which the others are measured.

### "Why standardise the numeric features?"

Two reasons. Neural networks train much better when inputs are on a common scale
— otherwise `Credit_Amount`, which runs into the thousands, would dominate the
initial gradients over `Age_years`, which runs in the tens. And Logistic
Regression with regularisation penalises large coefficients, so unscaled features
get penalised inconsistently. Random Forest doesn't need it, but it does no harm.

### "What do class weights actually do?"

`compute_class_weight("balanced")` sets each class's weight to
`n_samples / (n_classes × n_samples_in_class)`. For our training set that's
`800/(2×240) ≈ 1.67` for bad credit and `800/(2×560) ≈ 0.71` for good. Keras
multiplies each example's loss by its class weight, so a misclassified defaulter
contributes about 2.3× more to the gradient than a misclassified good applicant.
The optimiser therefore works harder on the minority class.

### "What does EarlyStopping with restore_best_weights do?"

It watches validation loss each epoch. If the loss hasn't improved for 5
consecutive epochs (`patience=5`) it stops training, and `restore_best_weights=True`
rolls the model back to the epoch with the best validation loss rather than
leaving it at the last, worse epoch.

### "Why did learning rate 0.0001 perform worse than 0.0005?"

Too small a step. Combined with early stopping at patience 5, the model was still
making slow progress when validation loss plateaued briefly, so it stopped before
converging — accuracy 0.720 against 0.790 for the 0.0005 run. It's underfitting,
not overfitting.

---

## 5. Two weak points — know these before you're asked

### 5.1 The scaler was fit before the train/test split

**What happened:** across all 1,000 rows the numeric columns have mean exactly 0
and std exactly 1; within the 800 training rows alone they don't. That proves the
`StandardScaler` was fit on the full dataset and then split, rather than fit on
the training set only.

**Why it's a problem:** the test set's mean and standard deviation influenced the
values the models trained on. That's data leakage — the test set is supposed to be
completely unseen.

**What to say:** *"Yes — we found that when finalising. It's a genuine
methodological error. We quantified it by reconstructing the raw values and
rebuilding the pipeline correctly, splitting first and fitting the scaler on
train only. Accuracy changed by 0.0000 and ROC-AUC by at most 0.001, so our
conclusions hold. StandardScaler only transfers two summary statistics per column
and no label information, which is why the effect is so small. In production
we'd wrap it in `sklearn.pipeline.Pipeline` so the scaler is fit inside each
cross-validation fold."*

That answer turns a mistake into evidence that you understand leakage.
### 5.2 One of the three assigned modifications is still missing

Project 4 assigns three: **class weights**, **weight initialization**, and
**saving best weights using callbacks**. **Two are now done** — Person 3 added the
HeNormal weight-initialization experiment, and it is evaluated as a fifth model
throughout your report. What remains is `ModelCheckpoint`.

**If asked about weight initialization:** *"We tested it. Keras defaults to
`GlorotUniform`, which scales the initial weights by `sqrt(2/(fan_in + fan_out))`
to keep activation variance stable across layers. `HeNormal` uses `sqrt(2/fan_in)`
instead, which is the right correction for ReLU, because ReLU zeroes out roughly
half the activations and so halves the variance. HeNormal reached 0.785 accuracy
and 0.733 recall on bad credit — slightly behind the default's 0.790 and 0.767.
That's the expected outcome for a network this shallow: HeNormal's advantage
compounds with depth, and across two hidden layers there is very little variance
decay to correct. You can still see the initializer working in the parameters —
HeNormal's first layer finishes at weight spread 0.209 against the baseline's
0.175."*

Do not describe HeNormal as having "failed". It is a measured negative result, and
saying so confidently is a stronger answer than pretending it helped.

**If asked about ModelCheckpoint:** *"We used `EarlyStopping(restore_best_weights=True)`,
which achieves the same in-memory result. `ModelCheckpoint(save_best_only=True)`
writes the best weights to disk each time validation improves, which also protects
against a crash mid-training."*

That one is a few lines to add — see `OPTIONAL_missing_modifications.py`, which
implements it and verifies the saved file reloads correctly.
### 5.3 No random seed was set, so the results aren't reproducible

Person 3's training code never calls `tf.keras.utils.set_random_seed(...)`.
Re-running the identical notebook produces a different model every time.

**What to say:** *"We found the headline numbers move a lot between runs. We
retrained the exact configuration 15 times: accuracy ranged 0.740–0.775 and
ROC-AUC 0.820–0.854. Person 3's saved model happens to sit at the top of that
range, so we treat it as an optimistic draw rather than the expected performance.
The recall advantage over Logistic Regression held in all 15 runs, which is why
we were still comfortable selecting it. The fix is one line before building the
model, plus reporting mean ± standard deviation instead of a single number."*

Numbers to remember: **mean accuracy 0.758 ± 0.010, mean recall (bad) 0.744 ±
0.030, mean ROC-AUC 0.832 ± 0.009.**

---

## 6. If you're asked to explain a specific line of code

The three that most often catch people out:

**`compile=False` when loading the Keras models**
The optimizer state saved inside the `.keras` file fails to deserialize under
Keras 3.15. We only need the models for inference, not further training, so
skipping the optimizer is safe.

**`.astype("float64")` on the loaded data**
Person 1 saved the 41 one-hot columns as booleans and the 7 numeric columns as
floats. Mixed dtypes make `DataFrame.values` produce an `object` array, which
Keras rejects outright. scikit-learn silently coerces to float64 — so we cast to
float64 explicitly to reproduce Person 2's numbers, then to float32 at the point
of calling Keras.

**`average_precision_score(1 - y_test, 1 - probs)`**
Our label 1 means good credit, but the PR curve should describe the *bad* class.
Flipping both the labels and the scores makes bad credit the positive class
without retraining anything.
