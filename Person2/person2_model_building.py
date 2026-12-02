"""Project 4 - Credit Risk Assessment
Person 2: Model Building — three baseline models.

Models:
1. Logistic Regression
2. Random Forest
3. Neural Network (Keras)

IMPORTANT: This is the baseline stage. Person 3 applies the assigned
modifications to the NN: class weights, weight initialization, and/or
best-weight saving with callbacks, plus hyperparameter tuning.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

BASE = Path(__file__).resolve().parent
DATA = BASE.parent / "person1" / "final_processed"
if not DATA.exists():
    DATA = BASE.parent / "person1"

RANDOM_STATE = 42

X_train = pd.read_csv(DATA / "X_train.csv")
X_test = pd.read_csv(DATA / "X_test.csv")
y_train = pd.read_csv(DATA / "y_train.csv").iloc[:, 0].to_numpy()
y_test = pd.read_csv(DATA / "y_test.csv").iloc[:, 0].to_numpy()

assert X_train.shape[1] == X_test.shape[1]
assert list(X_train.columns) == list(X_test.columns)

print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# ---------------- Model 1: Logistic Regression ----------------
log_reg = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
log_reg.fit(X_train, y_train)
lr_pred = log_reg.predict(X_test)
lr_acc = accuracy_score(y_test, lr_pred)
joblib.dump(log_reg, BASE / "model_logistic_regression.joblib")

# ---------------- Model 2: Random Forest ----------------
rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)
joblib.dump(rf, BASE / "model_random_forest.joblib")

# ---------------- Model 3: Neural Network ----------------
# If TensorFlow is available, train the baseline Keras model.
# If not, keep the previously supplied valid Keras model and report that it
# is ready for Person 3. The original architecture is 48 -> 64 -> 32 -> 1.
nn_acc = None
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    tf.random.set_seed(RANDOM_STATE)
    model = keras.Sequential([
        layers.Input(shape=(X_train.shape[1],)),
        layers.Dense(64, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(X_train, y_train, epochs=50, batch_size=32, verbose=0)
    _, nn_acc = model.evaluate(X_test, y_test, verbose=0)
    model.save(BASE / "model_neural_network.keras")
    nn_status = "trained_and_tested"
except ImportError:
    nn_status = "existing_keras_model_kept; TensorFlow not installed in build environment"

results = pd.DataFrame({
    "Model": ["Logistic Regression", "Random Forest", "Neural Network"],
    "Test Accuracy": [lr_acc, rf_acc, nn_acc if nn_acc is not None else np.nan],
    "Status": ["trained_and_tested", "trained_and_tested", nn_status],
})
results.to_csv(BASE / "person2_baseline_results.csv", index=False)

with open(BASE / "person2_model_summary.txt", "w", encoding="utf-8") as f:
    f.write("Project 4 - Person 2 Baseline Models\n")
    f.write(f"Train shape: {X_train.shape}\nTest shape: {X_test.shape}\n\n")
    f.write(results.to_string(index=False))
    f.write("\n\nNeural Network architecture: Input(48) -> Dense(64, ReLU) -> Dense(32, ReLU) -> Dense(1, Sigmoid)\n")
    f.write("Person 3 should apply the assigned NN modifications; do not mix those modifications into this baseline.\n")

print("\nBASELINE RESULTS")
print(results.to_string(index=False))
print("\nSaved Logistic Regression, Random Forest, and the Keras NN baseline artifact/script.")
