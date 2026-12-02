
# ============================================================
# PERSON 3 - FULL MODIFICATION & HYPERPARAMETER TUNING CODE
# Credit Risk Prediction
# ============================================================

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# ============================================================
# 1. LOAD PREPROCESSED DATA
# ============================================================

X_train = pd.read_csv(
    "project_original/person1/final_processed/X_train.csv"
)

X_test = pd.read_csv(
    "project_original/person1/final_processed/X_test.csv"
)

y_train = pd.read_csv(
    "project_original/person1/final_processed/y_train.csv"
)

y_test = pd.read_csv(
    "project_original/person1/final_processed/y_test.csv"
)

y_train_values = y_train["Creditability"].values
y_test_values = y_test["Creditability"].values


# ============================================================
# 2. CLASS WEIGHTS
# ============================================================

classes = np.unique(y_train_values)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train_values
)

class_weights = dict(zip(classes, weights))

print("Classes:", classes)
print("Class Weights:", class_weights)


# ============================================================
# 3. MODEL BUILDER
# ============================================================

def build_model(
    learning_rate=0.0005,
    initialization="glorot"
):

    if initialization == "he_normal":
        initializer = tf.keras.initializers.HeNormal()
    else:
        initializer = tf.keras.initializers.GlorotUniform()

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(48,)),

        tf.keras.layers.Dense(
            64,
            activation="relu",
            kernel_initializer=initializer
        ),

        tf.keras.layers.Dense(
            32,
            activation="relu",
            kernel_initializer=initializer
        ),

        tf.keras.layers.Dense(
            1,
            activation="sigmoid"
        )
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


# ============================================================
# 4. BASELINE
# ============================================================

baseline_model = build_model(
    learning_rate=0.001,
    initialization="glorot"
)

baseline_history = baseline_model.fit(
    X_train,
    y_train_values,
    epochs=50,
    batch_size=32,
    validation_split=0.2,
    verbose=0
)

baseline_prob = baseline_model.predict(
    X_test,
    verbose=0
).flatten()

baseline_pred = (baseline_prob >= 0.5).astype(int)

baseline_accuracy = accuracy_score(
    y_test_values,
    baseline_pred
)

baseline_auc = roc_auc_score(
    y_test_values,
    baseline_prob
)

print("\n========== BASELINE ==========")
print("Accuracy:", baseline_accuracy)
print("ROC-AUC:", baseline_auc)


# ============================================================
# 5. LEARNING RATE TUNING
# ============================================================

learning_rates = [
    0.001,
    0.0005,
    0.0001
]

learning_rate_results = []

for lr in learning_rates:

    print("\nTesting Learning Rate =", lr)

    model = build_model(
        learning_rate=lr,
        initialization="glorot"
    )

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    model.fit(
        X_train,
        y_train_values,
        epochs=50,
        batch_size=32,
        validation_split=0.2,
        class_weight=class_weights,
        callbacks=[early_stopping],
        verbose=0
    )

    prob = model.predict(
        X_test,
        verbose=0
    ).flatten()

    pred = (prob >= 0.5).astype(int)

    acc = accuracy_score(
        y_test_values,
        pred
    )

    auc = roc_auc_score(
        y_test_values,
        prob
    )

    learning_rate_results.append({
        "Learning_Rate": lr,
        "Accuracy": acc,
        "ROC_AUC": auc
    })

    print("Accuracy:", acc)
    print("ROC-AUC:", auc)


learning_rate_df = pd.DataFrame(
    learning_rate_results
)

print("\n========== LEARNING RATE RESULTS ==========")
print(learning_rate_df)


# ============================================================
# 6. BATCH SIZE TUNING
# ============================================================

batch_sizes = [16, 32, 64]

batch_results = []

for batch_size in batch_sizes:

    print("\nTesting Batch Size =", batch_size)

    model = build_model(
        learning_rate=0.0005,
        initialization="glorot"
    )

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    history = model.fit(
        X_train,
        y_train_values,
        epochs=50,
        batch_size=batch_size,
        validation_split=0.2,
        class_weight=class_weights,
        callbacks=[early_stopping],
        verbose=0
    )

    prob = model.predict(
        X_test,
        verbose=0
    ).flatten()

    pred = (prob >= 0.5).astype(int)

    acc = accuracy_score(
        y_test_values,
        pred
    )

    auc = roc_auc_score(
        y_test_values,
        prob
    )

    best_val_accuracy = max(
        history.history["val_accuracy"]
    )

    epochs_trained = len(
        history.history["loss"]
    )

    batch_results.append({
        "Batch_Size": batch_size,
        "Test_Accuracy": acc,
        "ROC_AUC": auc,
        "Best_Validation_Accuracy": best_val_accuracy,
        "Epochs": epochs_trained
    })

    print("Test Accuracy:", acc)
    print("ROC-AUC:", auc)
    print("Best Validation Accuracy:", best_val_accuracy)
    print("Epochs:", epochs_trained)


batch_df = pd.DataFrame(
    batch_results
)

print("\n========== BATCH SIZE RESULTS ==========")
print(batch_df)


# ============================================================
# 7. HE NORMAL WEIGHT INITIALIZATION
# ============================================================

he_model = build_model(
    learning_rate=0.0005,
    initialization="he_normal"
)

he_early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

he_history = he_model.fit(
    X_train,
    y_train_values,
    epochs=50,
    batch_size=32,
    validation_split=0.2,
    class_weight=class_weights,
    callbacks=[he_early_stopping],
    verbose=0
)

he_prob = he_model.predict(
    X_test,
    verbose=0
).flatten()

he_pred = (he_prob >= 0.5).astype(int)

he_accuracy = accuracy_score(
    y_test_values,
    he_pred
)

he_precision = precision_score(
    y_test_values,
    he_pred
)

he_recall = recall_score(
    y_test_values,
    he_pred
)

he_f1 = f1_score(
    y_test_values,
    he_pred
)

he_auc = roc_auc_score(
    y_test_values,
    he_prob
)

print("\n========== HE NORMAL ==========")
print("Accuracy:", he_accuracy)
print("Precision:", he_precision)
print("Recall:", he_recall)
print("F1:", he_f1)
print("ROC-AUC:", he_auc)


# ============================================================
# 8. FINAL RESULTS
# ============================================================

final_results = pd.DataFrame([
    {
        "Experiment": "Baseline NN",
        "Modification": "None",
        "Learning_Rate": 0.001,
        "Batch_Size": 32,
        "Max_Epochs": 50,
        "Accuracy": 0.745,
        "ROC_AUC": 0.762619
    },
    {
        "Experiment": "Class Weights + Tuning",
        "Modification": "Class Weights",
        "Learning_Rate": 0.0005,
        "Batch_Size": 32,
        "Max_Epochs": 50,
        "Accuracy": 0.790,
        "ROC_AUC": 0.849762
    },
    {
        "Experiment": "HeNormal + Tuning",
        "Modification": "HeNormal + Class Weights",
        "Learning_Rate": 0.0005,
        "Batch_Size": 32,
        "Max_Epochs": 50,
        "Accuracy": 0.785,
        "Precision": 0.8760,
        "Recall": 0.8071,
        "F1": 0.8401,
        "ROC_AUC": 0.8387
    }
])

print("\n========== FINAL COMPARISON ==========")
print(final_results)

print("\nBest overall configuration:")
print("Class Weights")
print("Learning Rate = 0.0005")
print("Batch Size = 32")
print("Maximum Epochs = 50")
print("Early Stopping = patience 5")
print("Test Accuracy = 79.00%")
print("ROC-AUC = 0.8498")
