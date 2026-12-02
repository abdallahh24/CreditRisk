"""Project 4 - Credit Risk Assessment
Person 1: Data Collection & Preprocessing validation/export.

Dataset: UCI Statlog (German Credit Data), 1,000 records and 20 original features.
The supplied processed data are already split into 800 training and 200 test rows.
This script validates the preprocessing deliverables and creates a clean final copy.

Preprocessing represented by the supplied files:
- Missing-value check
- One-hot encoding of categorical variables (41 boolean indicator columns)
- Standard scaling of 7 numeric variables
- 80/20 train-test split
- Consistent feature columns/order between train and test
"""
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent
OUT = BASE / "final_processed"
OUT.mkdir(exist_ok=True)

X_train = pd.read_csv(BASE / "X_train.csv")
X_test = pd.read_csv(BASE / "X_test.csv")
y_train = pd.read_csv(BASE / "y_train.csv")
y_test = pd.read_csv(BASE / "y_test.csv")

# 1) Basic integrity checks
assert X_train.shape[0] == len(y_train) == 800
assert X_test.shape[0] == len(y_test) == 200
assert X_train.shape[1] == X_test.shape[1] == 48
assert list(X_train.columns) == list(X_test.columns)
assert X_train.isna().sum().sum() == 0
assert X_test.isna().sum().sum() == 0
assert y_train.isna().sum().sum() == 0
assert y_test.isna().sum().sum() == 0

# 2) Export final clean copies
X_train.to_csv(OUT / "X_train.csv", index=False)
X_test.to_csv(OUT / "X_test.csv", index=False)
y_train.to_csv(OUT / "y_train.csv", index=False)
y_test.to_csv(OUT / "y_test.csv", index=False)

report = pd.DataFrame({
    "Item": [
        "Dataset", "Original instances", "Original features", "Train rows", "Test rows",
        "Final encoded/scaled features", "Missing values in X_train", "Missing values in X_test",
        "Train/Test columns identical", "Numeric columns", "One-hot indicator columns",
        "Target classes (train)", "Target classes (test)"
    ],
    "Result": [
        "UCI Statlog German Credit Data", 1000, 20, len(X_train), len(X_test),
        X_train.shape[1], X_train.isna().sum().sum(), X_test.isna().sum().sum(),
        True, 7, 41, str(y_train.iloc[:,0].value_counts().to_dict()), str(y_test.iloc[:,0].value_counts().to_dict())
    ]
})
report.to_csv(OUT / "preprocessing_report.csv", index=False)
print(report.to_string(index=False))
print("\nPerson 1 preprocessing validation PASSED.")
