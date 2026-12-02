# Person 1 — Data Collection & Preprocessing

## Dataset
**UCI Statlog (German Credit Data)**. The original dataset contains 1,000 applicants, 20 features, and a binary credit-risk target (good/bad).

## Preprocessing completed
1. Checked for missing values — none are present in the supplied dataset.
2. Encoded categorical variables using one-hot encoding.
3. Standard-scaled the seven numeric variables.
4. Created an 80/20 split: 800 training rows and 200 test rows.
5. Ensured the exact same 48 feature columns and order are used in both train and test data.

## Final files
- `X_train.csv` — 800 × 48
- `X_test.csv` — 200 × 48
- `y_train.csv` — 800 labels
- `y_test.csv` — 200 labels
- `final_processed/` — validated copies
- `preprocessing_report.csv` — checks and dataset summary
- `person1_preprocessing.py` — validation/export script
