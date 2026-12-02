# Person 2 — Model Building

Three baseline models are implemented for the Credit Risk Assessment classification problem:

1. Logistic Regression
2. Random Forest
3. Neural Network (Keras)

## Input
The script uses Person 1's final processed dataset:
- 800 training rows × 48 features
- 200 test rows × 48 features
- identical feature names and order in train/test

## Baseline NN architecture
`Input(48) → Dense(64, ReLU) → Dense(32, ReLU) → Dense(1, Sigmoid)`

Optimizer: Adam  
Loss: Binary Cross-Entropy  
Baseline epochs: 50  
Batch size: 32

## Baseline test accuracy
- Logistic Regression: **0.800**
- Random Forest: **0.785**
- Neural Network: **0.745** (evaluated from the supplied Keras saved weights)

These are baseline results. Person 3 should apply the assigned modifications and hyperparameter tuning to the NN.

## Files
- `person2_model_building.py`
- `model_logistic_regression.joblib`
- `model_random_forest.joblib`
- `model_neural_network.keras`
- `person2_baseline_results.csv`
- `person2_model_summary.txt`
