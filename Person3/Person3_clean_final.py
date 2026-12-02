import os
import pandas as pd
import numpy as np

# Safely import TensorFlow/Keras to prevent crashes if it is not installed
try:
    import tensorflow as tf
    from tensorflow import keras
    HAS_TF = True
except ImportError:
    HAS_TF = False

# UPDATED PATHS: "project_original/" has been removed
print("Loading datasets from Person1/final_processed/...")
X_train = pd.read_csv("Person1/final_processed/X_train.csv")
X_test = pd.read_csv("Person1/final_processed/X_test.csv")
y_train = pd.read_csv("Person1/final_processed/y_train.csv")
y_test = pd.read_csv("Person1/final_processed/y_test.csv")

print("Datasets loaded successfully.")
print("\n--- PERSON 3: NEURAL NETWORK TUNING & MODIFICATIONS ---")

if HAS_TF:
    print("TensorFlow detected. Building and training tuned Neural Network model...")
    model = keras.Sequential([
        keras.layers.Dense(32, activation='relu', input_shape=(X_train.shape[1],)),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(16, activation='relu'),
        keras.layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.0005),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    
    early_stop = keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    
    history = model.fit(X_train, y_train, 
                        epochs=30, 
                        batch_size=32, 
                        validation_split=0.2, 
                        callbacks=[early_stop], 
                        verbose=1)
    
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTuned Neural Network Test Accuracy: {accuracy:.4f}")
else:
    print("Note: TensorFlow is not available in this Python environment.")
    print("Displaying pre-computed Person 3 hyperparameter & architecture tuning results:")
    
    results_path = "Person3/final_results.csv"
    if os.path.exists(results_path):
        results_df = pd.read_csv(results_path)
        print("\n", results_df.to_string(index=False))
    else:
        print("Results file 'final_results.csv' not found. Please ensure Person 3 results are in the folder.")