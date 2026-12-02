
PERSON 3 - MODIFICATION & HYPERPARAMETER TUNING
================================================

Dataset:
- 800 training samples
- 200 test samples
- 48 input features

Class Distribution:
- Class 0: 240 samples
- Class 1: 560 samples

MODIFICATIONS
-------------

1. Class Weights
Class 0 weight = 1.6667
Class 1 weight = 0.7143

2. Weight Initialization
HeNormal initialization was tested for the hidden Dense layers.

HYPERPARAMETER TUNING
---------------------

Learning Rates tested:
- 0.001
- 0.0005
- 0.0001

Batch Sizes tested:
- 16
- 32
- 64

Maximum Epochs:
- 50

Callback:
- EarlyStopping
- monitor = val_loss
- patience = 5
- restore_best_weights = True

BASELINE
--------

Accuracy: 74.50%
ROC-AUC: 0.7626

BEST CLASS-WEIGHT MODEL
-----------------------

Learning Rate: 0.0005
Batch Size: 32
Class Weights: Yes
Early Stopping: Yes

Test Accuracy: 79.00%
ROC-AUC: 0.8498

Improvement over Baseline:
+4.50 percentage points

HE NORMAL MODEL
---------------

Initialization: HeNormal
Learning Rate: 0.0005
Batch Size: 32
Class Weights: Yes
Early Stopping: Yes

Test Accuracy: 78.50%
Precision: 0.8760
Recall: 0.8071
F1-Score: 0.8401
ROC-AUC: 0.8387

Improvement over Baseline:
+4.00 percentage points

CONCLUSION
----------

The best overall configuration was the Class Weights model
with Learning Rate = 0.0005, Batch Size = 32 and Early Stopping.

It achieved 79.00% test accuracy and ROC-AUC of 0.8498.

Class Weights improved the handling of the imbalanced classes,
while HeNormal initialization also improved performance compared
with the baseline.
