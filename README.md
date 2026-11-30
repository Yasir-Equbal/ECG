# ECG Arrhythmia Classification – Project Summary

## Objective
Classify ECG records into ARR, CHF, and NSR using MATLAB, `db4` wavelet features, and an ECOC-SVM classifier.

## Dataset Source
The ECG dataset used in this project is sourced from the MathWorks PhysioNet ECG Data repository.

**Dataset Repository:**  
https://github.com/mathworks/physionet_ECG_data

The dataset is used for ECG signal processing, feature extraction, and classification model development.

## Steps Implemented
1. Load `ECGData.mat` and read signal data and labels.
2. Inspect dataset dimensions and class distribution.
3. Plot full and first-500-sample ECG signals for ARR, CHF, and NSR.
4. Demonstrate four-level `db4` wavelet decomposition on one ECG record.
5. Extract A4 and D1–D4 coefficients for all records.
6. Calculate mean, standard deviation, and energy for each coefficient set: 15 features per record.
7. Split records into training and held-out test sets.
8. Perform 5-fold cross-validation on training data, standardizing separately inside each fold.
9. Train the final ECOC-SVM on the complete training portion.
10. Evaluate on the untouched holdout set using accuracy, confusion matrix, precision, recall, and F1-score.
11. Save prediction results and trained model.

## Dataset Facts Observed
- Total ECG records: 162
- Samples per record: 65,536
- ARR: 96 records
- CHF: 30 records
- NSR: 36 records
- Feature matrix: 162 × 15

## Previous Baseline Result
Earlier uniform-prior model on one 80/20 split:

- Correct predictions: 15 out of 32
- Accuracy: 46.88%
- ARR: Precision 57.14%, Recall 42.11%, F1 48.48%
- CHF: Precision 25.00%, Recall 50.00%, F1 33.33%
- NSR: Precision 66.67%, Recall 57.14%, F1 61.54%

**Note:** These results are from one small data split and are not guaranteed to reproduce in the revised script.

## How to Run
Place `ecg_classification_complete.m` and `ECGData.mat` in the same MATLAB folder, then run the script.

The script generates:
- `ECG_Prediction_Results.csv`
- `ECG_Classification_Model.mat`

### Required MATLAB Toolboxes
- Wavelet Toolbox
- Statistics and Machine Learning Toolbox

## Limitations and Future Work
- The holdout contains few records; metrics may vary.
- Patient identifiers have not been confirmed. If records from one patient exist, use patient-wise splitting to avoid data leakage.
- Verify cross-validation and holdout results by running the script in MATLAB.
- Inspect feature correlation, compare feature sets and classifier settings, and tune only inside training folds.
- This is an academic experiment, not a clinically validated diagnostic system.

## Principle
Understand the signal → Extract meaningful features → Validate correctly → Analyze errors → Improve systematically.
