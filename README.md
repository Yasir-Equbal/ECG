# ECG Arrhythmia Classification – Project Summary

## Objective
Classify ECG records into ARR, CHF, and NSR using MATLAB, `db4` wavelet features, and an ECOC-SVM classifier.

## Steps implemented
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

## Dataset facts observed
- 162 ECG records, each with 65,536 samples.
- ARR: 96; CHF: 30; NSR: 36.
- Feature matrix: 162 × 15.

## Previous baseline result
Earlier uniform-prior model on one 80/20 split:
- 15 correct out of 32; accuracy 46.88%.
- ARR: precision 57.14%, recall 42.11%, F1 48.48%.
- CHF: precision 25.00%, recall 50.00%, F1 33.33%.
- NSR: precision 66.67%, recall 57.14%, F1 61.54%.

These are results from one small split and are not guaranteed to reproduce in the revised script.

## Run
Place `ecg_classification_complete.m` and `ECGData.mat` in the same MATLAB folder, then run the script. It creates:
- `ECG_Prediction_Results.csv`
- `ECG_Classification_Model.mat`

Required toolboxes: Wavelet Toolbox and Statistics and Machine Learning Toolbox.

## Limitations and next work
- The holdout contains few records; metrics may vary.
- Patient identifiers have not been confirmed. If records from one patient exist, use patient-wise splitting to avoid leakage.
- Verify the cross-validation and holdout results by running the script in MATLAB.
- Next: inspect feature correlation, compare feature sets and classifier settings, and tune only inside training folds.
- This is an academic experiment, not a clinically validated diagnostic system.

## Principle
Understand the signal → extract meaningful features → validate correctly → analyze errors → improve systematically.
