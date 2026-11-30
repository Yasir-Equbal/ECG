clc;
clear;
close all;

%% Step 1: Load ECG Dataset
load('ECGData.mat');

X = ECGData.Data; %. here represent dot acces field inside structure like student.rollno
labels = string(ECGData.Labels);

%% Step 2: Display Dataset Information
disp('Dataset Size:');
disp(size(X));

disp('Class Distribution:');
tabulate(labels);

%% Step 3: Find One Record From Each Class
arrIndex = find(labels == "ARR", 1);
chfIndex = find(labels == "CHF", 1);
nsrIndex = find(labels == "NSR", 1);

%% Step 4: Plot Full and Zoomed ECG Signals

figure;

% ARR full signal
subplot(3,2,1);
plot(X(arrIndex,:));
title('ARR - Full Signal');
xlabel('Sample Number');
ylabel('Amplitude');
grid on;

% ARR zoomed signal
subplot(3,2,2);
plot(X(arrIndex,1:500));
title('ARR - First 500 Samples');
xlabel('Sample Number');
ylabel('Amplitude');
grid on;

% CHF full signal
subplot(3,2,3);
plot(X(chfIndex,:));
title('CHF - Full Signal');
xlabel('Sample Number');
ylabel('Amplitude');
grid on;

% CHF zoomed signal
subplot(3,2,4);
plot(X(chfIndex,1:500));
title('CHF - First 500 Samples');
xlabel('Sample Number');
ylabel('Amplitude');
grid on;

% NSR full signal
subplot(3,2,5);
plot(X(nsrIndex,:));
title('NSR - Full Signal');
xlabel('Sample Number');
ylabel('Amplitude');
grid on;

% NSR zoomed signal
subplot(3,2,6);
plot(X(nsrIndex,1:500));
title('NSR - First 500 Samples');
xlabel('Sample Number');
ylabel('Amplitude');
grid on;

%% NOW I AM GOING TO EXTRACT WAVELET FEATEURE- ITS LIKE CONVERTING PATTAERB OF SIGNAL INTO NUMBER AND THEN EXPLAIN IT

% Select one ECG record
signal = X(25,:);

% Plot selected ECG signal
figure;
plot(signal);
title('ECG Record 25');
xlabel('Sample Number');
ylabel('Amplitude');
grid on;

%% 4-level wavelet decomposition
[C,L] = wavedec(signal,4,'db4');

% Extract approximation coefficients
A4 = appcoef(C,L,'db4',4);

% Display dimensions
disp('size of a4');
disp(size(A4));

%%
% Calculate three features from A4

meanA4 = mean(A4);
stdA4 = std(A4);
energyA4 = sum(A4.^2);

% Display results

disp('mean of a4');
disp(meanA4);

disp('standard deviation of a4');
disp(stdA4);

disp('energy of a4');
disp(energyA4);

features = [meanA4, stdA4, energyA4];

disp('A4 demonstration features:');
disp(features);

%% Extract Features from All ECG Records- so we have 162 ecg record

numRecords = size(X, 1);
features = zeros(numRecords, 15);

for i = 1:numRecords

    signal = X(i, :);

    [C, L] = wavedec(signal, 4, 'db4');

    A4 = appcoef(C, L, 'db4', 4);

    D1 = detcoef(C, L, 1);
    D2 = detcoef(C, L, 2);
    D3 = detcoef(C, L, 3);
    D4 = detcoef(C, L, 4);

    coeffs = {A4, D1, D2, D3, D4};

    for j = 1:5

        c = coeffs{j};

        features(i, 3*j-2) = mean(c);
        features(i, 3*j-1) = std(c);
        features(i, 3*j) = sum(c.^2);

    end

end

disp('Feature Matrix Size:');
disp(size(features));

%% Check Feature Matrix

featureNames = ["A4_Mean","A4_Std","A4_Energy", ...
                "D1_Mean","D1_Std","D1_Energy", ...
                "D2_Mean","D2_Std","D2_Energy", ...
                "D3_Mean","D3_Std","D3_Energy", ...
                "D4_Mean","D4_Std","D4_Energy"];

disp('Feature Names:');
disp(featureNames);

disp('Minimum Feature Values:');
disp(min(features));

disp('Maximum Feature Values:');
disp(max(features));

%% Visualize Extracted Features

figure;
gscatter(features(:,1), features(:,2), labels);
xlabel('Mean of A4');
ylabel('Standard Deviation of A4');
title('ECG Classes Based on Wavelet Features');
legend('Location', 'best');
grid on;

%% Split Data into Training and Testing Sets

rng(42);

cvHoldout = cvpartition(labels, 'HoldOut', 0.2);

trainIdx = training(cvHoldout);
testIdx = test(cvHoldout);

Xtrain = features(trainIdx, :);
Ytrain = labels(trainIdx);

Xtest = features(testIdx, :);
Ytest = labels(testIdx);

%% 5-Fold Cross-Validation on Training Data

% Cross-validation is performed only on the training portion.
% Standardization is recalculated inside every fold to avoid data leakage.

rng(42);
cvFolds = cvpartition(Ytrain, 'KFold', 5);

foldAccuracy = zeros(cvFolds.NumTestSets, 1);
foldMacroPrecision = zeros(cvFolds.NumTestSets, 1);
foldMacroRecall = zeros(cvFolds.NumTestSets, 1);
foldMacroF1 = zeros(cvFolds.NumTestSets, 1);

classes = ["ARR"; "CHF"; "NSR"];

for fold = 1:cvFolds.NumTestSets

    foldTrainIdx = training(cvFolds, fold);
    foldValIdx = test(cvFolds, fold);

    XFoldTrain = Xtrain(foldTrainIdx, :);
    YFoldTrain = Ytrain(foldTrainIdx);

    XFoldVal = Xtrain(foldValIdx, :);
    YFoldVal = Ytrain(foldValIdx);

    % Standardize using only this fold's training data
    muFold = mean(XFoldTrain, 1);
    sigmaFold = std(XFoldTrain, 0, 1);
    sigmaFold(sigmaFold == 0) = 1;

    XFoldTrainZ = (XFoldTrain - muFold) ./ sigmaFold;
    XFoldValZ = (XFoldVal - muFold) ./ sigmaFold;

    % Train SVM classifier with equal class priors
    foldModel = fitcecoc(XFoldTrainZ, YFoldTrain, 'Prior', 'uniform');

    % Predict validation records
    YFoldPred = predict(foldModel, XFoldValZ);

    foldAccuracy(fold) = mean(YFoldPred == YFoldVal) * 100;

    classPrecision = zeros(numel(classes), 1);
    classRecall = zeros(numel(classes), 1);
    classF1 = zeros(numel(classes), 1);

    for k = 1:numel(classes)

        className = classes(k);

        TP = sum((YFoldVal == className) & (YFoldPred == className));
        FP = sum((YFoldVal ~= className) & (YFoldPred == className));
        FN = sum((YFoldVal == className) & (YFoldPred ~= className));

        classPrecision(k) = TP / max(TP + FP, 1);
        classRecall(k) = TP / max(TP + FN, 1);

        if classPrecision(k) + classRecall(k) == 0
            classF1(k) = 0;
        else
            classF1(k) = 2 * classPrecision(k) * classRecall(k) / ...
                         (classPrecision(k) + classRecall(k));
        end

    end

    foldMacroPrecision(fold) = mean(classPrecision);
    foldMacroRecall(fold) = mean(classRecall);
    foldMacroF1(fold) = mean(classF1);

    fprintf('\nFold %d Accuracy: %.2f%%\n', fold, foldAccuracy(fold));

end

%% Display Cross-Validation Results

fprintf('\n5-Fold Cross-Validation Results\n');
fprintf('Mean Accuracy: %.2f%%\n', mean(foldAccuracy));
fprintf('Std Accuracy: %.2f%%\n', std(foldAccuracy));
fprintf('Mean Macro Precision: %.2f%%\n', mean(foldMacroPrecision) * 100);
fprintf('Mean Macro Recall: %.2f%%\n', mean(foldMacroRecall) * 100);
fprintf('Mean Macro F1-Score: %.2f%%\n', mean(foldMacroF1) * 100);

%% Standardize Final Training and Testing Data

mu = mean(Xtrain, 1);
sigma = std(Xtrain, 0, 1);
sigma(sigma == 0) = 1;

XTrainZ = (Xtrain - mu) ./ sigma;
XTestZ = (Xtest - mu) ./ sigma;

%% Train Final SVM with Equal Class Priors

model = fitcecoc(XTrainZ, Ytrain, 'Prior', 'uniform');

disp('Final SVM training completed with uniform class priors.');

%% Predict ECG Classes

YPred = predict(model, XTestZ);

Ytest = string(Ytest);
YPred = string(YPred);

%% Calculate Accuracy

correct = sum(Ytest == YPred);
total = numel(Ytest);

accuracy = (correct / total) * 100;

fprintf('\nFinal Holdout Test Results\n');
fprintf('Correct Predictions: %d\n', correct);
fprintf('Total Test Records: %d\n', total);
fprintf('Accuracy: %.2f%%\n', accuracy);

%% Plot Confusion Matrix

figure;
confusionchart(Ytest, YPred);
title('ECG Classification - 15 Wavelet Features');

%% Calculate Precision, Recall and F1-Score

classes = ["ARR"; "CHF"; "NSR"];

for i = 1:numel(classes)

    className = classes(i);

    TP = sum((Ytest == className) & (YPred == className));
    FP = sum((Ytest ~= className) & (YPred == className));
    FN = sum((Ytest == className) & (YPred ~= className));

    precision = TP / max(TP + FP, 1);
    recall = TP / max(TP + FN, 1);

    if precision + recall == 0
        f1 = 0;
    else
        f1 = 2 * precision * recall / (precision + recall);
    end

    fprintf('\nClass: %s\n', className);
    fprintf('Precision: %.2f%%\n', precision * 100);
    fprintf('Recall: %.2f%%\n', recall * 100);
    fprintf('F1-Score: %.2f%%\n', f1 * 100);

end

%% Save Results

results = table(Ytest, YPred, 'VariableNames', {'ActualLabel','PredictedLabel'});
writetable(results, 'ECG_Prediction_Results.csv');

save('ECG_Classification_Model.mat', 'model', 'mu', 'sigma', ...
     'featureNames', 'classes', 'accuracy', 'foldAccuracy', ...
     'foldMacroPrecision', 'foldMacroRecall', 'foldMacroF1');

disp('Prediction results and trained model saved successfully.');
