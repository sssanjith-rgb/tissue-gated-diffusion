% This file tests the main guesses on one held out organ called Lung.
% It matters because it shows early if the new guess can beat the plain Ridge guess.
% check_model_fit.m
% Matched diagnostic, one fold (Lung, organ 1): the same 5000-experiment
% fit sample for diffusion and Ridge, the same 2000-experiment held-in
% check set for every method. Run from the scripts folder.
% Prints MSE, RMSE, r_all and precision20 for Mean, Ridge fit on 5000,
% Ridge fit on 30000 (reference), Static (gamma 0) and Gated (gamma 1.0),
% on the check set and on the held-out Lung test set.
% If Gated does not beat Ridge-5k here, the full quicktest will not either.

clear; clc;

dataDir = '../data_real';
data = load_and_validate_data(dataDir);

heldOut = 1;
testIdx = find(data.organIdx == heldOut);
trainIdx = find(data.organIdx ~= heldOut);
% This part builds the starting guess for this fold without letting test answers leak in.
% A clean start keeps the test fair.
% Build the leakage-free prior for this fold, then score every model on it.
priorsFold = compute_fold_priors(data, heldOut);
priorsTrain = priorsFold(:, trainIdx);
priorsTest = priorsFold(:, testIdx);
Ytest = data.Y(:, testIdx);

lambdaRidge = 10;
lambdaLoss = 0.5;
maxFit = 5000;

% This part picks the rows used to fit the guesses.
% The check set is picked from the rows left over so it stays separate.
% Fit sample positions (mirrors the sampling in train_diffusion_params.m,
% so the check set below is disjoint from the fit sample).
if numel(trainIdx) > maxFit
    samplePositions = unique(round(linspace(1, numel(trainIdx), maxFit)));
else
    samplePositions = 1:numel(trainIdx);
end
fitIdx = trainIdx(samplePositions);

% This part picks 2000 training cases that were not used for fitting.
% Those cases give a first fair look at how each guess is doing.
% Held-in check set: 2000 training experiments NOT in the fit sample.
allPos = 1:numel(trainIdx);
checkPos = setdiff(allPos, samplePositions);
checkPos = checkPos(unique(round(linspace(1, numel(checkPos), min(2000, numel(checkPos))))));
checkIdx = trainIdx(checkPos);
Pcheck = priorsTrain(:, checkPos);
Ycheck = data.Y(:, checkIdx);

fprintf('Fit sample %d, check set %d, test set %d (held-out %s)\n', ...
    numel(samplePositions), numel(checkPos), numel(testIdx), data.organs{heldOut});

% Fit diffusion (Gated gamma 1.0, Static gamma 0) on the 5000 sample.
% This part fits the two network guesses on the same small fit sample.
% Fitting both the same way makes their scores easy to compare.
fprintf('\n--- Fitting Gated (gamma 1.0) ---\n');
[thetaGated, lossGated] = train_diffusion_params(data, trainIdx, priorsTrain, 1.0, lambdaLoss);
fprintf('\n--- Fitting Static (gamma 0) ---\n');
[thetaStatic, lossStatic] = train_diffusion_params(data, trainIdx, priorsTrain, 0, lambdaLoss);

% This part fits the plain Ridge guess on the same 5000 rows.
% Using the same rows keeps the contest between Ridge and the network guess fair.
% Ridge on the same 5000 fit sample.
Xfit = priorsTrain(:, samplePositions).';
YfitT = data.Y(:, fitIdx).';
Wridge5k = (Xfit.' * Xfit + lambdaRidge * eye(data.nGenes)) \ (Xfit.' * YfitT);

% This part fits Ridge again on a much larger set of 30000 rows for reference.
% It shows how much Ridge gains just from seeing more rows.
% Ridge on 30000 (reference: the scale Ridge used in the earlier
% exploratory check that made it look so strong).
nRidge30k = 30000;
ridgePos30k = unique(round(linspace(1, numel(trainIdx), nRidge30k)));
X30k = priorsTrain(:, ridgePos30k).';
Y30k = data.Y(:, trainIdx(ridgePos30k)).';
Wridge30k = (X30k.' * X30k + lambdaRidge * eye(data.nGenes)) \ (X30k.' * Y30k);

% This part gets the network shapes ready once so they can be reused for both guesses.
% Doing it once saves time and keeps both guesses on the same footing.
% Eigendecompositions for the two gammas (cached across calls).
[Vgated, lamGated] = compute_tissue_eigendecomp(data.A, data.baseline, thetaGated(1));
[Vstatic, lamStatic] = compute_tissue_eigendecomp(data.A, data.baseline, 0);

% This part makes guesses for the check set and the test set with every guess.
% It groups the cases by cell line so each batch is handled in the right way.
% Predict the check set and the test set, batched by cell line.
cellCheck = data.cellIdx(checkIdx);
cellTest = data.cellIdx(testIdx);
YhatMeanCheck = Pcheck;
YhatRidge5kCheck = (Pcheck.' * Wridge5k).';
YhatRidge30kCheck = (Pcheck.' * Wridge30k).';
YhatStaticCheck = predict_diffusion_batch(Pcheck, Vstatic, lamStatic, cellCheck, thetaStatic);
YhatGatedCheck = predict_diffusion_batch(Pcheck, Vgated, lamGated, cellCheck, thetaGated);
YhatMeanTest = priorsTest;
YhatRidge5kTest = (priorsTest.' * Wridge5k).';
YhatRidge30kTest = (priorsTest.' * Wridge30k).';
YhatStaticTest = predict_diffusion_batch(priorsTest, Vstatic, lamStatic, cellTest, thetaStatic);
YhatGatedTest = predict_diffusion_batch(priorsTest, Vgated, lamGated, cellTest, thetaGated);

% This part prints the scores on the check set for every guess.
% It is the first place where the new guess is judged against Ridge.
fprintf('\n=== Held-in check set (%d training experiments, NOT in the fit sample) ===\n', numel(checkPos));
score_and_print('Mean', YhatMeanCheck, Ycheck);
score_and_print('Ridge-5k', YhatRidge5kCheck, Ycheck);
score_and_print('Ridge-30k', YhatRidge30kCheck, Ycheck);
score_and_print('Static', YhatStaticCheck, Ycheck);
score_and_print('Gated', YhatGatedCheck, Ycheck);

% This part prints the scores on the held out Lung test set for every guess.
% The test set is the honest check because none of those cases were used to fit.
fprintf('\n=== Held-out test set (%s, %d experiments) ===\n', data.organs{heldOut}, numel(testIdx));
score_and_print('Mean', YhatMeanTest, Ytest);
score_and_print('Ridge-5k', YhatRidge5kTest, Ytest);
score_and_print('Ridge-30k', YhatRidge30kTest, Ytest);
score_and_print('Static', YhatStaticTest, Ytest);
score_and_print('Gated', YhatGatedTest, Ytest);

fprintf('\nGated theta: ');
fprintf('%.6g ', thetaGated);
fprintf('\nStatic theta: ');
fprintf('%.6g ', thetaStatic);
fprintf('\nDone.\n');

% Prints one model's MSE, RMSE, mean correlation and precision on one line.
% This helper prints one guess score on one line.
% It works out the error and the match and then prints them together.
function score_and_print(name, Yhat, Ytrue)
mse = mean((Yhat(:) - Ytrue(:)).^2);
rmse = sqrt(mse);
[mRall, mPrec] = mean_metrics_diag(Yhat, Ytrue);
fprintf('%-10s MSE %.6f  RMSE %.6f  r_all %.4f  prec20 %.4f\n', name, mse, rmse, mRall, mPrec);
end

% This helper averages the match and top 20 scores across all cases.
% Averaging across cases gives one steady number for each guess.
% Averages the per-experiment correlation and precision across all experiments.
function [mRall, mPrec] = mean_metrics_diag(Yhat, Ytrue)
nExp = size(Ytrue, 2);
rAll = zeros(nExp, 1);
prec = zeros(nExp, 1);
for j = 1:nExp
    y = Ytrue(:, j);
    yh = Yhat(:, j);
    rAll(j) = pearson_diag(yh, y);
    [~, oT] = sort(abs(y), 'descend');
    [~, oH] = sort(abs(yh), 'descend');
    prec(j) = numel(intersect(oT(1:20), oH(1:20))) / 20;
end
mRall = mean(rAll);
mPrec = mean(prec);
end

% This helper works out how well two lists of numbers move together.
% It gives zero when one list is flat and has no ups and downs to match.
% Pearson correlation between two vectors, with 0 for a flat input.
function r = pearson_diag(a, b)
a = a(:);
b = b(:);
ac = a - mean(a);
bc = b - mean(b);
den = sqrt(sum(ac .^ 2)) * sqrt(sum(bc .^ 2));
if den == 0
    r = 0;
else
    r = sum(ac .* bc) / den;
end
end
