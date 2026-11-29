% This file is like the Ridge residual test but it also rewards guesses that match the shape of the truth.
% It matters because a guess can have a small error yet still miss which genes move most.
% check_ridge_residual.m
% Phase 2 Step 2 + Step 3 combined: Ridge-Residual Diffusion with Pearson correlation loss, one fold (Skin).
% Run from the scripts folder.
%
% The idea: Ridge is a strong linear anchor, but it cannot see the
% gene network. Diffusion is a network model, but on its own it is
% compressed and weak. Ridge-Residual Diffusion uses Ridge as the
% baseline and trains the diffusion operator strictly to model the
% network-propagated residuals, so the final prediction is
%   Yhat = Yhat_ridge + Diffusion(residual prior).
% The residual prior is the leakage-free cross-tissue mean of the
% residuals for the same drug, computed by reusing compute_fold_priors
% on a copy of the data struct whose Y is the full residual matrix.
% The diffusion is trained on residuals (dataRes.Y is the residual
% matrix), so train_diffusion_params needs no change. Grid mode is
% used for the diffusion fits because it converges cleanly
% (exitflag 1), and lambdaVar is passed through so the spread
% penalty can be tested on the residual model too.
%
% The script scores, on the held-in check set and the held-out Skin
% test set: Mean, Ridge-5k, Ridge-30k, Ridge (full training set),
% standard Gated grid, Ridge-Residual with Gated, and Ridge-Residual
% with Static. If Ridge-Residual beats Ridge on r_all and precision
% without hurting MSE, the residual framing is the way forward.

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
Ytrain = data.Y(:, trainIdx);
Ytest = data.Y(:, testIdx);

lambdaRidge = 10;
lambdaLoss = 0.5;
maxFit = 5000;
tGrid = [0.5, 1.5, 4.0];
lambdaVar = 0.0;
lambdaCorr = 2.0;

% This part picks a small fit set and a separate check set that do not overlap.
% Keeping them apart stops the check from flattering a guess that already saw those rows.
% Fit sample and check set, mirroring check_model_fit.m so the check
% set is disjoint from the diffusion fit sample.
if numel(trainIdx) > maxFit
    samplePositions = unique(round(linspace(1, numel(trainIdx), maxFit)));
else
    samplePositions = 1:numel(trainIdx);
end
fitIdx = trainIdx(samplePositions);
Pfit = priorsTrain(:, samplePositions);
Yfit = data.Y(:, fitIdx);
cellFit = data.cellIdx(fitIdx);

allPos = 1:numel(trainIdx);
checkPos = setdiff(allPos, samplePositions);
checkPos = checkPos(unique(round(linspace(1, numel(checkPos), min(2000, numel(checkPos))))));
checkIdx = trainIdx(checkPos);
Pcheck = priorsTrain(:, checkPos);
Ycheck = data.Y(:, checkIdx);

fprintf('Fit sample %d, check set %d, test set %d (held-out %s)\n', ...
    numel(samplePositions), numel(checkPos), numel(testIdx), data.organs{heldOut});
fprintf('Ridge-Residual diagnostic, lambdaVar %.2f, grid mode.\n', lambdaVar);

% This part fits the plain Ridge guess on all the training rows.
% That full Ridge guess is the base that the network guess will try to improve.
% Ridge on the FULL training set (the benchmark anchor).
Xtrain = priorsTrain.';
YtrainT = Ytrain.';
WridgeFull = (Xtrain.' * Xtrain + lambdaRidge * eye(data.nGenes)) \ (Xtrain.' * YtrainT);
YhatRidgeTrain = (priorsTrain.' * WridgeFull).';
YhatRidgeTest = (priorsTest.' * WridgeFull).';
YhatRidgeCheck = (Pcheck.' * WridgeFull).';

% This part fits Ridge on smaller samples for reference.
% Those smaller fits show how Ridge changes when it sees fewer rows.
% Ridge-5k and Ridge-30k for reference.
Xfit = priorsTrain(:, samplePositions).';
YfitT = data.Y(:, fitIdx).';
Wridge5k = (Xfit.' * Xfit + lambdaRidge * eye(data.nGenes)) \ (Xfit.' * YfitT);
nRidge30k = 30000;
ridgePos30k = unique(round(linspace(1, numel(trainIdx), nRidge30k)));
X30k = priorsTrain(:, ridgePos30k).';
Y30k = data.Y(:, trainIdx(ridgePos30k)).';
Wridge30k = (X30k.' * X30k + lambdaRidge * eye(data.nGenes)) \ (X30k.' * Y30k);
YhatRidge5kCheck = (Pcheck.' * Wridge5k).';
YhatRidge30kCheck = (Pcheck.' * Wridge30k).';
YhatRidge5kTest = (priorsTest.' * Wridge5k).';
YhatRidge30kTest = (priorsTest.' * Wridge30k).';

% This part works out what Ridge got wrong on every case.
% Those misses are what the network guess will be trained to fix.
% Full residual matrix. Train residuals come from the full Ridge fit.
% Test residuals use the known test truth (evaluation only); the
% residual prior for a test experiment never uses its own residual
% because the held-out organ is excluded from the prior.
Rfull = zeros(size(data.Y));
Rfull(:, trainIdx) = Ytrain - YhatRidgeTrain;
Rfull(:, testIdx) = Ytest - YhatRidgeTest;

% This part builds starting guesses from the misses in the same fair way as before.
% It reuses the same rule so no test answer can leak into the start.
% Residual priors: reuse compute_fold_priors on a copy of the data
% struct whose Y is the residual matrix. The grouping and the
% leakage-free rule are identical to the standard prior.
dataRes = data;
dataRes.Y = Rfull;
resPriorsFold = compute_fold_priors(dataRes, heldOut);
resPriorsTrain = resPriorsFold(:, trainIdx);
resPriorsTest = resPriorsFold(:, testIdx);
resPriorsCheck = resPriorsFold(:, checkIdx);

% Train diffusion on residuals, grid mode, Gated and Static.
% This part fits the network guess on the misses with two settings and also fits the plain network guess.
% Fitting both ways shows if fixing the misses beats guessing from scratch.
fprintf('\n--- Fitting residual Gated grid (gamma 1.0) ---\n');
[thetaResGated, lossResGated] = train_diffusion_params(dataRes, trainIdx, resPriorsTrain, 1.0, lambdaLoss, 'grid', tGrid, 400, 1200, lambdaVar, lambdaCorr);
fprintf('\n--- Fitting residual Static grid (gamma 0) ---\n');
[thetaResStatic, lossResStatic] = train_diffusion_params(dataRes, trainIdx, resPriorsTrain, 0, lambdaLoss, 'grid', tGrid, 400, 1200, lambdaVar, lambdaCorr);
fprintf('\n--- Fitting standard Gated grid (gamma 1.0, for reference) ---\n');
[thetaGated, lossGated] = train_diffusion_params(data, trainIdx, priorsTrain, 1.0, lambdaLoss, 'grid', tGrid, 400, 1200, lambdaVar, lambdaCorr);

fprintf('\nResidual fit objectives: Gated %.6f, Static %.6f; standard Gated %.6f\n', ...
    lossResGated, lossResStatic, lossGated);

% This part gets the network shapes ready once so they can be reused for both guesses.
% Doing it once saves time and keeps both guesses on the same footing.
% Eigendecompositions for the two gammas.
[Vgated, lamGated] = compute_tissue_eigendecomp(data.A, data.baseline, 1.0);
[Vstatic, lamStatic] = compute_tissue_eigendecomp(data.A, data.baseline, 0);

% This part asks the network guess to predict the misses and then adds them to the Ridge guess.
% Adding the predicted miss back should move the Ridge guess closer to the truth.
% Predict residuals and add them to the Ridge predictions.
cellCheck = data.cellIdx(checkIdx);
cellTest = data.cellIdx(testIdx);

YhatResGatedCheck = predict_diffusion_batch(resPriorsCheck, Vgated, lamGated, cellCheck, thetaResGated);
YhatResStaticCheck = predict_diffusion_batch(resPriorsCheck, Vstatic, lamStatic, cellCheck, thetaResStatic);
YhatResGatedTest = predict_diffusion_batch(resPriorsTest, Vgated, lamGated, cellTest, thetaResGated);
YhatResStaticTest = predict_diffusion_batch(resPriorsTest, Vstatic, lamStatic, cellTest, thetaResStatic);

YhatRidgeResGatedCheck = YhatRidgeCheck + YhatResGatedCheck;
YhatRidgeResStaticCheck = YhatRidgeCheck + YhatResStaticCheck;
YhatRidgeResGatedTest = YhatRidgeTest + YhatResGatedTest;
YhatRidgeResStaticTest = YhatRidgeTest + YhatResStaticTest;

% This part also makes the plain network guess for reference.
% It gives one more point of comparison on the same check and test sets.
% Standard Gated predictions for reference.
YhatGatedCheck = predict_diffusion_batch(Pcheck, Vgated, lamGated, cellCheck, thetaGated);
YhatGatedTest = predict_diffusion_batch(priorsTest, Vgated, lamGated, cellTest, thetaGated);

% This part prints the scores on the check set for every guess.
% It is the first place where the new guess is judged against Ridge.
fprintf('\n=== Held-in check set (%d training experiments, NOT in the fit sample) ===\n', numel(checkPos));
fprintf('%-22s %8s %8s %8s %8s %8s\n', 'Method', 'MSE', 'RMSE', 'r_all', 'prec20', 'spread');
score_and_print('Mean', Pcheck, Ycheck);
score_and_print('Ridge-5k', YhatRidge5kCheck, Ycheck);
score_and_print('Ridge-30k', YhatRidge30kCheck, Ycheck);
score_and_print('Ridge (full)', YhatRidgeCheck, Ycheck);
score_and_print('Gated grid', YhatGatedCheck, Ycheck);
score_and_print('Ridge-Res Gated', YhatRidgeResGatedCheck, Ycheck);
score_and_print('Ridge-Res Static', YhatRidgeResStaticCheck, Ycheck);

% This part prints the scores on the held out Skin test set for every guess.
% The test set is the honest check because none of those cases were used to fit.
fprintf('\n=== Held-out test set (%s, %d experiments) ===\n', data.organs{heldOut}, numel(testIdx));
fprintf('%-22s %8s %8s %8s %8s %8s\n', 'Method', 'MSE', 'RMSE', 'r_all', 'prec20', 'spread');
score_and_print('Mean', priorsTest, Ytest);
score_and_print('Ridge-5k', YhatRidge5kTest, Ytest);
score_and_print('Ridge-30k', YhatRidge30kTest, Ytest);
score_and_print('Ridge (full)', YhatRidgeTest, Ytest);
score_and_print('Gated grid', YhatGatedTest, Ytest);
score_and_print('Ridge-Res Gated', YhatRidgeResGatedTest, Ytest);
score_and_print('Ridge-Res Static', YhatRidgeResStaticTest, Ytest);

fprintf('\nResidual Gated theta:  ');
fprintf('%.6g ', thetaResGated);
fprintf('\nResidual Static theta: ');
fprintf('%.6g ', thetaResStatic);
fprintf('\nStandard Gated theta:  ');
fprintf('%.6g ', thetaGated);
fprintf('\nDone.\n');

% Prints one model's MSE, RMSE, mean correlation and precision on one line.
% This helper prints one guess score on one line.
% It works out the error and the match and then prints them together.
function score_and_print(name, Yhat, Ytrue)
mse = mean((Yhat(:) - Ytrue(:)).^2);
rmse = sqrt(mse);
[mRall, mPrec] = mean_metrics_diag(Yhat, Ytrue);
ratio = spread_ratio(Yhat, Ytrue);
fprintf('%-22s %8.6f %8.6f %8.4f %8.4f %8.4f\n', name, mse, rmse, mRall, mPrec, ratio);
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

% This helper compares how wide the guesses are with how wide the truth is.
% A value below one means the guesses are squeezed toward the middle.
% Mean per-experiment standard deviation of the predictions divided
% by the same for the truth. Below 1 means the predictions are
% compressed toward the mean; near 1 means the spread matches.
function ratio = spread_ratio(Yhat, Ytrue)
nExp = size(Ytrue, 2);
sHat = zeros(nExp, 1);
sTrue = zeros(nExp, 1);
for j = 1:nExp
    sHat(j) = std(Yhat(:, j));
    sTrue(j) = std(Ytrue(:, j));
end
ratio = mean(sHat) / mean(sTrue);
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
