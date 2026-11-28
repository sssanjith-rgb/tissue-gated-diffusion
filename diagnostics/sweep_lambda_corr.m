% sweep_lambda_corr.m
% Phase 2 Step 3: Pearson correlation hybrid objective sweep, one
% fold (Skin). Run from the scripts folder. Uses the Phase 3 trainer
% in scripts/, which takes lambdaCorr as its 11th argument.
%
% The lambdaVar sweep showed that lifting the spread does not lift
% the correlation (r_all stayed flat at 0.19 while the spread rose
% to 0.56), so the gap is a shape problem, not a scale problem.
% lambdaCorr adds a direct penalty on the mean per-experiment
% Pearson correlation to the loss, so the optimizer is pushed to
% match the gene-ranking direction as well as the values.
%
% For each lambdaCorr in [0, 0.5, 1.0, 2.0] it fits Gated grid
% (grid mode, which converges cleanly with exitflag 1) and scores
% it on the held-in check set and the held-out Skin test set.
% Ridge-5k and Ridge-30k are fit once for reference. The success
% gate is whether r_all and precision rise toward Ridge-30k
% without the MSE getting much worse. A lambdaCorr that lifts r_all
% is the one to carry forward.
%
% Expected runtime is about 15 minutes for the 4 Gated fits.

clear; clc;

dataDir = '../data_real';
data = load_and_validate_data(dataDir);

heldOut = 1;
testIdx = find(data.organIdx == heldOut);
trainIdx = find(data.organIdx ~= heldOut);
% Build the leakage-free prior for this fold, then score every model on it.
priorsFold = compute_fold_priors(data, heldOut);
priorsTrain = priorsFold(:, trainIdx);
priorsTest = priorsFold(:, testIdx);
Ytest = data.Y(:, testIdx);

lambdaRidge = 10;
lambdaLoss = 0.5;
maxFit = 5000;
tGrid = [0.5, 1.5, 4.0];
lambdaVar = 0.0;
lambdaCorrValues = [0, 0.5, 1.0, 2.0];

% Fit sample and check set, mirroring check_model_fit.m.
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

fprintf('lambdaCorr sweep, fit sample %d, check set %d, test set %d (held-out %s)\n', ...
    numel(samplePositions), numel(checkPos), numel(testIdx), data.organs{heldOut});
fprintf('lambdaCorr values: ');
fprintf('%.2f ', lambdaCorrValues);
fprintf('\n');

% Ridge-5k and Ridge-30k for reference, fit once.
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

% Eigendecomposition for gamma 1.0, shared across the sweep.
[Vgated, lamGated] = compute_tissue_eigendecomp(data.A, data.baseline, 1.0);

cellCheck = data.cellIdx(checkIdx);
cellTest = data.cellIdx(testIdx);

fprintf('\n=== Reference (lambdaCorr does not apply) ===\n');
fprintf('%-18s %8s %8s %8s %8s %8s\n', 'Method', 'MSE', 'RMSE', 'r_all', 'prec20', 'spread');
fprintf('--- Check set ---\n');
score_and_print('Mean', Pcheck, Ycheck);
score_and_print('Ridge-5k', YhatRidge5kCheck, Ycheck);
score_and_print('Ridge-30k', YhatRidge30kCheck, Ycheck);
fprintf('--- Test set (Skin) ---\n');
score_and_print('Mean', priorsTest, Ytest);
score_and_print('Ridge-5k', YhatRidge5kTest, Ytest);
score_and_print('Ridge-30k', YhatRidge30kTest, Ytest);

% Sweep lambdaCorr for Gated grid.
for li = 1:numel(lambdaCorrValues)
    lc = lambdaCorrValues(li);
    fprintf('\n=== lambdaCorr %.2f ===\n', lc);
    fprintf('--- Fitting Gated grid ---\n');
    [thetaG, lossG] = train_diffusion_params(data, trainIdx, priorsTrain, 1.0, lambdaLoss, 'grid', tGrid, 400, 1200, lambdaVar, lc);
    fprintf('Fit objective: Gated grid %.6f\n', lossG);

    YhatGCheck = predict_diffusion_batch(Pcheck, Vgated, lamGated, cellCheck, thetaG);
    YhatGTest = predict_diffusion_batch(priorsTest, Vgated, lamGated, cellTest, thetaG);

    fprintf('%-18s %8s %8s %8s %8s %8s\n', 'Method', 'MSE', 'RMSE', 'r_all', 'prec20', 'spread');
    fprintf('--- Check set ---\n');
    score_and_print('Gated grid', YhatGCheck, Ycheck);
    fprintf('--- Test set (Skin) ---\n');
    score_and_print('Gated grid', YhatGTest, Ytest);
    fprintf('Gated grid theta:  ');
    fprintf('%.6g ', thetaG);
    fprintf('\n');
end

fprintf('\nDone. Compare r_all and precision across lambdaCorr values.\n');

% Prints one setting's MSE, RMSE, mean correlation, precision and spread on one line.
function score_and_print(name, Yhat, Ytrue)
mse = mean((Yhat(:) - Ytrue(:)).^2);
rmse = sqrt(mse);
[mRall, mPrec] = mean_metrics_diag(Yhat, Ytrue);
ratio = spread_ratio(Yhat, Ytrue);
fprintf('%-18s %8.6f %8.6f %8.4f %8.4f %8.4f\n', name, mse, rmse, mRall, mPrec, ratio);
end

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

% Mean per-experiment standard deviation of the predictions divided
% by the same for the truth. Below 1 means the predictions are
% compressed toward the mean; near 1 means the spread matches.
% Mean predicted spread over mean true spread, near 1 means the spread matches.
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
