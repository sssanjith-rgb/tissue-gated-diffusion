% This file asks if giving the network guess more training rows helps it catch up with Ridge.
% It matters because more rows cost more time so we need to know if they are worth it.
% Phase 2 Final Push Step 3: Stratified sample-size scaling diagnostic.
% Tests whether fitting diffusion on more training rows closes the gap
% to Ridge. Fits Gated grid (gamma 1.0) at 5k, 15k, and 30k fit samples
% on the Skin fold, scoring on one fixed check set and the held-out
% Skin test set, with Ridge-5k, Ridge-15k, Ridge-30k, and Ridge full
% for reference. Run from scripts/ with dataDir '../data_real'.
% The trainer's maxFitExperiments parameter controls the fit sample.
% Follows the same structure as check_model_fit.m (same loader, priors,
% Ridge formula, eigendecomposition, batched predictions, scoring).
clear; clc;
dataDir = '../data_real';
heldOut = 1;  % Skin (organ 1)
sampleSizes = [5000, 15000, 30000];
lambdaRidge = 10;
lambdaLoss = 0.5;
tGrid = [0.5, 1.5, 4.0];
lambdaVar = 0.0;
lambdaCorr = 0.0;

fprintf('Scaling diagnostic: Gated grid at fit samples %s, held-out Skin.\n', ...
    mat2str(sampleSizes));

% This part loads the real data and splits it into Skin test cases and all other training cases.
% It also builds the fair starting guesses for this fold.
data = load_and_validate_data(dataDir);
testIdx = find(data.organIdx == heldOut);
trainIdx = find(data.organIdx ~= heldOut);
% Build the leakage-free prior for this fold, then score every model on it.
priorsFold = compute_fold_priors(data, heldOut);
priorsTrain = priorsFold(:, trainIdx);
priorsTest = priorsFold(:, testIdx);
Ytest = data.Y(:, testIdx);
nTrain = numel(trainIdx);
fprintf('Training experiments: %d; test experiments: %d.\n', ...
    nTrain, numel(testIdx));

% This part picks one fixed check set that stays apart from even the largest fit sample.
% One fixed check set lets every sample size be judged on the same cases.
% One fixed check set, disjoint from the LARGEST fit sample (30k), so
% the same check set scores every sample size.
maxK = max(sampleSizes);
maxPos = unique(round(linspace(1, nTrain, maxK)));
allPos = 1:nTrain;
checkPos = setdiff(allPos, maxPos);
checkPos = checkPos(unique(round(linspace(1, numel(checkPos), ...
    min(2000, numel(checkPos))))));
checkIdx = trainIdx(checkPos);
Pcheck = priorsTrain(:, checkPos);
Ycheck = data.Y(:, checkIdx);
fprintf('Check set: %d experiments, disjoint from all fit samples.\n', ...
    numel(checkPos));
cellCheck = data.cellIdx(checkIdx);
cellTest = data.cellIdx(testIdx);

% This part gets the network shapes ready once for the network guess.
% Sharing them across sample sizes keeps the test clean and saves time.
% Eigendecomposition for Gated (gamma 1.0), shared across sample sizes.
[Vgated, lamGated] = compute_tissue_eigendecomp(data.A, data.baseline, 1.0);

% This part scores the plain starting guess with no fitting at all.
% It is the lowest bar that any fitted guess should beat.
% Mean baseline (the prior itself is the prediction).
YhatMeanCheck = Pcheck;
YhatMeanTest = priorsTest;
[mseC, rC, pC, sC] = score_predictions(YhatMeanCheck, Ycheck);
[mseT, rT, pT, sT] = score_predictions(YhatMeanTest, Ytest);
fprintf('Mean check: MSE %.6f r_all %.4f prec20 %.4f spread %.4f\n', ...
    mseC, rC, pC, sC);
fprintf('Mean test : MSE %.6f r_all %.4f prec20 %.4f spread %.4f\n', ...
    mseT, rT, pT, sT);

% This part loops through the three sample sizes and fits Ridge and the network guess at each one.
% Going size by size shows how the gap between them changes as rows are added.
% Ridge and Gated at each sample size.
for s = 1:numel(sampleSizes)
    k = sampleSizes(s);
    fprintf('\n--- Fit sample %d ---\n', k);
    % Fit sample positions (mirrors the sampling in train_diffusion_params).
    if nTrain > k
        samplePos = unique(round(linspace(1, nTrain, k)));
    else
        samplePos = 1:nTrain;
    end
    fitIdx = trainIdx(samplePos);
    % Ridge on this sample.
    Xfit = priorsTrain(:, samplePos).';
    YfitT = data.Y(:, fitIdx).';
    Wridge = (Xfit.' * Xfit + lambdaRidge * eye(data.nGenes)) \ (Xfit.' * YfitT);
    YhatRidgeCheck = (Pcheck.' * Wridge).';
    YhatRidgeTest = (priorsTest.' * Wridge).';
    [mseC, rC, pC, sC] = score_predictions(YhatRidgeCheck, Ycheck);
    [mseT, rT, pT, sT] = score_predictions(YhatRidgeTest, Ytest);
    fprintf('Ridge-%dk check: MSE %.6f r_all %.4f prec20 %.4f spread %.4f\n', ...
        round(k/1000), mseC, rC, pC, sC);
    fprintf('Ridge-%dk test : MSE %.6f r_all %.4f prec20 %.4f spread %.4f\n', ...
        round(k/1000), mseT, rT, pT, sT);
    % Gated grid on this sample.
    tic;
    [theta, loss] = train_diffusion_params(data, trainIdx, priorsTrain, ...
        1.0, lambdaLoss, 'grid', tGrid, 400, 1200, lambdaVar, lambdaCorr, k);
    elapsed = toc;
    fprintf('Gated fit time: %.1f s. Theta: %s\n', elapsed, mat2str(theta, 6));
    YhatGatedCheck = predict_diffusion_batch(Pcheck, Vgated, lamGated, cellCheck, theta);
    YhatGatedTest = predict_diffusion_batch(priorsTest, Vgated, lamGated, cellTest, theta);
    [mseC, rC, pC, sC] = score_predictions(YhatGatedCheck, Ycheck);
    [mseT, rT, pT, sT] = score_predictions(YhatGatedTest, Ytest);
    fprintf('Gated-%dk check: MSE %.6f r_all %.4f prec20 %.4f spread %.4f\n', ...
        round(k/1000), mseC, rC, pC, sC);
    fprintf('Gated-%dk test : MSE %.6f r_all %.4f prec20 %.4f spread %.4f\n', ...
        round(k/1000), mseT, rT, pT, sT);
end

% This part fits Ridge on every training row for a final reference point.
% It shows the best Ridge can do when it sees all the rows.
% Ridge full (all training rows).
Xfull = priorsTrain.';
YfullT = data.Y(:, trainIdx).';
Wfull = (Xfull.' * Xfull + lambdaRidge * eye(data.nGenes)) \ (Xfull.' * YfullT);
YhatFullCheck = (Pcheck.' * Wfull).';
YhatFullTest = (priorsTest.' * Wfull).';
[mseC, rC, pC, sC] = score_predictions(YhatFullCheck, Ycheck);
[mseT, rT, pT, sT] = score_predictions(YhatFullTest, Ytest);
fprintf('\nRidge-full check: MSE %.6f r_all %.4f prec20 %.4f spread %.4f\n', ...
    mseC, rC, pC, sC);
fprintf('Ridge-full test : MSE %.6f r_all %.4f prec20 %.4f spread %.4f\n', ...
    mseT, rT, pT, sT);

fprintf('\nDone. Compare Gated r_all and precision across fit samples.\n');

% This helper works out the error and match scores for one set of guesses.
% It looks at each case in turn and then averages the scores across all cases.
function [mse, rAll, prec20, spread] = score_predictions(Yhat, Y)
    % MSE, mean per-experiment Pearson, mean precision@20, spread ratio.
    err = Yhat - Y;
    mse = mean(err(:).^2);
    nExp = size(Y, 2);
    rs = zeros(1, nExp);
    precs = zeros(1, nExp);
    stds = zeros(1, nExp);
    stdsT = zeros(1, nExp);
    for i = 1:nExp
        y = Y(:, i);
        yh = Yhat(:, i);
        rs(i) = pearson_r(yh, y);
        [~, idxT] = sort(abs(y), 'descend');
        topT = idxT(1:20);
        [~, idxP] = sort(abs(yh), 'descend');
        topP = idxP(1:20);
        precs(i) = numel(intersect(topT, topP)) / 20;
        stds(i) = std(yh);
        stdsT(i) = std(y);
    end
    rAll = mean(rs);
    prec20 = mean(precs);
    spread = mean(stds) / mean(stdsT);
end

% This helper works out how well two lists of numbers move together.
% It gives zero when one list is flat and has no ups and downs to match.
% Pearson correlation between two vectors, with 0 for a flat input.
function r = pearson_r(x, y)
    x = x(:); y = y(:);
    xm = mean(x); ym = mean(y);
    xc = x - xm; yc = y - ym;
    denom = sqrt(sum(xc.^2) * sum(yc.^2));
    if denom == 0
        r = 0;
    else
        r = sum(xc .* yc) / denom;
    end
end
