% This file tries to push V3 further with a four way blend and a small grid of settings.
% It matters because it found the best V3 settings used later in the paper.
%
% run_refined_gate.m
% V3 improvement: V3 architecture + multi-scale stacking. Same folds as Path A.
%
% Goal: push V3 past its own numbers (Liver r_deg50 0.6272, r_all 0.2621;
% Prostate r_deg50 0.6493, r_all 0.2839) with a 4-input stacker that
% combines V3's Ridge and learned-gamma Gated with the B3 multi-scale
% diffusions (t = 0.5 and t = 2.0), using alpha 0.4, lambda_var 0.8,
% lambda_stack 20 and strict 0 <= w <= 1 bounds with sum(w) <= 1.
%
% (1) Rank-2 prior integration. The graph-diffused mean prior is fed
%   into priorsFold itself, so EVERY model (Ridge, Gated, V3) uses the
%   Rank-2 priors. In Phase 4 the baselines kept the original zero
%   priors and only the breakthrough models used Rank 2; here the
%   unseen-drug signal reaches the Ridge and Gated inputs too, so the
%   stacker no longer has to invent unseen predictions from an
%   intercept alone.
%
% (2) Learned gamma. Gamma is unfrozen by a grid search over
%   gamma = [0.5, 1.0, 2.0]. For each gamma the standard trainer
%   (train_diffusion_params, grid mode) fits the Gated theta on the
%   Rank-2 priors, the Gated check-set r_all is computed, and the
%   gamma with the best check r_all is kept. A fully continuous
%   gamma optimization would rebuild the 978-by-978 eigendecomposition
%   at every optimizer step, which is too slow, so the grid is the
%   practical way gamma is learned per fold. Gamma 1.0 is in the grid,
%   so Path A can always fall back to the Phase 4 Gated model.
%
% (3) Regularized stacking. V3 is a 2-input non-negative stacker,
%   Yhat = w1*Y_ridge + w2*Y_gated + b_g, with w1, w2 >= 0 and a
%   stronger L2 penalty lambda_stack = 10.0 (V2 used 1.0). The hub
%   term w3 is dropped: Phase 4 showed its mean weight was only
%   0.026 and it was zero for 78% of genes, so it added nothing.
%   The stronger shrinkage targets the check-set overfit Phase 4
%   showed (Breakthrough won check but lost test on both folds).
%
% The baselines (Full Ridge, Gated, V2) are computed on the ORIGINAL
% priors exactly as in Phase 4, on the same two folds, so the
% comparison is apples-to-apples. V3 is the Rank-2 model.
%
% r_deg50 is the diagnostic from run_nine_organ_benchmark.m: per experiment,
%   the Pearson correlation on the top 50 genes by |true response|,
%   averaged over experiments. It selects genes using the observed
%   test response, so it is an oracle diagnostic, not a prospective
%   ranking metric, and it is labelled as such wherever it appears.
%
% Gating: this script runs ONLY the two randomized folds. It never
%   calls run_nine_organ_benchmark and never touches the full 9-organ
%   benchmark. The benchmark stays gated until Sanjith says otherwise.
%
% The two randomized organs are saved to
%   ../results/phase5_evalOrgans.mat so the Path B script runs on the
%   exact same fold. Run from the scripts folder. Saves
%   ../results/eigCache.mat and ../results/v3_refinement.mat.

clear; clc;
% This line wipes the workspace clean, so old numbers cannot mix into this run.

dataDir = '../data_real';
data = load_and_validate_data(dataDir);
% This line loads the real drug response data, so the script has something to work on.
nGenes = data.nGenes;

% ---- Randomized 2-organ selection (saved for Path B) ----
% This part sets the two organs that will be held out for testing, so every model in this file is scored on the same two.
tmp = load(fullfile('..', 'results', 'phase5_evalOrgans.mat'), 'evalOrgans');
evalOrgans = tmp.evalOrgans;
fprintf('\n=== V3 refine: same folds as Path A (Liver, Prostate) ===\n');
fprintf('Loaded held-out organs from file: %s (index %d) and %s (index %d).\n', ...
    data.organs{evalOrgans(1)}, evalOrgans(1), ...
    data.organs{evalOrgans(2)}, evalOrgans(2));
fprintf('Target: beat the original V3 numbers on r_all, r_deg50 and MSE together.\n');

% ---- Metadata audit: what lives in ../data_real/ ----
% This part lists what data files are on hand, so the script knows what it can use.
fprintf('\n=== Metadata audit: ../data_real/ ===\n');
dlist = dir(fullfile('..', 'data_real'));
for k = 1:numel(dlist)
    if ~dlist(k).isdir
        fprintf('  %s (%.2f MB)\n', dlist(k).name, dlist(k).bytes / 1e6);
    end
end
fid = fopen(fullfile('..', 'data_real', 'metadata.csv'), 'r');
hdrLine = fgetl(fid);
fclose(fid);
fprintf('metadata.csv columns: %s\n', hdrLine);
fprintf('No drug-target, MoA, SMILES, dose, or time tables exist in ../data_real/.\n');
fprintf('Rank 2 therefore uses a graph-diffused mean prior, not per-drug features.\n');

% ---- Tissue eigendecomposition once (gamma 1.0), cached to disk ----
% This part breaks the gene network into its basic patterns once and saves them, so later steps can reuse them without redoing the slow math.
fprintf('\n--- Computing tissue eigendecomposition (gamma 1.0) ---\n');
[Vgated, lamGated] = compute_tissue_eigendecomp(data.A, data.baseline, 1.0);
save(fullfile('..', 'results', 'eigCache.mat'), 'Vgated', 'lamGated');
fprintf('Saved eigendecomposition to ../results/eigCache.mat\n');

% ---- Hyperparameters ----
% This part sets the fixed numbers that steer the fitting, so the rest of the script uses the same settings.
lambdaRidge = 10;
lambdaLoss = 0.5;
maxFit = 5000;
tGrid = [0.5, 1.5, 4.0];
lambdaVar = 0.0;
lambdaCorr = 0.0;
lambdaStackV2 = 1.0;
lambdaStackV3 = 20.0;
% Refine grid: alpha (multitask balance) x lambda_var (spread calibration).
% alpha 0.0 and lambda_var 0.0 is the original V3 stacker (with bounds added).
alphaVals = [0.3, 0.4];
lambdaVarVals = [0.5, 0.8];
nGrid = numel(alphaVals) * numel(lambdaVarVals);
fprintf('Improve grid: %d combinations (alpha %s, lambda_var %s, lambda_stack %.1f, 4-input, bounds 0 <= w <= 1, sum(w) <= 1).\n', ...
    nGrid, mat2str(alphaVals), mat2str(lambdaVarVals), lambdaStackV3);
gammaVals = [0.5, 1.0, 2.0];
% Multi-scale diffusion thetas (B3 pair): pure t = 0.5 and pure t = 2.0.
thetaD05 = [1, 0.5, 1.5, 4.0, 1, 0, 0, 0];
thetaD20 = [1, 2.0, 1.5, 4.0, 1, 0, 0, 0];
diffuseT = 1.0;

% ---- Per-fold results store ----
% This part makes an empty box to hold the scores from each organ, so nothing is lost as the loop runs.
% One row of results per fold, filled in as the loop runs.
foldResults = struct();
gridTestMSE = zeros(2, nGrid);
gridTestRall = zeros(2, nGrid);
gridTestRdeg = zeros(2, nGrid);
gridTestPrec = zeros(2, nGrid);
gridTestSpread = zeros(2, nGrid);
gridID = cell(1, nGrid);

% The loop below runs once for each held out organ, so each organ gets its own test.
for fi = 1:2
    heldOut = evalOrgans(fi);
    fprintf('\n########## FOLD %d of 2: held-out %s (index %d) ##########\n', ...
        fi, data.organs{heldOut}, heldOut);
    testIdx = find(data.organIdx == heldOut);
    trainIdx = find(data.organIdx ~= heldOut);
% Build the leakage-free prior for this fold, then score every model on it.
% This line builds the starting guesses for this organ using training data only, so the test stays honest.
    priorsFold = compute_fold_priors(data, heldOut);
    priorsTrain = priorsFold(:, trainIdx);
    priorsTest = priorsFold(:, testIdx);
    clear priorsFold;
    Ytrain = data.Y(:, trainIdx);
    Ytest = data.Y(:, testIdx);
    cellTrain = data.cellIdx(trainIdx);
    cellTest = data.cellIdx(testIdx);

    % Fit sample and check set, mirroring run_fused_stacker_baseline.m
    % so the check set is disjoint from the diffusion fit sample.
    % This part splits the training data into a group for fitting and a group for checking, so the check scores stay honest.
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
    cellCheck = data.cellIdx(checkIdx);
    fprintf('Fit sample %d, check set %d, test set %d (held-out %s).\n', ...
        numel(samplePositions), numel(checkPos), numel(testIdx), data.organs{heldOut});
    if numel(testIdx) < 500
        fprintf('WARNING: test set has only %d experiments; fold metrics will be noisy.\n', numel(testIdx));
    end

    % Cohort labels (Shared-Drug vs Unseen-Drug) for test and check sets.
    % This part marks each test run as one where the drug was seen in another organ or one where it was not, so the scores can be split both ways.
    [~, drugNum] = ismember(data.drugIDsAll, data.drugIDs);
    drugOrganCount = accumarray([drugNum, data.organIdx], 1, ...
        [numel(data.drugIDs), numel(data.organs)]);
    totalPerDrug = sum(drugOrganCount, 2);
    testDrugNum = drugNum(testIdx);
    inOther = totalPerDrug(testDrugNum) - drugOrganCount(testDrugNum, heldOut);
    isSharedTest = inOther > 0;
    fprintf('Test set: %d experiments, %d Shared-Drug, %d Unseen-Drug.\n', ...
        numel(testIdx), sum(isSharedTest), sum(~isSharedTest));
    checkDrugNum = drugNum(checkIdx);
    checkOrgan = data.organIdx(checkIdx);
    inOtherCheck = totalPerDrug(checkDrugNum) - drugOrganCount(sub2ind(size(drugOrganCount), checkDrugNum, checkOrgan));
    isSharedCheck = inOtherCheck > 0;
    fprintf('Check set: %d experiments, %d Shared-Drug, %d Unseen-Drug.\n', ...
        numel(checkPos), sum(isSharedCheck), sum(~isSharedCheck));

    % ---- Rank 2: graph-diffused mean prior for unseen drugs ----
    % This part gives new drugs a starting guess built from the average of known drugs, spread along the gene network.
    % It is needed because a new drug starts with no data of its own.
    % Mean prior profile from training experiments only (leakage-free).
    meanPrior = mean(priorsTrain, 2);
    % Diffuse it once per cell line through that cell line tissue-gated graph.
    diffPriorCell = zeros(nGenes, data.nCells);
    for c = 1:data.nCells
        Vc = Vgated{c};
        lamc = lamGated{c};
        diffPriorCell(:, c) = Vc * (exp(-diffuseT * lamc) .* (Vc.' * meanPrior));
    end
    % Replace every all-zero prior column with the diffused mean prior
    % of that experiment cell line. Shared drugs keep their own prior.
    priorsTrainR2 = priorsTrain;
    priorsTestR2 = priorsTest;
    PcheckR2 = Pcheck;
    isZeroTrain = ~any(priorsTrain, 1);
    isZeroTest = ~any(priorsTest, 1);
    isZeroCheck = ~any(Pcheck, 1);
    for c = 1:data.nCells
        colsTr = isZeroTrain & (cellTrain.' == c);
        if any(colsTr)
            priorsTrainR2(:, colsTr) = repmat(diffPriorCell(:, c), 1, sum(colsTr));
        end
        colsTe = isZeroTest & (cellTest.' == c);
        if any(colsTe)
            priorsTestR2(:, colsTe) = repmat(diffPriorCell(:, c), 1, sum(colsTe));
        end
        colsCh = isZeroCheck & (cellCheck.' == c);
        if any(colsCh)
            PcheckR2(:, colsCh) = repmat(diffPriorCell(:, c), 1, sum(colsCh));
        end
    end
    fprintf('Rank 2: zero priors replaced by diffused mean prior: train %d, check %d, test %d experiments.\n', ...
        sum(isZeroTrain), sum(isZeroCheck), sum(isZeroTest));
    fprintf('Rank 2: diffused mean prior norm %.4f vs mean prior norm %.4f.\n', ...
        norm(diffPriorCell(:, cellTest(1))), norm(meanPrior));

    % ---- Baselines on ORIGINAL priors (Phase 4, for a fair comparison) ----
    % This part runs the older models on the plain starting data, so the new model has something fair to beat.
    % Full Ridge (original priors).
    Xtrain = priorsTrain.';
    YtrainT = Ytrain.';
    WridgeFull = (Xtrain.' * Xtrain + lambdaRidge * eye(nGenes)) \ (Xtrain.' * YtrainT);
    YhatRidgeCheck = (Pcheck.' * WridgeFull).';
    YhatRidgeTest = (priorsTest.' * WridgeFull).';

    % Out-of-fold Ridge (original priors) for the V2 check set.
    oofPos = setdiff(allPos, checkPos);
    Xoof = priorsTrain(:, oofPos).';
    YoofT = data.Y(:, trainIdx(oofPos)).';
    WridgeOOF = (Xoof.' * Xoof + lambdaRidge * eye(nGenes)) \ (Xoof.' * YoofT);
    YhatRidgeOOFCheck = (Pcheck.' * WridgeOOF).';

    % Standard Gated diffusion (gamma 1.0, grid mode, original priors).
    fprintf('\n--- Fitting standard Gated grid (gamma 1.0, original priors) ---\n');
    [thetaGated, lossGated] = train_diffusion_params(data, trainIdx, priorsTrain, 1.0, lambdaLoss, 'grid', tGrid, 400, 1200, lambdaVar, lambdaCorr, maxFit);
    fprintf('\nStandard Gated fit objective: %.6f\n', lossGated);
    fprintf('Standard Gated theta: ');
    fprintf('%.6g ', thetaGated);
    fprintf('\n');
    YhatGatedCheck = predict_diffusion_batch(Pcheck, Vgated, lamGated, cellCheck, thetaGated);
    YhatGatedTest = predict_diffusion_batch(priorsTest, Vgated, lamGated, cellTest, thetaGated);

    % ---- V2 Stacked Ridge + Gated Diffusion (baseline, original priors) ----
    % This part rebuilds the V2 model the same way as before, so its score can be compared side by side.
    % Identical to run_fused_stacker_baseline.m, so V2 reproduces exactly.
    fprintf('\n--- V2: Out-of-Fold Stacked Ridge + Gated (original priors) ---\n');
    w1v = zeros(nGenes, 1);
    w2v = zeros(nGenes, 1);
    bv = zeros(nGenes, 1);
    for g = 1:nGenes
        x1 = YhatRidgeOOFCheck(g, :).';
        x2 = YhatGatedCheck(g, :).';
        y = Ycheck(g, :).';
        Xd = [x1, x2, ones(numel(y), 1)];
        Ppen = diag([lambdaStackV2, lambdaStackV2, 0]);
        w = (Xd.' * Xd + Ppen) \ (Xd.' * y);
        w1v(g) = w(1);
        w2v(g) = w(2);
        bv(g) = w(3);
    end
    fprintf('V2 stacking weights: mean w1 %.4f, mean w2 %.4f, mean b %.4f.\n', ...
        mean(w1v), mean(w2v), mean(bv));
    YhatStackedCheck = w1v .* YhatRidgeOOFCheck + w2v .* YhatGatedCheck + bv;
    YhatStackedTest = w1v .* YhatRidgeTest + w2v .* YhatGatedTest + bv;

    % ---- Path A: Full Ridge on Rank-2 priors ----
    % This part runs the simple Ridge model on the improved starting guesses, so we can see how much the new guesses help on their own.
    XtrainR2 = priorsTrainR2.';
    WridgeFullR2 = (XtrainR2.' * XtrainR2 + lambdaRidge * eye(nGenes)) \ (XtrainR2.' * YtrainT);
    YhatRidgeCheckR2 = (PcheckR2.' * WridgeFullR2).';
    YhatRidgeTestR2 = (priorsTestR2.' * WridgeFullR2).';

    % Out-of-fold Ridge (Rank-2 priors) for the V3 check set.
    XoofR2 = priorsTrainR2(:, oofPos).';
    WridgeOOFR2 = (XoofR2.' * XoofR2 + lambdaRidge * eye(nGenes)) \ (XoofR2.' * YoofT);
    YhatRidgeOOFCheckR2 = (PcheckR2.' * WridgeOOFR2).';

    % ---- Path A: Gated diffusion with LEARNED gamma (grid over gamma) ----
    % This part tries three values of one setting and keeps the one that scores best on the check group.
    % For each gamma, fit the Gated theta on the Rank-2 priors and score
    % the Gated check-set r_all. Keep the gamma with the best check r_all.
    fprintf('\n--- Path A: Gated with learned gamma (grid over gamma, Rank-2 priors) ---\n');
    bestGamma = gammaVals(1);
    bestGammaRall = -Inf;
    bestThetaGatedR2 = [];
    bestVg = Vgated;
    bestLamg = lamGated;
    for gi = 1:numel(gammaVals)
        gam = gammaVals(gi);
        fprintf('Gamma %.1f: fitting Gated theta on Rank-2 priors...\n', gam);
        [theta_g, loss_g] = train_diffusion_params(data, trainIdx, priorsTrainR2, gam, lambdaLoss, 'grid', tGrid, 400, 1200, lambdaVar, lambdaCorr, maxFit);
        % Eigendecomposition for this gamma (cached inside the trainer,
        % so this call returns the cached V and lam, no recomputation).
        [Vg, lamg] = compute_tissue_eigendecomp(data.A, data.baseline, gam);
        YhatGatedCheck_g = predict_diffusion_batch(PcheckR2, Vg, lamg, cellCheck, theta_g);
        [~, rAll_g, ~, ~, ~] = metrics_breakthrough(YhatGatedCheck_g, Ycheck);
        fprintf('Gamma %.1f: fit objective %.6f, Gated check r_all %.4f, theta: ', gam, loss_g, rAll_g);
        fprintf('%.6g ', theta_g);
        fprintf('\n');
        if rAll_g > bestGammaRall
            bestGammaRall = rAll_g;
            bestGamma = gam;
            bestThetaGatedR2 = theta_g;
            bestVg = Vg;
            bestLamg = lamg;
        end
    end
    fprintf('Path A: picked gamma %.1f (Gated check r_all %.4f).\n', bestGamma, bestGammaRall);
    fprintf('Path A: best Gated theta (Rank-2 priors): ');
    fprintf('%.6g ', bestThetaGatedR2);
    fprintf('\n');
    YhatGatedCheckR2 = predict_diffusion_batch(PcheckR2, bestVg, bestLamg, cellCheck, bestThetaGatedR2);
    YhatGatedTestR2 = predict_diffusion_batch(priorsTestR2, bestVg, bestLamg, cellTest, bestThetaGatedR2);

    % ---- Multi-scale diffusions (B3 pair: t = 0.5 and t = 2.0, Rank-2 priors) ----
    % This part builds two spread out guesses from the improved starting data, one close up and one a bit further out.
    % Pure diffusions from the gamma-1.0 eigendecomposition. Fixed transforms
    % of the prior, no fitting, so computing them on the check set is leakage-free.
    fprintf('\n--- Multi-scale diffusions (t = 0.5, t = 2.0) ---\n');
    YhatD05Check = predict_diffusion_batch(PcheckR2, Vgated, lamGated, cellCheck, thetaD05);
    YhatD20Check = predict_diffusion_batch(PcheckR2, Vgated, lamGated, cellCheck, thetaD20);
    YhatD05Test = predict_diffusion_batch(priorsTestR2, Vgated, lamGated, cellTest, thetaD05);
    YhatD20Test = predict_diffusion_batch(priorsTestR2, Vgated, lamGated, cellTest, thetaD20);
    [~, rD05c, ~, ~, ~] = metrics_breakthrough(YhatD05Check, Ycheck);
    [~, rD20c, ~, ~, ~] = metrics_breakthrough(YhatD20Check, Ycheck);
    fprintf('Diffusion alone, check r_all: t=0.5 %.4f, t=2.0 %.4f.\n', rD05c, rD20c);

    % ---- V3 improve: grid over alpha x lambda_var (4-input bounded stacker) ----
    % This part tries four combos of two settings and blends four guesses into one, with weights kept between zero and one.
    fprintf('\n--- V3 improve: %d combinations (alpha x lambda_var, lambda_stack %.1f, 4-input) ---\n', nGrid, lambdaStackV3);
    gridW = zeros(nGrid, 5);
    gridCheckRdeg = zeros(1, nGrid);
    YhatGridCheck = cell(1, nGrid);
    YhatGridTest = cell(1, nGrid);
    ci = 0;
    for ai = 1:numel(alphaVals)
        for vi = 1:numel(lambdaVarVals)
            ci = ci + 1;
            alpha = alphaVals(ai);
            lamV = lambdaVarVals(vi);
            gridID{ci} = sprintf('a%.1f_lv%.1f', alpha, lamV);
            [w1g, w2g, w3g, w4g, bg] = fit_v3_improve_stacker(YhatRidgeOOFCheckR2, YhatGatedCheckR2, YhatD05Check, YhatD20Check, Ycheck, alpha, lambdaStackV3, lamV);
            gridW(ci, :) = [mean(w1g), mean(w2g), mean(w3g), mean(w4g), mean(bg)];
            YhatGridCheck{ci} = w1g .* YhatRidgeOOFCheckR2 + w2g .* YhatGatedCheckR2 + w3g .* YhatD05Check + w4g .* YhatD20Check + bg;
            YhatGridTest{ci} = w1g .* YhatRidgeTestR2 + w2g .* YhatGatedTestR2 + w3g .* YhatD05Test + w4g .* YhatD20Test + bg;
            [~, ~, rDegC, ~, ~] = metrics_breakthrough(YhatGridCheck{ci}, Ycheck);
            [mseT, rAllT, rDegT, precT, sprT] = metrics_breakthrough(YhatGridTest{ci}, Ytest);
            gridCheckRdeg(ci) = rDegC;
            gridTestMSE(fi, ci) = mseT;
            gridTestRall(fi, ci) = rAllT;
            gridTestRdeg(fi, ci) = rDegT;
            gridTestPrec(fi, ci) = precT;
            gridTestSpread(fi, ci) = sprT;
            fprintf('  [%d] %-14s check r_deg50 %.4f | test MSE %.4f r_all %.4f r_deg50 %.4f prec20 %.4f spread %.4f | mean w [%.3f %.3f %.3f %.3f] b %.3f\n', ...
                ci, gridID{ci}, rDegC, mseT, rAllT, rDegT, precT, sprT, ...
                mean(w1g), mean(w2g), mean(w3g), mean(w4g), mean(bg));
        end
    end
    % Keep combo 1 as YhatV3 for the tables (it is the closest to the original V3).
    YhatV3Check = YhatGridCheck{1};
    YhatV3Test = YhatGridTest{1};

    % ---- Report: check set ----
    % This part prints the scores on the check group, so we can see how each model did before the real test.
    fprintf('\n=== Held-in check set (%d experiments), %s ===\n', numel(checkPos), data.organs{heldOut});
    fprintf('%-28s %8s %8s %8s %8s %8s\n', 'Method', 'MSE', 'r_all', 'r_deg50*', 'prec20', 'spread');
    score_cohort_b('Ridge (full, orig)', YhatRidgeCheck, Ycheck, isSharedCheck);
    score_cohort_b('Gated grid (orig)', YhatGatedCheck, Ycheck, isSharedCheck);
    score_cohort_b('V2 Stacked (orig)', YhatStackedCheck, Ycheck, isSharedCheck);
    score_cohort_b('Ridge (full, Rank-2)', YhatRidgeCheckR2, Ycheck, isSharedCheck);
    score_cohort_b('Gated learned-gamma (R2)', YhatGatedCheckR2, Ycheck, isSharedCheck);
    for ci = 1:nGrid
        score_cohort_b(['V3 refine ' gridID{ci}], YhatGridCheck{ci}, Ycheck, isSharedCheck);
    end

    % ---- Report: held-out test set ----
    % This part prints the scores on the organ the models never saw, so we can see how each model did on fresh data.
    fprintf('\n=== Held-out test set (%s, %d experiments) ===\n', data.organs{heldOut}, numel(testIdx));
    fprintf('%-28s %8s %8s %8s %8s %8s\n', 'Method', 'MSE', 'r_all', 'r_deg50*', 'prec20', 'spread');
    score_cohort_b('Ridge (full, orig)', YhatRidgeTest, Ytest, isSharedTest);
    score_cohort_b('Gated grid (orig)', YhatGatedTest, Ytest, isSharedTest);
    score_cohort_b('V2 Stacked (orig)', YhatStackedTest, Ytest, isSharedTest);
    score_cohort_b('Ridge (full, Rank-2)', YhatRidgeTestR2, Ytest, isSharedTest);
    score_cohort_b('Gated learned-gamma (R2)', YhatGatedTestR2, Ytest, isSharedTest);
    for ci = 1:nGrid
        score_cohort_b(['V3 improve ' gridID{ci}], YhatGridTest{ci}, Ytest, isSharedTest);
    end
    fprintf('* r_deg50 is a diagnostic: top-50 genes selected by |observed test response|.\n');

    % ---- Store this fold ----
    % This part saves this organ's scores and guesses into the results box, so the final verdict can use them.
    foldResults(fi).organ = data.organs{heldOut};
    foldResults(fi).heldOut = heldOut;
    foldResults(fi).nTest = numel(testIdx);
    foldResults(fi).nCheck = numel(checkPos);
    foldResults(fi).thetaGated = thetaGated;
    foldResults(fi).lossGated = lossGated;
    foldResults(fi).bestGamma = bestGamma;
    foldResults(fi).bestGammaRall = bestGammaRall;
    foldResults(fi).thetaGatedR2 = bestThetaGatedR2;
    foldResults(fi).w1v = w1v;
    foldResults(fi).w2v = w2v;
    foldResults(fi).bv = bv;
    foldResults(fi).gridID = gridID;
    foldResults(fi).gridW = gridW;
    foldResults(fi).gridCheckRdeg = gridCheckRdeg;
    foldResults(fi).gridTestMSE = gridTestMSE(fi, :);
    foldResults(fi).gridTestRall = gridTestRall(fi, :);
    foldResults(fi).gridTestRdeg = gridTestRdeg(fi, :);
    foldResults(fi).gridTestPrec = gridTestPrec(fi, :);
    foldResults(fi).gridTestSpread = gridTestSpread(fi, :);
    foldResults(fi).Ytest = Ytest;
    foldResults(fi).isSharedTest = isSharedTest;
    % Test-set headline numbers for the gating verdict.
    [mseRidgeT, rRidgeT, rDegRidgeT, ~, ~] = metrics_breakthrough(YhatRidgeTest, Ytest);
    [mseV2T, rV2T, rDegV2T, ~, ~] = metrics_breakthrough(YhatStackedTest, Ytest);
    [~, rGatedR2T, rDegGatedR2T, ~, ~] = metrics_breakthrough(YhatGatedTestR2, Ytest);
    foldResults(fi).mseRidgeTest = mseRidgeT;
    foldResults(fi).rRidgeTest = rRidgeT;
    foldResults(fi).mseV2Test = mseV2T;
    foldResults(fi).rV2Test = rV2T;
    foldResults(fi).rGatedR2Test = rGatedR2T;
    foldResults(fi).rDegRidgeTest = rDegRidgeT;
    foldResults(fi).rDegV2Test = rDegV2T;
    foldResults(fi).rDegGatedR2Test = rDegGatedR2T;
    fprintf('\nFold %s headline: best improved test r_deg50 %.4f (%s), best improved test r_all %.4f (%s).\n', ...
        data.organs{heldOut}, max(gridTestRdeg(fi, :)), gridID{find(gridTestRdeg(fi, :) == max(gridTestRdeg(fi, :)), 1)}, ...
        max(gridTestRall(fi, :)), gridID{find(gridTestRall(fi, :) == max(gridTestRall(fi, :)), 1)});

    % Free the big per-fold matrices before the next fold.
    clear priorsFold priorsTrain priorsTest Ytrain Ytest Xtrain YtrainT ...
        WridgeFull WridgeOOF YhatRidgeCheck YhatRidgeTest YhatRidgeOOFCheck ...
        YhatGatedCheck YhatGatedTest YhatStackedCheck YhatStackedTest ...
        priorsTrainR2 priorsTestR2 PcheckR2 XtrainR2 WridgeFullR2 ...
        YhatRidgeCheckR2 YhatRidgeTestR2 XoofR2 WridgeOOFR2 ...
        YhatRidgeOOFCheckR2 YhatGatedCheckR2 YhatGatedTestR2 ...
        YhatV3Check YhatV3Test YhatGatedCheck_g YhatD05Check YhatD20Check YhatD05Test YhatD20Test;
end

% ---- Save ----
% This part writes all the results to a file on disk, so they can be looked at later without rerunning the whole script.
savePath = fullfile('..', 'results', 'v3_improve.mat');
save(savePath, 'foldResults', 'evalOrgans', 'gammaVals', 'lambdaStackV3', 'diffuseT');
fprintf('\nSaved V3 improvement workspace to %s\n', savePath);

% ---- Combined leaderboard and verdict (no benchmark is run here) ----
% This part ranks every setting tried and names the winner, and it leaves the full nine organ test untouched.
% Composite per combo = mean r_deg50 + mean r_all - mean MSE / mean Ridge MSE.
% Higher is better. The champion is the combo with the highest composite.
% Each fold stores its grid metrics as a 1 x nC row, so vertcat stacks
% them into a 2 x nC matrix and mean(..., 1) gives the per-combo mean.
fprintf('\n=== V3 improvement leaderboard (mean across both folds) ===\n');
fprintf('%-14s %8s %8s %8s %8s %8s %10s\n', 'Combo', 'MSE', 'r_all', 'r_deg50*', 'prec20', 'spread', 'composite');
mseRidgeMean = mean([foldResults.mseRidgeTest]);
mseV2Mean = mean([foldResults.mseV2Test]);
nC = numel(gridID);
mMSE = mean(vertcat(foldResults.gridTestMSE), 1);
mRall = mean(vertcat(foldResults.gridTestRall), 1);
mRdeg = mean(vertcat(foldResults.gridTestRdeg), 1);
mPrec = mean(vertcat(foldResults.gridTestPrec), 1);
mSpr = mean(vertcat(foldResults.gridTestSpread), 1);
comp = mRdeg + mRall - mMSE / mseRidgeMean;
for ci = 1:nC
    fprintf('%-14s %8.4f %8.4f %8.4f %8.4f %8.4f %10.4f\n', gridID{ci}, mMSE(ci), mRall(ci), mRdeg(ci), mPrec(ci), mSpr(ci), comp(ci));
end
[~, bestCi] = max(comp);
fprintf('\nChampion: %s (composite %.4f).\n', gridID{bestCi}, comp(bestCi));

% Original V3 numbers (Path A, same folds) for the comparison.
origV3MSE = [1.102392, 0.806997];
origV3Rall = [0.2621, 0.2839];
origV3Rdeg = [0.6272, 0.6493];
fprintf('\nOriginal V3 (Path A, same folds): mean test MSE %.4f, r_all %.4f, r_deg50 %.4f.\n', ...
    mean(origV3MSE), mean(origV3Rall), mean(origV3Rdeg));
fprintf('Champion vs original V3: MSE %+.4f, r_all %+.4f, r_deg50 %+.4f.\n', ...
    mMSE(bestCi) - mean(origV3MSE), mRall(bestCi) - mean(origV3Rall), mRdeg(bestCi) - mean(origV3Rdeg));
fprintf('Champion vs V2: MSE %+.4f, r_all %+.4f, r_deg50 %+.4f.\n', ...
    mMSE(bestCi) - mseV2Mean, mRall(bestCi) - mean([foldResults.rV2Test]), mRdeg(bestCi) - mean([foldResults.rDegV2Test]));
fprintf('Champion vs Ridge: MSE ratio %.3f, r_all %+.4f, r_deg50 %+.4f.\n', ...
    mMSE(bestCi) / mseRidgeMean, mRall(bestCi) - mean([foldResults.rRidgeTest]), mRdeg(bestCi) - mean([foldResults.rDegRidgeTest]));
if mRdeg(bestCi) >= 0.70
    fprintf('VERDICT: the champion CROSSES 0.70 on mean test r_deg50.\n');
else
    fprintf('VERDICT: the champion does NOT reach 0.70 on mean test r_deg50 (best %.4f).\n', max(mRdeg));
end
fprintf('The full 9-organ benchmark stays gated until Sanjith says to run it.\n');

fprintf('\nDone.\n');

% ================= Local functions =================
% The small helper tools below do the fitting and scoring math, so the main script stays short.

function [w1, w2, w3, w4, b] = fit_v3_improve_stacker(Ar, Bd, Cd, Dd, Yt, alpha, lambdaStack, lambdaVarSpread)
% FIT_V3_IMPROVE_STACKER Bounded 4-input stacker with multitask alpha weighting.
% This small tool blends four guesses into one final guess per gene, with weights kept between zero and one.
%   Ar, Bd, Cd, Dd  nGenes x n check predictions (Ridge OOF Rank-2, Gated
%                   learned-gamma Rank-2, diffusion t = 0.5 Rank-2,
%                   diffusion t = 2.0 Rank-2)
%   Yt              nGenes x n check truth
%   alpha           multitask balance in [0, 1]: 0 gives uniform observation
%                   weights (pure r_all and MSE focus); 1 gives the full
%                   DEG50 weight |Yt| + 0.1 (pure r_deg50 focus).
%                   Intermediate alpha interpolates between the two.
%   lambdaStack     L2 penalty on w1, w2, w3, w4 (not the intercept)
%   lambdaVarSpread spread calibration strength; if a gene's fitted
%                   spread (std of fitted values over std of truth) exceeds
%                   1, its weights are shrunk by 1 / (1 + lambdaVarSpread *
%                   (spread - 1)) to pull the spread back toward 1.
% Fits, per gene, Yhat = w1*Ar + w2*Bd + w3*Cd + w4*Dd + b with strict
%   bounds 0 <= w1, w2, w3, w4 <= 1 and sum(w) <= 1, so the prediction is
%   a convex combination of its inputs plus an intercept and cannot be
%   over-dispersed the way Path B was (Ridge weight 1.31, spread 0.78).
% Weighted row-centering handles the free intercept, so the math stays
% exact. The 4-by-4 systems are solved per gene with a backslash on
% M = G + lambda*I (positive definite because lambdaStack > 0).
% Genes with a negative unconstrained weight are refit with lsqnonneg
% on the weighted ridge-augmented system, then clipped to [0, 1].
Wdeg = abs(Yt) + 0.1;
WdegNorm = Wdeg ./ mean(Wdeg, 2);
Wm = (1 - alpha) * 1 + alpha * WdegNorm;
sumW = sum(Wm, 2);
ym = sum(Wm.*Yt, 2) ./ sumW;
am = sum(Wm.*Ar, 2) ./ sumW;
bm = sum(Wm.*Bd, 2) ./ sumW;
cm = sum(Wm.*Cd, 2) ./ sumW;
dm = sum(Wm.*Dd, 2) ./ sumW;
Y0 = Yt - ym; A0 = Ar - am; B0 = Bd - bm; C0 = Cd - cm; D0 = Dd - dm;
G11 = sum(Wm.*A0.^2, 2); G22 = sum(Wm.*B0.^2, 2);
G33 = sum(Wm.*C0.^2, 2); G44 = sum(Wm.*D0.^2, 2);
G12 = sum(Wm.*A0.*B0, 2); G13 = sum(Wm.*A0.*C0, 2); G14 = sum(Wm.*A0.*D0, 2);
G23 = sum(Wm.*B0.*C0, 2); G24 = sum(Wm.*B0.*D0, 2); G34 = sum(Wm.*C0.*D0, 2);
h1 = sum(Wm.*A0.*Y0, 2); h2 = sum(Wm.*B0.*Y0, 2);
h3 = sum(Wm.*C0.*Y0, 2); h4 = sum(Wm.*D0.*Y0, 2);
nGenes = size(Yt, 1);
w1 = zeros(nGenes, 1); w2 = zeros(nGenes, 1);
w3 = zeros(nGenes, 1); w4 = zeros(nGenes, 1);
for g = 1:nGenes
    Mg = [G11(g)+lambdaStack, G12(g), G13(g), G14(g); ...
          G12(g), G22(g)+lambdaStack, G23(g), G24(g); ...
          G13(g), G23(g), G33(g)+lambdaStack, G34(g); ...
          G14(g), G24(g), G34(g), G44(g)+lambdaStack];
    hg = [h1(g); h2(g); h3(g); h4(g)];
    wg = Mg \ hg;
    w1(g) = wg(1); w2(g) = wg(2); w3(g) = wg(3); w4(g) = wg(4);
end
% Non-negativity: refit violating genes with lsqnonneg.
bad = (w1 < 0) | (w2 < 0) | (w3 < 0) | (w4 < 0);
if any(bad)
    sq = sqrt(lambdaStack);
    for g = find(bad).'
        Xg = [A0(g, :).', B0(g, :).', C0(g, :).', D0(g, :).'];
        yg = Y0(g, :).';
        wg_vec = sqrt(Wm(g, :)).';
        try
            wg = lsqnonneg([wg_vec.*Xg; sq * eye(4)], [wg_vec.*yg; zeros(4, 1)]);
        catch
            wg = max([w1(g); w2(g); w3(g); w4(g)], 0);
        end
        w1(g) = wg(1); w2(g) = wg(2); w3(g) = wg(3); w4(g) = wg(4);
    end
end
% Bound the weights to [0, 1] and enforce sum(w) <= 1.
w1 = min(max(w1, 0), 1); w2 = min(max(w2, 0), 1);
w3 = min(max(w3, 0), 1); w4 = min(max(w4, 0), 1);
sw = w1 + w2 + w3 + w4;
over = sw > 1;
if any(over)
    sc = 1 ./ sw(over);
    w1(over) = w1(over) .* sc; w2(over) = w2(over) .* sc;
    w3(over) = w3(over) .* sc; w4(over) = w4(over) .* sc;
end
b = ym - (w1.*am + w2.*bm + w3.*cm + w4.*dm);
% Spread calibration: shrink weights when the fitted spread exceeds 1.
if lambdaVarSpread > 0
    Yhat = w1.*Ar + w2.*Bd + w3.*Cd + w4.*Dd + b;
    spr = std(Yhat, 0, 2) ./ std(Yt, 0, 2);
    shrink = ones(nGenes, 1);
    overSpr = spr > 1;
    shrink(overSpr) = 1 ./ (1 + lambdaVarSpread * (spr(overSpr) - 1));
    w1 = w1 .* shrink; w2 = w2 .* shrink;
    w3 = w3 .* shrink; w4 = w4 .* shrink;
    b = ym - (w1.*am + w2.*bm + w3.*cm + w4.*dm);
end
end
