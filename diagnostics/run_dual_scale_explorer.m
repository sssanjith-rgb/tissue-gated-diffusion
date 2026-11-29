% This file tests a model that mixes two views of the gene network, one close up and one far away.
% It matters because the two views together might catch patterns that one view alone would miss.
%
% run_dual_scale_explorer.m
% Phase 5 Path B: Multi-Scale Spectral Ensemble. Randomized 2-organ validation.
%
% Goal: push test r_deg50 past 0.70 by stacking two spectral diffusion
% scales alongside Full Ridge, with the fit weighted toward the
% top-50 differentially expressed genes.
%
% (1) Dual-scale spectral diffusion. Two separate diffusion features
%   are built from the same tissue-gated STRING eigendecomposition
%   (gamma 1.0) but at two distinct heat-kernel times: t = 0.5 for
%   local receptor signaling and t = 4.0 for global pathway cascades.
%   Each is a pure diffusion, Y_diff_t = V*(exp(-t*lam).*(V'*prior)),
%   with no alpha or beta scaling, so the stacker itself learns how
%   much local versus global diffusion each gene needs. This differs
%   from the Gated model, which blends t = 0.5, 1.5 and 4.0 into one
%   prediction with a single shared alpha vector; here the two scales
%   stay separate inputs.
%
% (2) Multi-scale feature stacking. The stacker combines Full Ridge,
%   Y_diff_t1 (t = 0.5) and Y_diff_t2 (t = 4.0), all computed from the
%   Rank-2 diffused priors, into a non-negative per-gene ridge:
%   Yhat = w1*Y_ridge + w2*Y_diff_t1 + w3*Y_diff_t2 + b_g, with
%   w1, w2, w3 >= 0 and lambda_stack = 10.0. The Rank-2 prior is the
%   input prior for every feature (not a fourth stacker input), so
%   unseen drugs get non-zero predictions from all three features.
%
% (3) DEG50 optimization focus. The stacker fit weights each training
%   observation by |true response| + 0.1, so genes with large true
%   responses, the ones that drive r_deg50, count more in the fit.
%   r_deg50 is also the primary reported metric and the A/B verdict
%   criterion. The weighted fit uses weighted row-centering for the
%   free intercept, so the math stays exact.
%
% The baselines (Full Ridge, Gated, V2) are computed on the ORIGINAL
% priors exactly as in Phase 4, on the same two folds, so the
% comparison is apples-to-apples. Path B is the Rank-2 model.
%
% This script runs on the EXACT same fold as Path A: it loads the
% two held-out organs from ../results/phase5_evalOrgans.mat, which
% Path A saved. If that file does not exist, it draws a fresh fold
% with rng('shuffle') and saves it, so it still runs standalone.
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
% Run from the scripts folder. Saves ../results/path_b_multiscale.mat.

clear; clc;
% This line wipes the workspace clean, so old numbers cannot mix into this run.

dataDir = '../data_real';
data = load_and_validate_data(dataDir);
% This line loads the real drug response data, so the script has something to work on.
nGenes = data.nGenes;

% ---- 2-organ selection: reuse Path A's fold if it exists ----
% This part loads the same two held out organs that Path A used, so the two paths are tested on the same data.
organsFile = fullfile('..', 'results', 'phase5_evalOrgans.mat');
if exist(organsFile, 'file')
    S = load(organsFile, 'evalOrgans');
    evalOrgans = S.evalOrgans;
    fprintf('\n=== Phase 5 Path B (Multi-Scale Ensemble): same fold as Path A ===\n');
    fprintf('Loaded the fold from ../results/phase5_evalOrgans.mat.\n');
else
    rng('shuffle');
    evalOrgans = randperm(numel(data.organs), 2);
    save(organsFile, 'evalOrgans');
    fprintf('\n=== Phase 5 Path B (Multi-Scale Ensemble): randomized 2-organ validation ===\n');
    fprintf('No saved fold found, so a fresh fold was drawn and saved.\n');
end
fprintf('Held-out organs: %s (index %d) and %s (index %d).\n', ...
    data.organs{evalOrgans(1)}, evalOrgans(1), ...
    data.organs{evalOrgans(2)}, evalOrgans(2));
fprintf('Target: test r_deg50 over 0.70, with r_all as a secondary metric.\n');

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
lambdaStackB = 10.0;
diffuseT = 1.0;
% Pure-diffusion thetas: [gamma, t1, t2, t3, alpha1, alpha2, alpha3, beta].
% t1 isolates the t = 0.5 kernel, t2 isolates the t = 4.0 kernel.
thetaDiffT1 = [1, 0.5, 1.5, 4.0, 1, 0, 0, 0];
thetaDiffT2 = [1, 0.5, 1.5, 4.0, 0, 0, 1, 0];

% ---- Per-fold results store ----
% This part makes an empty box to hold the scores from each organ, so nothing is lost as the loop runs.
foldResults = struct();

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

    % ---- Path B: Full Ridge on Rank-2 priors ----
    % This part runs the simple Ridge model on the improved starting guesses, so we can see how much the new guesses help on their own.
    XtrainR2 = priorsTrainR2.';
    WridgeFullR2 = (XtrainR2.' * XtrainR2 + lambdaRidge * eye(nGenes)) \ (XtrainR2.' * YtrainT);
    YhatRidgeCheckR2 = (PcheckR2.' * WridgeFullR2).';
    YhatRidgeTestR2 = (priorsTestR2.' * WridgeFullR2).';

    % Out-of-fold Ridge (Rank-2 priors) for the Path B check set.
    XoofR2 = priorsTrainR2(:, oofPos).';
    WridgeOOFR2 = (XoofR2.' * XoofR2 + lambdaRidge * eye(nGenes)) \ (XoofR2.' * YoofT);
    YhatRidgeOOFCheckR2 = (PcheckR2.' * WridgeOOFR2).';

    % ---- Path B: dual-scale spectral diffusion (Rank-2 priors) ----
    % This part builds two spread out guesses, one close up and one far away, from the improved starting data.
    % Pure diffusions at t = 0.5 (local) and t = 4.0 (global). These are
    % fixed transforms of the prior, no fitting, so computing them on
    % the check set is leakage-free.
    fprintf('\n--- Path B: dual-scale diffusion (t = 0.5 local, t = 4.0 global) ---\n');
    YhatDiffT1CheckR2 = predict_diffusion_batch(PcheckR2, Vgated, lamGated, cellCheck, thetaDiffT1);
    YhatDiffT2CheckR2 = predict_diffusion_batch(PcheckR2, Vgated, lamGated, cellCheck, thetaDiffT2);
    YhatDiffT1TestR2 = predict_diffusion_batch(priorsTestR2, Vgated, lamGated, cellTest, thetaDiffT1);
    YhatDiffT2TestR2 = predict_diffusion_batch(priorsTestR2, Vgated, lamGated, cellTest, thetaDiffT2);
    [~, rT1c, ~, ~, ~] = metrics_breakthrough(YhatDiffT1CheckR2, Ycheck);
    [~, rT2c, ~, ~, ~] = metrics_breakthrough(YhatDiffT2CheckR2, Ycheck);
    fprintf('Diffusion t = 0.5 alone, check r_all %.4f. Diffusion t = 4.0 alone, check r_all %.4f.\n', rT1c, rT2c);

    % ---- Path B: multi-scale stacker (3-input, |Y|-weighted, lambda_stack 10.0) ----
    % This part blends the Ridge guess and the two spread out guesses into one final guess, giving more weight to genes with big true changes.
    fprintf('\n--- Path B: multi-scale stacker (non-negative, |Y|-weighted, lambda_stack %.1f) ---\n', lambdaStackB);
    [w1b, w2b, w3b, bb] = fit_pathb_stacker(YhatRidgeOOFCheckR2, YhatDiffT1CheckR2, YhatDiffT2CheckR2, Ycheck, lambdaStackB);
    fprintf('Path B stacking weights: mean w1 (Ridge) %.4f, mean w2 (t=0.5) %.4f, mean w3 (t=4.0) %.4f, mean b %.4f.\n', ...
        mean(w1b), mean(w2b), mean(w3b), mean(bb));
    fprintf('Path B stacking weights: fraction w1 == 0: %.3f, w2 == 0: %.3f, w3 == 0: %.3f.\n', ...
        mean(w1b == 0), mean(w2b == 0), mean(w3b == 0));
    YhatPathBCheck = w1b .* YhatRidgeOOFCheckR2 + w2b .* YhatDiffT1CheckR2 + w3b .* YhatDiffT2CheckR2 + bb;
    YhatPathBTest = w1b .* YhatRidgeTestR2 + w2b .* YhatDiffT1TestR2 + w3b .* YhatDiffT2TestR2 + bb;

    % ---- Report: check set ----
    % This part prints the scores on the check group, so we can see how each model did before the real test.
    fprintf('\n=== Held-in check set (%d experiments), %s ===\n', numel(checkPos), data.organs{heldOut});
    fprintf('%-28s %8s %8s %8s %8s %8s\n', 'Method', 'MSE', 'r_all', 'r_deg50*', 'prec20', 'spread');
    score_cohort_b('Ridge (full, orig)', YhatRidgeCheck, Ycheck, isSharedCheck);
    score_cohort_b('Gated grid (orig)', YhatGatedCheck, Ycheck, isSharedCheck);
    score_cohort_b('V2 Stacked (orig)', YhatStackedCheck, Ycheck, isSharedCheck);
    score_cohort_b('Ridge (full, Rank-2)', YhatRidgeCheckR2, Ycheck, isSharedCheck);
    score_cohort_b('Diff t=0.5 (Rank-2)', YhatDiffT1CheckR2, Ycheck, isSharedCheck);
    score_cohort_b('Diff t=4.0 (Rank-2)', YhatDiffT2CheckR2, Ycheck, isSharedCheck);
    score_cohort_b('Path B Multi-Scale (R2)', YhatPathBCheck, Ycheck, isSharedCheck);

    % ---- Report: held-out test set ----
    % This part prints the scores on the organ the models never saw, so we can see how each model did on fresh data.
    fprintf('\n=== Held-out test set (%s, %d experiments) ===\n', data.organs{heldOut}, numel(testIdx));
    fprintf('%-28s %8s %8s %8s %8s %8s\n', 'Method', 'MSE', 'r_all', 'r_deg50*', 'prec20', 'spread');
    score_cohort_b('Ridge (full, orig)', YhatRidgeTest, Ytest, isSharedTest);
    score_cohort_b('Gated grid (orig)', YhatGatedTest, Ytest, isSharedTest);
    score_cohort_b('V2 Stacked (orig)', YhatStackedTest, Ytest, isSharedTest);
    score_cohort_b('Ridge (full, Rank-2)', YhatRidgeTestR2, Ytest, isSharedTest);
    score_cohort_b('Diff t=0.5 (Rank-2)', YhatDiffT1TestR2, Ytest, isSharedTest);
    score_cohort_b('Diff t=4.0 (Rank-2)', YhatDiffT2TestR2, Ytest, isSharedTest);
    score_cohort_b('Path B Multi-Scale (R2)', YhatPathBTest, Ytest, isSharedTest);
    fprintf('* r_deg50 is a diagnostic: top-50 genes selected by |observed test response|.\n');

    % ---- Store this fold ----
    % This part saves this organ's scores and guesses into the results box, so the final verdict can use them.
    foldResults(fi).organ = data.organs{heldOut};
    foldResults(fi).heldOut = heldOut;
    foldResults(fi).nTest = numel(testIdx);
    foldResults(fi).nCheck = numel(checkPos);
    foldResults(fi).thetaGated = thetaGated;
    foldResults(fi).lossGated = lossGated;
    foldResults(fi).w1v = w1v;
    foldResults(fi).w2v = w2v;
    foldResults(fi).bv = bv;
    foldResults(fi).w1b = w1b;
    foldResults(fi).w2b = w2b;
    foldResults(fi).w3b = w3b;
    foldResults(fi).bb = bb;
    foldResults(fi).YhatPathBTest = YhatPathBTest;
    foldResults(fi).Ytest = Ytest;
    foldResults(fi).isSharedTest = isSharedTest;
    % Test-set headline numbers for the gating verdict.
    [~, rRidgeT, rDegRidgeT, ~, ~] = metrics_breakthrough(YhatRidgeTest, Ytest);
    [~, rV2T, rDegV2T, ~, ~] = metrics_breakthrough(YhatStackedTest, Ytest);
    [~, rT1T, rDegT1T, ~, ~] = metrics_breakthrough(YhatDiffT1TestR2, Ytest);
    [~, rT2T, rDegT2T, ~, ~] = metrics_breakthrough(YhatDiffT2TestR2, Ytest);
    [~, rPathBT, rDegPathBT, ~, ~] = metrics_breakthrough(YhatPathBTest, Ytest);
    foldResults(fi).rRidgeTest = rRidgeT;
    foldResults(fi).rV2Test = rV2T;
    foldResults(fi).rT1Test = rT1T;
    foldResults(fi).rT2Test = rT2T;
    foldResults(fi).rPathBTest = rPathBT;
    foldResults(fi).rDegRidgeTest = rDegRidgeT;
    foldResults(fi).rDegV2Test = rDegV2T;
    foldResults(fi).rDegT1Test = rDegT1T;
    foldResults(fi).rDegT2Test = rDegT2T;
    foldResults(fi).rDegPathBTest = rDegPathBT;
    fprintf('\nFold %s headline: test r_all Ridge %.4f, V2 %.4f, Diff t=0.5 %.4f, Diff t=4.0 %.4f, Path B %.4f.\n', ...
        data.organs{heldOut}, rRidgeT, rV2T, rT1T, rT2T, rPathBT);
    fprintf('Fold %s headline: test r_deg50* Ridge %.4f, V2 %.4f, Diff t=0.5 %.4f, Diff t=4.0 %.4f, Path B %.4f.\n', ...
        data.organs{heldOut}, rDegRidgeT, rDegV2T, rDegT1T, rDegT2T, rDegPathBT);

    % Free the big per-fold matrices before the next fold.
    clear priorsFold priorsTrain priorsTest Ytrain Ytest Xtrain YtrainT ...
        WridgeFull WridgeOOF YhatRidgeCheck YhatRidgeTest YhatRidgeOOFCheck ...
        YhatGatedCheck YhatGatedTest YhatStackedCheck YhatStackedTest ...
        priorsTrainR2 priorsTestR2 PcheckR2 XtrainR2 WridgeFullR2 ...
        YhatRidgeCheckR2 YhatRidgeTestR2 XoofR2 WridgeOOFR2 ...
        YhatRidgeOOFCheckR2 YhatDiffT1CheckR2 YhatDiffT2CheckR2 ...
        YhatDiffT1TestR2 YhatDiffT2TestR2 YhatPathBCheck YhatPathBTest;
end

% ---- Save ----
% This part writes all the results to a file on disk, so they can be looked at later without rerunning the whole script.
savePath = fullfile('..', 'results', 'path_b_multiscale.mat');
save(savePath, 'foldResults', 'evalOrgans', 'lambdaStackB', 'diffuseT', ...
    'thetaDiffT1', 'thetaDiffT2');
fprintf('\nSaved Path B workspace to %s\n', savePath);

% ---- Gating verdict (no benchmark is run here) ----
% This part prints the final call on whether the new model beat the older ones, and it leaves the full nine organ test untouched.
fprintf('\n=== Gating verdict: Path B (Multi-Scale) ===\n');
for fi = 1:2
    fr = foldResults(fi);
    fprintf('%s: Path B test r_deg50* %.4f vs Ridge %.4f (gap %+.4f) and vs V2 %.4f (gap %+.4f).\n', ...
        fr.organ, fr.rDegPathBTest, fr.rDegRidgeTest, fr.rDegPathBTest - fr.rDegRidgeTest, ...
        fr.rDegV2Test, fr.rDegPathBTest - fr.rDegV2Test);
    fprintf('%s: Path B test r_all %.4f vs Ridge %.4f (gap %+.4f) and vs V2 %.4f (gap %+.4f).\n', ...
        fr.organ, fr.rPathBTest, fr.rRidgeTest, fr.rPathBTest - fr.rRidgeTest, ...
        fr.rV2Test, fr.rPathBTest - fr.rV2Test);
    fprintf('%s: Diff t=0.5 test r_deg50* %.4f, Diff t=4.0 test r_deg50* %.4f.\n', ...
        fr.organ, fr.rDegT1Test, fr.rDegT2Test);
end
beatsRidgeDeg = all([foldResults.rDegPathBTest] > [foldResults.rDegRidgeTest]);
beatsV2Deg = all([foldResults.rDegPathBTest] > [foldResults.rDegV2Test]);
beatsRidgeAll = all([foldResults.rPathBTest] > [foldResults.rRidgeTest]);
beatsV2All = all([foldResults.rPathBTest] > [foldResults.rV2Test]);
if beatsRidgeDeg && beatsV2Deg
    fprintf('VERDICT: Path B beats Full Ridge AND V2 on BOTH randomized folds (test r_deg50).\n');
elseif beatsRidgeDeg
    fprintf('VERDICT: Path B beats Full Ridge on both folds (test r_deg50) but not V2 on both.\n');
else
    fprintf('VERDICT: Path B does NOT beat Full Ridge on both randomized folds (test r_deg50).\n');
end
if beatsRidgeAll && beatsV2All
    fprintf('VERDICT (r_all): Path B beats Full Ridge AND V2 on BOTH folds (test r_all).\n');
end
fprintf('The full 9-organ benchmark stays gated until Sanjith says to run it.\n');

fprintf('\nDone.\n');

% ================= Local functions =================
% The small helper tools below do the fitting and scoring math, so the main script stays short.

function [w1, w2, w3, b] = fit_pathb_stacker(Ar, Bd, Cd, Yt, lambdaStack)
% FIT_PATHB_STACKER Non-negative 3-input stacker with DEG50 weighting (Path B).
% This small tool blends the Ridge guess and the two spread out guesses into one final guess per gene.
%   Ar, Bd, Cd  nGenes x n check predictions (Ridge OOF Rank-2,
%               diffusion t=0.5 Rank-2, diffusion t=4.0 Rank-2)
%   Yt          nGenes x n check truth
%   lambdaStack L2 penalty on w1, w2, w3 (not the intercept)
% Fits, per gene, Yhat = w1*Ar + w2*Bd + w3*Cd + b with w1, w2, w3 >= 0.
% DEG50 focus: each training observation is weighted by |Yt| + 0.1,
% so genes with large true responses, the ones that drive r_deg50,
% count more in the fit. Weighted row-centering handles the free
% intercept, so the math stays exact. The 3-by-3 systems are solved
% with a closed-form inverse (det > 0 always because lambdaStack > 0
% makes M positive definite). Genes with a negative unconstrained
% weight are refit with lsqnonneg on the weighted ridge-augmented
% system (clip fallback).
Wm = abs(Yt) + 0.1;
sumW = sum(Wm, 2);
ym = sum(Wm.*Yt, 2) ./ sumW;
am = sum(Wm.*Ar, 2) ./ sumW;
bm = sum(Wm.*Bd, 2) ./ sumW;
cm = sum(Wm.*Cd, 2) ./ sumW;
Y0 = Yt - ym; A0 = Ar - am; B0 = Bd - bm; C0 = Cd - cm;
G11 = sum(Wm.*A0.^2, 2); G22 = sum(Wm.*B0.^2, 2); G33 = sum(Wm.*C0.^2, 2);
G12 = sum(Wm.*A0.*B0, 2); G13 = sum(Wm.*A0.*C0, 2); G23 = sum(Wm.*B0.*C0, 2);
h1 = sum(Wm.*A0.*Y0, 2); h2 = sum(Wm.*B0.*Y0, 2); h3 = sum(Wm.*C0.*Y0, 2);
% M = G + lambda*I, with a = M11, b = M12, c = M13, d = M22, e = M23, f = M33.
a = G11 + lambdaStack; d = G22 + lambdaStack; f = G33 + lambdaStack;
bb = G12; cc = G13; ee = G23;
detM = a.*(d.*f - ee.*ee) - bb.*(bb.*f - cc.*ee) + cc.*(bb.*ee - d.*cc);
C11 = d.*f - ee.*ee; C12 = cc.*ee - bb.*f; C13 = bb.*ee - d.*cc;
C22 = a.*f - cc.*cc; C23 = bb.*cc - a.*ee; C33 = a.*d - bb.*bb;
w1 = (C11.*h1 + C12.*h2 + C13.*h3) ./ detM;
w2 = (C12.*h1 + C22.*h2 + C23.*h3) ./ detM;
w3 = (C13.*h1 + C23.*h2 + C33.*h3) ./ detM;
% Non-negativity: refit violating genes with lsqnonneg.
bad = (w1 < 0) | (w2 < 0) | (w3 < 0);
if any(bad)
    sq = sqrt(lambdaStack);
    for g = find(bad).'
        Xg = [A0(g, :).', B0(g, :).', C0(g, :).'];
        yg = Y0(g, :).';
        wg_vec = sqrt(Wm(g, :)).';
        try
            wg = lsqnonneg([wg_vec.*Xg; sq * eye(3)], [wg_vec.*yg; zeros(3, 1)]);
        catch
            wg = max([w1(g); w2(g); w3(g)], 0);
        end
        w1(g) = wg(1); w2(g) = wg(2); w3(g) = wg(3);
    end
end
b = ym - (w1.*am + w2.*bm + w3.*cm);
end
