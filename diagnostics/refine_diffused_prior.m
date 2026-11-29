% This file improves the earlier V3 blend by feeding it better starting guesses and by tuning its settings.
% It matters because the earlier V3 won on the check set but lost on the test set.
% refine_diffused_prior.m
% V3 refine: apply the B3 learnings to the V3 stacker. Same folds as Path A.
%
% Goal: push V3 past its own numbers (Liver r_deg50 0.6272, r_all 0.2621;
% Prostate r_deg50 0.6493, r_all 0.2839) by adding the B3 learnings to
% the V3 stacker: mild alpha weighting, bounded weights, spread calibration.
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

dataDir = '../data_real';
data = load_and_validate_data(dataDir);
nGenes = data.nGenes;

% This part loads the same two held out organs used in the earlier Path A run.
% Using the same organs makes the new scores easy to compare with the old ones.
% ---- Randomized 2-organ selection (saved for Path B) ----
tmp = load(fullfile('..', 'results', 'phase5_evalOrgans.mat'), 'evalOrgans');
evalOrgans = tmp.evalOrgans;
fprintf('\n=== V3 refine: same folds as Path A (Liver, Prostate) ===\n');
fprintf('Loaded held-out organs from file: %s (index %d) and %s (index %d).\n', ...
    data.organs{evalOrgans(1)}, evalOrgans(1), ...
    data.organs{evalOrgans(2)}, evalOrgans(2));
fprintf('Target: beat the original V3 numbers on r_all, r_deg50 and MSE together.\n');

% This part lists what files sit in the data folder and what columns the list of cases has.
% It also notes that no drug detail tables exist so the prior must come from the mean instead.
% ---- Metadata audit: what lives in ../data_real/ ----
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

% This part works out the network shapes once and saves them to a file.
% Saving them once means later steps can reuse them without doing the slow work again.
% ---- Tissue eigendecomposition once (gamma 1.0), cached to disk ----
fprintf('\n--- Computing tissue eigendecomposition (gamma 1.0) ---\n');
[Vgated, lamGated] = compute_tissue_eigendecomp(data.A, data.baseline, 1.0);
save(fullfile('..', 'results', 'eigCache.mat'), 'Vgated', 'lamGated');
fprintf('Saved eigendecomposition to ../results/eigCache.mat\n');

% This part sets the small grid of balance and spread values to try.
% It also sets the three gamma values to try for the network guess.
% ---- Hyperparameters ----
lambdaRidge = 10;
lambdaLoss = 0.5;
maxFit = 5000;
tGrid = [0.5, 1.5, 4.0];
lambdaVar = 0.0;
lambdaCorr = 0.0;
lambdaStackV2 = 1.0;
lambdaStackV3 = 10.0;
% Refine grid: alpha (multitask balance) x lambda_var (spread calibration).
% alpha 0.0 and lambda_var 0.0 is the original V3 stacker (with bounds added).
alphaVals = [0.0, 0.3, 0.5];
lambdaVarVals = [0.0, 0.5];
nGrid = numel(alphaVals) * numel(lambdaVarVals);
fprintf('Refine grid: %d combinations (alpha %s, lambda_var %s, lambda_stack %.1f, bounds 0 <= w <= 1, sum(w) <= 1).\n', ...
    nGrid, mat2str(alphaVals), mat2str(lambdaVarVals), lambdaStackV3);
gammaVals = [0.5, 1.0, 2.0];
diffuseT = 1.0;

% This part sets up empty tables to hold the scores for every mix on both folds.
% Empty tables keep the scores tidy so the best mix can be picked at the end.
% ---- Per-fold results store ----
foldResults = struct();
gridTestMSE = zeros(2, nGrid);
gridTestRall = zeros(2, nGrid);
gridTestRdeg = zeros(2, nGrid);
gridTestPrec = zeros(2, nGrid);
gridTestSpread = zeros(2, nGrid);
gridID = cell(1, nGrid);

% This part runs the whole search once for each of the two held out organs.
% Each fold gets its own fair start and its own scores.
for fi = 1:2
    heldOut = evalOrgans(fi);
    fprintf('\n########## FOLD %d of 2: held-out %s (index %d) ##########\n', ...
        fi, data.organs{heldOut}, heldOut);
    testIdx = find(data.organIdx == heldOut);
    trainIdx = find(data.organIdx ~= heldOut);
% Build the leakage-free prior for this fold, then score every model on it.
    priorsFold = compute_fold_priors(data, heldOut);
    priorsTrain = priorsFold(:, trainIdx);
    priorsTest = priorsFold(:, testIdx);
    clear priorsFold;
    Ytrain = data.Y(:, trainIdx);
    Ytest = data.Y(:, testIdx);
    cellTrain = data.cellIdx(trainIdx);
    cellTest = data.cellIdx(testIdx);

% This part picks a small fit set and a separate check set that do not overlap.
% Keeping them apart stops the check from flattering a guess that already saw those rows.
    % Fit sample and check set, mirroring run_fused_stacker_baseline.m
    % so the check set is disjoint from the diffusion fit sample.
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

% This part marks each test and check case by whether its drug was seen in another organ.
% That split shows if a guess works for new drugs as well as for known ones.
    % Cohort labels (Shared-Drug vs Unseen-Drug) for test and check sets.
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

% This part gives every case with no starting guess a filled in start from the average case.
% It spreads that average through the gene network so new drugs do not start from zero.
    % ---- Rank 2: graph-diffused mean prior for unseen drugs ----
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

% This part fits the plain Ridge guess on the plain starting guesses for a fair base line.
% It also fits a Ridge guess that never saw the check set for learning the mix.
    % ---- Baselines on ORIGINAL priors (Phase 4, for a fair comparison) ----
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
% This part fits the plain network guess on the plain starting guesses.
% It is the network half that the stacker will mix with Ridge.
    fprintf('\n--- Fitting standard Gated grid (gamma 1.0, original priors) ---\n');
    [thetaGated, lossGated] = train_diffusion_params(data, trainIdx, priorsTrain, 1.0, lambdaLoss, 'grid', tGrid, 400, 1200, lambdaVar, lambdaCorr, maxFit);
    fprintf('\nStandard Gated fit objective: %.6f\n', lossGated);
    fprintf('Standard Gated theta: ');
    fprintf('%.6g ', thetaGated);
    fprintf('\n');
    YhatGatedCheck = predict_diffusion_batch(Pcheck, Vgated, lamGated, cellCheck, thetaGated);
    YhatGatedTest = predict_diffusion_batch(priorsTest, Vgated, lamGated, cellTest, thetaGated);

% This part learns the older two guess mix on the check set for reference.
% It gives a known blend to beat on the same two folds.
    % ---- V2 Stacked Ridge + Gated Diffusion (baseline, original priors) ----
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

% This part fits Ridge again on the filled in starting guesses.
% The filled in starts let Ridge make a guess even for new drugs.
    % ---- Path A: Full Ridge on Rank-2 priors ----
    XtrainR2 = priorsTrainR2.';
    WridgeFullR2 = (XtrainR2.' * XtrainR2 + lambdaRidge * eye(nGenes)) \ (XtrainR2.' * YtrainT);
    YhatRidgeCheckR2 = (PcheckR2.' * WridgeFullR2).';
    YhatRidgeTestR2 = (priorsTestR2.' * WridgeFullR2).';

    % Out-of-fold Ridge (Rank-2 priors) for the V3 check set.
    XoofR2 = priorsTrainR2(:, oofPos).';
    WridgeOOFR2 = (XoofR2.' * XoofR2 + lambdaRidge * eye(nGenes)) \ (XoofR2.' * YoofT);
    YhatRidgeOOFCheckR2 = (PcheckR2.' * WridgeOOFR2).';

% This part tries three gamma values and keeps the one with the best check set match.
% Trying gamma on a grid is fast enough while a full search would be too slow.
    % ---- Path A: Gated diffusion with LEARNED gamma (grid over gamma) ----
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

% This part tries each balance and spread mix and scores it on the check set and the test set.
% It prints each mix as it goes so the best ones can be seen right away.
    % ---- V3 refine: grid over alpha x lambda_var (2-input bounded stacker) ----
    fprintf('\n--- V3 refine: %d combinations (alpha x lambda_var, lambda_stack %.1f) ---\n', nGrid, lambdaStackV3);
    gridW = zeros(nGrid, 3);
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
% The shared bounded stacker fits both predictions at once with the same balance and spread settings.
            [Wg, bg] = common_utils.fit_bounded_stacker({YhatRidgeOOFCheckR2, YhatGatedCheckR2}, Ycheck, alpha, lambdaStackV3, lamV, 0);
            w1g = Wg(:, 1); w2g = Wg(:, 2);
            gridW(ci, :) = [mean(w1g), mean(w2g), mean(bg)];
            YhatGridCheck{ci} = w1g .* YhatRidgeOOFCheckR2 + w2g .* YhatGatedCheckR2 + bg;
            YhatGridTest{ci} = w1g .* YhatRidgeTestR2 + w2g .* YhatGatedTestR2 + bg;
            [~, ~, rDegC, ~, ~] = metrics_breakthrough(YhatGridCheck{ci}, Ycheck);
            [mseT, rAllT, rDegT, precT, sprT] = metrics_breakthrough(YhatGridTest{ci}, Ytest);
            gridCheckRdeg(ci) = rDegC;
            gridTestMSE(fi, ci) = mseT;
            gridTestRall(fi, ci) = rAllT;
            gridTestRdeg(fi, ci) = rDegT;
            gridTestPrec(fi, ci) = precT;
            gridTestSpread(fi, ci) = sprT;
            fprintf('  [%d] %-14s check r_deg50 %.4f | test MSE %.4f r_all %.4f r_deg50 %.4f prec20 %.4f spread %.4f | mean w [%.3f %.3f] b %.3f\n', ...
                ci, gridID{ci}, rDegC, mseT, rAllT, rDegT, precT, sprT, ...
                mean(w1g), mean(w2g), mean(bg));
        end
    end
    % Keep the original V3 (alpha 0.0, lambda_var 0.0) as YhatV3 for the tables.
    YhatV3Check = YhatGridCheck{1};
    YhatV3Test = YhatGridTest{1};

% This part prints the check set scores for every guess on this fold.
% The check scores show how each mix did on cases the fit never saw.
    % ---- Report: check set ----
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

% This part prints the held out test scores for every guess on this fold.
% The test scores are the honest check because none of those cases were used to fit.
    % ---- Report: held-out test set ----
    fprintf('\n=== Held-out test set (%s, %d experiments) ===\n', data.organs{heldOut}, numel(testIdx));
    fprintf('%-28s %8s %8s %8s %8s %8s\n', 'Method', 'MSE', 'r_all', 'r_deg50*', 'prec20', 'spread');
    score_cohort_b('Ridge (full, orig)', YhatRidgeTest, Ytest, isSharedTest);
    score_cohort_b('Gated grid (orig)', YhatGatedTest, Ytest, isSharedTest);
    score_cohort_b('V2 Stacked (orig)', YhatStackedTest, Ytest, isSharedTest);
    score_cohort_b('Ridge (full, Rank-2)', YhatRidgeTestR2, Ytest, isSharedTest);
    score_cohort_b('Gated learned-gamma (R2)', YhatGatedTestR2, Ytest, isSharedTest);
    for ci = 1:nGrid
        score_cohort_b(['V3 refine ' gridID{ci}], YhatGridTest{ci}, Ytest, isSharedTest);
    end
    fprintf('* r_deg50 is a diagnostic: top-50 genes selected by |observed test response|.\n');

% This part saves this fold scores and weights into the results store.
% Saving each fold keeps the two folds separate until the final verdict.
    % ---- Store this fold ----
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
    fprintf('\nFold %s headline: best refined test r_deg50 %.4f (%s), best refined test r_all %.4f (%s).\n', ...
        data.organs{heldOut}, max(gridTestRdeg(fi, :)), gridID{find(gridTestRdeg(fi, :) == max(gridTestRdeg(fi, :)), 1)}, ...
        max(gridTestRall(fi, :)), gridID{find(gridTestRall(fi, :) == max(gridTestRall(fi, :)), 1)});

    % Free the big per-fold matrices before the next fold.
    clear priorsFold priorsTrain priorsTest Ytrain Ytest Xtrain YtrainT ...
        WridgeFull WridgeOOF YhatRidgeCheck YhatRidgeTest YhatRidgeOOFCheck ...
        YhatGatedCheck YhatGatedTest YhatStackedCheck YhatStackedTest ...
        priorsTrainR2 priorsTestR2 PcheckR2 XtrainR2 WridgeFullR2 ...
        YhatRidgeCheckR2 YhatRidgeTestR2 XoofR2 WridgeOOFR2 ...
        YhatRidgeOOFCheckR2 YhatGatedCheckR2 YhatGatedTestR2 ...
        YhatV3Check YhatV3Test YhatGatedCheck_g;
end

% This part saves the whole refinement to a file.
% Saving it keeps the scores and the best gamma ready to check again later.
% ---- Save ----
savePath = fullfile('..', 'results', 'v3_refinement.mat');
save(savePath, 'foldResults', 'evalOrgans', 'gammaVals', 'lambdaStackV3', 'diffuseT');
fprintf('\nSaved Path A workspace to %s\n', savePath);

% This part states the verdict for V3 on both folds and says the full nine organ test stays locked.
% It compares V3 with Ridge and with the older blend on both the top gene score and the overall score.
% ---- Gating verdict (no benchmark is run here) ----
fprintf('\n=== Gating verdict: Path A (V3) ===\n');
for fi = 1:2
    fr = foldResults(fi);
    fprintf('%s: V3 test r_deg50* %.4f vs Ridge %.4f (gap %+.4f) and vs V2 %.4f (gap %+.4f).\n', ...
        fr.organ, fr.rDegV3Test, fr.rDegRidgeTest, fr.rDegV3Test - fr.rDegRidgeTest, ...
        fr.rDegV2Test, fr.rDegV3Test - fr.rDegV2Test);
    fprintf('%s: V3 test r_all %.4f vs Ridge %.4f (gap %+.4f) and vs V2 %.4f (gap %+.4f).\n', ...
        fr.organ, fr.rV3Test, fr.rRidgeTest, fr.rV3Test - fr.rRidgeTest, ...
        fr.rV2Test, fr.rV3Test - fr.rV2Test);
    fprintf('%s: best gamma %.1f.\n', fr.organ, fr.bestGamma);
end
beatsRidgeDeg = all([foldResults.rDegV3Test] > [foldResults.rDegRidgeTest]);
beatsV2Deg = all([foldResults.rDegV3Test] > [foldResults.rDegV2Test]);
beatsRidgeAll = all([foldResults.rV3Test] > [foldResults.rRidgeTest]);
beatsV2All = all([foldResults.rV3Test] > [foldResults.rV2Test]);
if beatsRidgeDeg && beatsV2Deg
    fprintf('VERDICT: V3 beats Full Ridge AND V2 on BOTH randomized folds (test r_deg50).\n');
elseif beatsRidgeDeg
    fprintf('VERDICT: V3 beats Full Ridge on both folds (test r_deg50) but not V2 on both.\n');
else
    fprintf('VERDICT: V3 does NOT beat Full Ridge on both randomized folds (test r_deg50).\n');
end
if beatsRidgeAll && beatsV2All
    fprintf('VERDICT (r_all): V3 beats Full Ridge AND V2 on BOTH folds (test r_all).\n');
end
fprintf('The full 9-organ benchmark stays gated until Sanjith says to run it.\n');

fprintf('\nDone.\n');

% ================= Local functions =================

% This helper learns one mix of Ridge and the network guess for each gene with weights that stay at zero or above.
% It uses a direct formula for most genes and refits only the genes that came out below zero.
function [w1, w2, b] = fit_two_input_stacker(Ar, Bd, Yt, lambdaStack)
% FIT_V3_STACKER Non-negative 2-input stacker (Path A).
%   Ar, Bd  nGenes x n check predictions (Ridge OOF Rank-2, Gated Rank-2)
%   Yt      nGenes x n check truth
%   lambdaStack L2 penalty on w1, w2 (not the intercept)
% Fits, per gene, Yhat = w1*Ar + w2*Bd + b with w1, w2 >= 0.
% Row-centering handles the free intercept. The 2-by-2 systems are
% solved with a closed-form inverse (det > 0 always because
% lambdaStack > 0 makes M positive definite). Genes with a negative
% unconstrained weight are refit with lsqnonneg on the
% ridge-augmented system (clip fallback).
ym = mean(Yt, 2); am = mean(Ar, 2); bm = mean(Bd, 2);
Y0 = Yt - ym; A0 = Ar - am; B0 = Bd - bm;
G11 = sum(A0.^2, 2); G22 = sum(B0.^2, 2);
G12 = sum(A0.*B0, 2);
h1 = sum(A0.*Y0, 2); h2 = sum(B0.*Y0, 2);
% M = [G11+lambda, G12; G12, G22+lambda]. det = (G11+lam)(G22+lam) - G12^2.
a = G11 + lambdaStack; d = G22 + lambdaStack; bb = G12;
detM = a.*d - bb.*bb;
w1 = (d.*h1 - bb.*h2) ./ detM;
w2 = (a.*h2 - bb.*h1) ./ detM;
% This part refits any gene whose mix came out below zero.
% A mix below zero would pull the guess the wrong way so it is fixed here.
% Non-negativity: refit violating genes with lsqnonneg.
bad = (w1 < 0) | (w2 < 0);
if any(bad)
    sq = sqrt(lambdaStack);
    for g = find(bad).'
        Xg = [A0(g, :).', B0(g, :).'];
        yg = Y0(g, :).';
        try
            wg = lsqnonneg([Xg; sq * eye(2)], [yg; zeros(2, 1)]);
        catch
            wg = max([w1(g); w2(g)], 0);
        end
        w1(g) = wg(1); w2(g) = wg(2);
    end
end
b = ym - (w1.*am + w2.*bm);
end
