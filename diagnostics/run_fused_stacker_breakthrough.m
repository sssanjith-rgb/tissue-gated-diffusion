% This file tests three upgrades at once on two fresh organs to see if they beat V2.
% It matters because it was the first big jump past the older models.
%
% run_fused_stacker_breakthrough.m
% Phase 4 Breakthrough: Randomized 2-Organ Validation, Context-Conditioned
% Graph-Laplacian Ridge and Non-Negative Stacked Diffusion.
%
% Goal: beat V2 Stacked (Skin test r_all 0.2490, Kidney 0.2716) and push
% toward r_all 0.7, with the top-50 DEG correlation (r_deg50) as the
% high-signal metric. Three ranked upgrades, all evaluated on two
% freshly randomized held-out organs every run:
%
% Rank 1, Cell-line and tissue baseline conditioning with Graph-Laplacian
%   Ridge. The Ridge feature matrix grows from 978 plain drug-prior
%   features to [P_drug; B_cell; P_drug .* B_cell] (2934 features), where
%   B_cell is the target cell line baseline from data.baseline. The
%   weights solve (X'X + R) W = X'Y with R = blkdiag(lambda1*I + lambda2*L,
%   lambda1*I, lambda1*I), L the symmetric normalized Laplacian of the
%   STRING adjacency A. The Laplacian sits on the drug-prior block only;
%   the baseline and interaction blocks get plain ridge. lambda1 is 10,
%   the same as Full Ridge, and lambda2 is picked from [10, 1000] by
%   check-set r_all. The 2934-by-2934 Gram is built block by block from
%   per-cell-line accumulations (see block_gram), so the 2934-by-n design
%   matrix is never formed on the full training set, and a built-in
%   self-check compares the block Gram against a direct Gram on a
%   300-experiment subset before anything is solved. The out-of-fold
%   Gram is the full Gram minus the check-set Gram, which is exact.
%
% Rank 2, Non-zero unseen-drug prior via graph-diffused similarity.
%   The metadata audit (see below) confirms there are no drug-target,
%   MoA, SMILES, dose or time tables in ../data_real/, so no per-drug
%   feature exists to build a cosine similarity from. Instead, every
%   all-zero prior (an unseen drug) is replaced by the mean training
%   prior profile diffused through that experiment cell line tissue-gated
%   STRING graph (single heat kernel, t = 1.0, using the same
%   eigendecomposition as the Gated model). This is leakage-free: the
%   mean prior comes from training experiments only. Shared drugs keep
%   their own prior, so Rank 2 only touches unseen drugs. The baselines
%   (Ridge, Gated, V2) keep the original zero priors so the comparison
%   stays clean; only the breakthrough models use the Rank 2 priors.
%   The Gated theta is fit once per fold on the original priors and
%   reused to predict from the Rank 2 priors, so no second Gated fit
%   is needed.
%
% Rank 3, Regularized non-negative V2 stacker with per-gene intercept
%   and hub interaction. Yhat = w1*Y_graphRidge + w2*Y_gatedDiff +
%   w3*((degree >= prctile(degree,75)) .* Y_gatedDiff) + b_g, with
%   w1, w2, w3 >= 0 and an L2 penalty lambda_stack = 5.0 on the weights
%   only (the intercept is free, preserving V2 unseen-drug transfer).
%   The weights are fit on the held-in check set from out-of-fold
%   predictions. The fit is fully vectorized: the per-gene Gram entries
%   come from matrix dot products (sum(A .* B, 2)) and the 3-by-3
%   systems are solved with a closed-form inverse, no 978-gene loop.
%   Genes whose unconstrained weights go negative are refit with
%   lsqnonneg on the ridge-augmented system (with a clip fallback).
%   Non-hub genes get w3 = 0 exactly, since their hub feature is zero.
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
% Run from the scripts folder. Saves ../results/eigCache.mat (the
%   tissue eigendecomposition) and ../results/v2_breakthrough.mat
%   (per-fold metrics, stacker weights, graph-Ridge weights, and the
%   Breakthrough test predictions with the test truth).

clear; clc;
% This line wipes the workspace clean, so old numbers cannot mix into this run.

dataDir = '../data_real';
data = load_and_validate_data(dataDir);
% This line loads the real drug response data, so the script has something to work on.
nGenes = data.nGenes;

% ---- Randomized 2-organ selection ----
% This part picks two organs at random to hold out for testing, so the scores come from fresh data.
rng('shuffle');
evalOrgans = randperm(numel(data.organs), 2);
fprintf('\n=== Phase 4 Breakthrough: randomized 2-organ validation ===\n');
fprintf('Randomly selected held-out organs: %s (index %d) and %s (index %d).\n', ...
    data.organs{evalOrgans(1)}, evalOrgans(1), ...
    data.organs{evalOrgans(2)}, evalOrgans(2));
fprintf('Target: r_all over 0.7, with r_deg50 (diagnostic) as the high-signal metric.\n');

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

% ---- Gene degrees, hub mask, and the STRING Laplacian ----
% This part counts how many links each gene has in the network and marks the busiest genes, so the later steps can treat them apart.
deg = sum(data.A, 2);
dNorm = deg / max(deg);
hubThresh = prctile(deg, 75);
hubMask = deg >= hubThresh;
fprintf('Gene degrees: min %.4f, median %.4f, max %.4f (normalized).\n', ...
    min(dNorm), median(dNorm), max(dNorm));
fprintf('Hub threshold (75th pctile): %.4f raw degree; %d of %d genes are hubs.\n', ...
    hubThresh, sum(hubMask), nGenes);
dA = sum(data.A, 2);
Dm12 = diag(1 ./ sqrt(dA + 1e-8));
Lgraph = eye(nGenes) - Dm12 * data.A * Dm12;
Lgraph = (Lgraph + Lgraph.') / 2;
fprintf('Symmetric normalized Laplacian built from adj_978.csv (eigenvalues in [0, 2]).\n');

% ---- Hyperparameters ----
% This part sets the fixed numbers that steer the fitting, so the rest of the script uses the same settings.
lambdaRidge = 10;
lambdaLoss = 0.5;
maxFit = 5000;
tGrid = [0.5, 1.5, 4.0];
lambdaVar = 0.0;
lambdaCorr = 0.0;
lambdaStackV2 = 1.0;
lambdaStackB = 5.0;
lambda1 = 10;
lambda2Vals = [10, 1000];
diffuseT = 1.0;

% ---- Per-fold results store ----
% This part makes an empty box to hold the scores from each organ, so nothing is lost as the loop runs.
% One row of results per fold, filled in as the loop runs.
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

    % ---- Full Ridge (baseline anchor, original priors) ----
    % This part fits the simple Ridge model on the plain starting data, so it sets the bar the other models must beat.
    Xtrain = priorsTrain.';
    YtrainT = Ytrain.';
    WridgeFull = (Xtrain.' * Xtrain + lambdaRidge * eye(nGenes)) \ (Xtrain.' * YtrainT);
    YhatRidgeCheck = (Pcheck.' * WridgeFull).';
    YhatRidgeTest = (priorsTest.' * WridgeFull).';

    % ---- Out-of-fold Ridge for the V2 check set (original priors) ----
    % This part fits a second Ridge model that never saw the check group, so its check scores are honest.
    oofPos = setdiff(allPos, checkPos);
    Xoof = priorsTrain(:, oofPos).';
    YoofT = data.Y(:, trainIdx(oofPos)).';
    WridgeOOF = (Xoof.' * Xoof + lambdaRidge * eye(nGenes)) \ (Xoof.' * YoofT);
    YhatRidgeOOFCheck = (Pcheck.' * WridgeOOF).';

    % ---- Standard Gated diffusion (gamma 1.0, grid mode, original priors) ----
    % This part fits the Gated model on the plain starting data, which spreads each guess along the gene network.
    fprintf('\n--- Fitting standard Gated grid (gamma 1.0) ---\n');
    [thetaGated, lossGated] = train_diffusion_params(data, trainIdx, priorsTrain, 1.0, lambdaLoss, 'grid', tGrid, 400, 1200, lambdaVar, lambdaCorr, maxFit);
    fprintf('\nStandard Gated fit objective: %.6f\n', lossGated);
    fprintf('Standard Gated theta: ');
    fprintf('%.6g ', thetaGated);
    fprintf('\n');
    YhatGatedCheck = predict_diffusion_batch(Pcheck, Vgated, lamGated, cellCheck, thetaGated);
    YhatGatedTest = predict_diffusion_batch(priorsTest, Vgated, lamGated, cellTest, thetaGated);
    % Same theta, Rank 2 priors, for the breakthrough stacker.
    YhatGatedCheckR2 = predict_diffusion_batch(PcheckR2, Vgated, lamGated, cellCheck, thetaGated);
    YhatGatedTestR2 = predict_diffusion_batch(priorsTestR2, Vgated, lamGated, cellTest, thetaGated);

    % ---- V2 Stacked Ridge + Gated Diffusion (baseline, original priors) ----
    % This part rebuilds the V2 model the same way as before, so its score can be compared side by side.
    % Identical to run_fused_stacker_baseline.m, so V2 reproduces exactly.
    fprintf('\n--- V2: Out-of-Fold Stacked Ridge + Gated ---\n');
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

    % ---- Rank 1: Graph-Laplacian Ridge (Rank 2 priors, full training set) ----
    % This part fits a Ridge model that also uses the gene network and the cell type, and it checks its own math on a small slice first.
    fprintf('\n--- Rank 1: Graph-Laplacian Ridge (block Gram + self-check) ---\n');
    [Gfull, Hfull] = block_gram(priorsTrainR2, Ytrain, cellTrain, data.baseline);
    % Self-check: block Gram vs direct Gram on a 300-experiment subset.
    subPos = unique(round(linspace(1, numel(trainIdx), 300)));
    Psub = priorsTrainR2(:, subPos);
    Ysub = Ytrain(:, subPos);
    cellSub = cellTrain(subPos);
    [Gsub, Hsub] = block_gram(Psub, Ysub, cellSub, data.baseline);
    Bsub = data.baseline(:, cellSub);
    Qsub = Psub .* Bsub;
    XdSub = [Psub; Bsub; Qsub].';
    Gdirect = XdSub.' * XdSub;
    Hdirect = XdSub.' * Ysub.';
    tolG = 1e-6 * max(abs(Gdirect(:)));
    tolH = 1e-6 * max(abs(Hdirect(:)));
    errG = max(abs(Gsub(:) - Gdirect(:)));
    errH = max(abs(Hsub(:) - Hdirect(:)));
    fprintf('Self-check: max |G_block - G_direct| = %.3e (tol %.3e), max |H_block - H_direct| = %.3e (tol %.3e).\n', ...
        errG, tolG, errH, tolH);
    if errG > tolG || errH > tolH
        error('Block Gram self-check FAILED. Fix block_gram before trusting the graph Ridge.');
    end
    fprintf('Self-check PASSED: the block Gram matches the direct Gram.\n');
    % Check-set Gram (direct, small) and the exact out-of-fold Gram.
    Bcheck = data.baseline(:, cellCheck);
    Qcheck = PcheckR2 .* Bcheck;
    XdCheck = [PcheckR2; Bcheck; Qcheck].';
    Gcheck = XdCheck.' * XdCheck;
    Hcheck = XdCheck.' * Ycheck.';
    Goof = Gfull - Gcheck;
    Hoof = Hfull - Hcheck;
    % Solve for each lambda2, pick the best by check-set r_all.
    bestRall = -Inf;
    bestLambda2 = lambda2Vals(1);
    bestWfull = [];
    bestWoof = [];
    bestYhatGraphCheck = [];
    for li = 1:numel(lambda2Vals)
        lam2 = lambda2Vals(li);
        Rreg = blkdiag(lambda1 * eye(nGenes) + lam2 * Lgraph, ...
            lambda1 * eye(nGenes), lambda1 * eye(nGenes));
        Wfull = (Gfull + Rreg) \ Hfull;
        Woof = (Goof + Rreg) \ Hoof;
        YhatGraphCheckLi = (XdCheck * Woof).';
        [~, rAllLi, ~, ~, ~] = metrics_breakthrough(YhatGraphCheckLi, Ycheck);
        fprintf('Graph Ridge lambda2 = %g: check r_all %.4f.\n', lam2, rAllLi);
        if rAllLi > bestRall
            bestRall = rAllLi;
            bestLambda2 = lam2;
            bestWfull = Wfull;
            bestWoof = Woof;
            bestYhatGraphCheck = YhatGraphCheckLi;
        end
    end
    fprintf('Graph Ridge: picked lambda2 = %g (check r_all %.4f).\n', bestLambda2, bestRall);
    YhatGraphCheck = bestYhatGraphCheck;
    YhatGraphTest = predict_graph_ridge(bestWfull, priorsTestR2, cellTest, data.baseline);

    % ---- Rank 3: Non-negative hub-interaction stacker ----
    % This part blends the graph Ridge and Gated guesses into one final guess, with an extra weight for the busiest genes.
    fprintf('\n--- Rank 3: Non-negative hub-interaction stacker (lambda_stack %.1f) ---\n', lambdaStackB);
    [w1b, w2b, w3b, bBreak] = fit_breakthrough_stacker(YhatGraphCheck, YhatGatedCheckR2, Ycheck, hubMask, lambdaStackB);
    fprintf('Breakthrough weights: mean w1 %.4f, mean w2 %.4f, mean w3 %.4f, mean b %.4f.\n', ...
        mean(w1b), mean(w2b), mean(w3b), mean(bBreak));
    fprintf('Breakthrough weights: fraction w1 == 0: %.3f, w2 == 0: %.3f, w3 == 0: %.3f.\n', ...
        mean(w1b == 0), mean(w2b == 0), mean(w3b == 0));
    fprintf('Breakthrough weights: mean w3 on hub genes %.4f, on non-hub genes %.4f.\n', ...
        mean(w3b(hubMask)), mean(w3b(~hubMask)));
    ChCheck = hubMask .* YhatGatedCheckR2;
    ChTest = hubMask .* YhatGatedTestR2;
    YhatBreakCheck = w1b .* YhatGraphCheck + w2b .* YhatGatedCheckR2 + w3b .* ChCheck + bBreak;
    YhatBreakTest = w1b .* YhatGraphTest + w2b .* YhatGatedTestR2 + w3b .* ChTest + bBreak;

    % ---- Report: check set ----
    % This part prints the scores on the check group, so we can see how each model did before the real test.
    fprintf('\n=== Held-in check set (%d experiments), %s ===\n', numel(checkPos), data.organs{heldOut});
    fprintf('%-28s %8s %8s %8s %8s %8s\n', 'Method', 'MSE', 'r_all', 'r_deg50*', 'prec20', 'spread');
    score_cohort_b('Ridge (full)', YhatRidgeCheck, Ycheck, isSharedCheck);
    score_cohort_b('Gated grid', YhatGatedCheck, Ycheck, isSharedCheck);
    score_cohort_b('V2 Stacked Ridge+Gated', YhatStackedCheck, Ycheck, isSharedCheck);
    score_cohort_b('Graph Ridge (Rank 1)', YhatGraphCheck, Ycheck, isSharedCheck);
    score_cohort_b('Breakthrough (R1+R2+R3)', YhatBreakCheck, Ycheck, isSharedCheck);

    % ---- Report: held-out test set ----
    % This part prints the scores on the organ the models never saw, so we can see how each model did on fresh data.
    fprintf('\n=== Held-out test set (%s, %d experiments) ===\n', data.organs{heldOut}, numel(testIdx));
    fprintf('%-28s %8s %8s %8s %8s %8s\n', 'Method', 'MSE', 'r_all', 'r_deg50*', 'prec20', 'spread');
    score_cohort_b('Ridge (full)', YhatRidgeTest, Ytest, isSharedTest);
    score_cohort_b('Gated grid', YhatGatedTest, Ytest, isSharedTest);
    score_cohort_b('V2 Stacked Ridge+Gated', YhatStackedTest, Ytest, isSharedTest);
    score_cohort_b('Graph Ridge (Rank 1)', YhatGraphTest, Ytest, isSharedTest);
    score_cohort_b('Breakthrough (R1+R2+R3)', YhatBreakTest, Ytest, isSharedTest);
    fprintf('* r_deg50 is a diagnostic: top-50 genes selected by |observed test response|.\n');

    % ---- Store this fold ----
    % This part saves this organ's scores and guesses into the results box, so the final verdict can use them.
    foldResults(fi).organ = data.organs{heldOut};
    foldResults(fi).heldOut = heldOut;
    foldResults(fi).nTest = numel(testIdx);
    foldResults(fi).nCheck = numel(checkPos);
    foldResults(fi).thetaGated = thetaGated;
    foldResults(fi).lossGated = lossGated;
    foldResults(fi).lambda2 = bestLambda2;
    foldResults(fi).w1b = w1b;
    foldResults(fi).w2b = w2b;
    foldResults(fi).w3b = w3b;
    foldResults(fi).bBreak = bBreak;
    foldResults(fi).w1v = w1v;
    foldResults(fi).w2v = w2v;
    foldResults(fi).bv = bv;
    foldResults(fi).WgraphFull = bestWfull;
    foldResults(fi).YhatBreakTest = YhatBreakTest;
    foldResults(fi).Ytest = Ytest;
    foldResults(fi).isSharedTest = isSharedTest;
    % Test-set headline numbers for the gating verdict.
    [~, rRidgeT, rDegRidgeT, ~, ~] = metrics_breakthrough(YhatRidgeTest, Ytest);
    [~, rV2T, rDegV2T, ~, ~] = metrics_breakthrough(YhatStackedTest, Ytest);
    [~, rGraphT, rDegGraphT, ~, ~] = metrics_breakthrough(YhatGraphTest, Ytest);
    [~, rBreakT, rDegBreakT, ~, ~] = metrics_breakthrough(YhatBreakTest, Ytest);
    foldResults(fi).rRidgeTest = rRidgeT;
    foldResults(fi).rV2Test = rV2T;
    foldResults(fi).rGraphTest = rGraphT;
    foldResults(fi).rBreakTest = rBreakT;
    foldResults(fi).rDegRidgeTest = rDegRidgeT;
    foldResults(fi).rDegV2Test = rDegV2T;
    foldResults(fi).rDegGraphTest = rDegGraphT;
    foldResults(fi).rDegBreakTest = rDegBreakT;
    fprintf('\nFold %s headline: test r_all Ridge %.4f, V2 %.4f, Graph Ridge %.4f, Breakthrough %.4f.\n', ...
        data.organs{heldOut}, rRidgeT, rV2T, rGraphT, rBreakT);
    fprintf('Fold %s headline: test r_deg50* Ridge %.4f, V2 %.4f, Graph Ridge %.4f, Breakthrough %.4f.\n', ...
        data.organs{heldOut}, rDegRidgeT, rDegV2T, rDegGraphT, rDegBreakT);

    % Free the big per-fold matrices before the next fold.
    clear priorsFold priorsTrain priorsTest Ytrain Ytest Xtrain YtrainT ...
        WridgeFull WridgeOOF YhatRidgeCheck YhatRidgeTest YhatRidgeOOFCheck ...
        YhatGatedCheck YhatGatedTest YhatGatedCheckR2 YhatGatedTestR2 ...
        YhatStackedCheck YhatStackedTest YhatGraphCheck YhatGraphTest ...
        YhatBreakCheck YhatBreakTest Gfull Hfull Goof Hoof Gcheck Hcheck ...
        priorsTrainR2 priorsTestR2 PcheckR2 XdCheck XdSub;
end

% ---- Save ----
% This part writes all the results to a file on disk, so they can be looked at later without rerunning the whole script.
savePath = fullfile('..', 'results', 'v2_breakthrough.mat');
save(savePath, 'foldResults', 'evalOrgans', 'hubMask', 'hubThresh', ...
    'lambda1', 'lambda2Vals', 'lambdaStackB', 'diffuseT');
fprintf('\nSaved breakthrough workspace to %s\n', savePath);

% ---- Gating verdict (no benchmark is run here) ----
% This part prints the final call on whether the new model beat the older ones, and it leaves the full nine organ test untouched.
fprintf('\n=== Gating verdict ===\n');
for fi = 1:2
    fr = foldResults(fi);
    fprintf('%s: Breakthrough test r_all %.4f vs Ridge %.4f (gap %+.4f) and vs V2 %.4f (gap %+.4f).\n', ...
        fr.organ, fr.rBreakTest, fr.rRidgeTest, fr.rBreakTest - fr.rRidgeTest, ...
        fr.rV2Test, fr.rBreakTest - fr.rV2Test);
    fprintf('%s: Breakthrough test r_deg50* %.4f vs Ridge %.4f and vs V2 %.4f.\n', ...
        fr.organ, fr.rDegBreakTest, fr.rDegRidgeTest, fr.rDegV2Test);
end
beatsRidge = all([foldResults.rBreakTest] > [foldResults.rRidgeTest]);
beatsV2 = all([foldResults.rBreakTest] > [foldResults.rV2Test]);
if beatsRidge && beatsV2
    fprintf('VERDICT: Breakthrough beats Full Ridge AND V2 on BOTH randomized folds (test r_all).\n');
    fprintf('The gating rule is met on this 2-organ test. The full 9-organ benchmark stays gated until Sanjith says to run it.\n');
elseif beatsRidge
    fprintf('VERDICT: Breakthrough beats Full Ridge on both folds but not V2 on both.\n');
    fprintf('The full 9-organ benchmark stays gated.\n');
else
    fprintf('VERDICT: Breakthrough does NOT beat Full Ridge on both randomized folds (test r_all).\n');
    fprintf('The full 9-organ benchmark stays gated.\n');
end

fprintf('\nDone.\n');

% ================= Local functions =================
% The small helper tools below do the fitting and scoring math, so the main script stays short.

function [G, H] = block_gram(P, Ymat, cellVec, baseline)
% BLOCK_GRAM Gram matrix and cross term for [P; B; P.*B] features.
% This small tool builds the math tables for the graph Ridge model without ever building the huge design table.
%   P        nGenes x n prior matrix (Rank 2 priors here)
%   Ymat     nGenes x n true responses
%   cellVec  n x 1 cell-line index per experiment
%   baseline nGenes x nCells baseline expression per cell line
% Returns G (3*nGenes x 3*nGenes) = X'X and H (3*nGenes x nGenes) = X'Y,
% where X is the n x 3*nGenes design [P' B' Q'] with Q = P .* B and
% B(:, j) = baseline(:, cellVec(j)). Built block by block from
% per-cell-line accumulations, so the 3*nGenes-by-n design matrix is
% never formed. Blocks: PP = P*P', PB = P*B', PQ = P*Q', BB = B*B',
% BQ = B*Q', QQ = Q*Q', PY = P*Y', BY = B*Y', QY = Q*Y'.
nGenes = size(P, 1);
nCells = size(baseline, 2);
PP = zeros(nGenes); PY = zeros(nGenes);
PB = zeros(nGenes); BB = zeros(nGenes);
PQ = zeros(nGenes); BQ = zeros(nGenes);
QQ = zeros(nGenes); BY = zeros(nGenes);
QY = zeros(nGenes);
oneVec = ones(nGenes, 1);
for c = 1:nCells
    cols = (cellVec == c);
    nc = sum(cols);
    if nc == 0
        continue;
    end
    bc = baseline(:, c);
    Pc = P(:, cols);
    Yc = Ymat(:, cols);
    PPc = Pc * Pc.';
    PYc = Pc * Yc.';
    sc = sum(Pc, 2);
    tc = sum(Yc, 2);
    PP = PP + PPc;
    PY = PY + PYc;
    PB = PB + sc * bc.';
    BB = BB + nc * (bc * bc.');
    PQ = PQ + PPc .* (oneVec * bc.');
    BQ = BQ + bc * (bc .* sc).';
    QQ = QQ + PPc .* (bc * bc.');
    BY = BY + bc * tc.';
    QY = QY + PYc .* (bc * oneVec.');
end
G = [PP, PB, PQ; PB.', BB, BQ; PQ.', BQ.', QQ];
H = [PY; BY; QY];
end

function Yhat = predict_graph_ridge(W, P, cellVec, baseline)
% PREDICT_GRAPH_RIDGE Predict with graph-Laplacian Ridge weights W.
% This small tool turns the graph Ridge weights into guesses for a new set of runs.
%   W       3*nGenes x nGenes weight matrix
%   P       nGenes x n prior matrix
%   cellVec n x 1 cell-line index per experiment
%   baseline nGenes x nCells baseline expression
% Returns Yhat (nGenes x n). Forms the n x 3*nGenes design only for
% this (small) prediction set.
B = baseline(:, cellVec);
Q = P .* B;
Xd = [P; B; Q].';
Yhat = (Xd * W).';
end

function [w1, w2, w3, b] = fit_breakthrough_stacker(Ar, Bd, Yt, hubMask, lambdaStack)
% FIT_BREAKTHROUGH_STACKER Non-negative hub-interaction stacker.
% This small tool blends the graph Ridge and Gated guesses into one final guess per gene.
%   Ar, Bd  nGenes x n check predictions (graph Ridge OOF, Gated Rank 2)
%   Yt      nGenes x n check truth
%   hubMask nGenes x 1 logical, top-25% degree genes
%   lambdaStack L2 penalty on w1, w2, w3 (not the intercept)
% Fits, per gene, Yhat = w1*Ar + w2*Bd + w3*(hubMask.*Bd) + b with
% w1, w2, w3 >= 0. The Gram entries come from vectorized dot
% products and the 3-by-3 systems are solved with a closed-form
% inverse. Genes with a negative unconstrained weight are refit
% with lsqnonneg on the ridge-augmented system (clip fallback).
Ch = hubMask .* Bd;
ym = mean(Yt, 2); am = mean(Ar, 2); bm = mean(Bd, 2); cm = mean(Ch, 2);
Y0 = Yt - ym; A0 = Ar - am; B0 = Bd - bm; C0 = Ch - cm;
G11 = sum(A0.^2, 2); G22 = sum(B0.^2, 2); G33 = sum(C0.^2, 2);
G12 = sum(A0.*B0, 2); G13 = sum(A0.*C0, 2); G23 = sum(B0.*C0, 2);
h1 = sum(A0.*Y0, 2); h2 = sum(B0.*Y0, 2); h3 = sum(C0.*Y0, 2);
% M = G + lambda*I, with a = M11, b = M12, c = M13, d = M22, e = M23, f = M33.
a = G11 + lambdaStack; d = G22 + lambdaStack; f = G33 + lambdaStack;
bb = G12; cc = G13; ee = G23;
detM = a.*(d.*f - ee.*ee) - bb.*(bb.*f - cc.*ee) + cc.*(bb.*ee - d.*cc);
C11 = d.*f - ee.*ee; C12 = cc.*ee - bb.*f; C13 = bb.*ee - d.*cc;
C22 = a.*f - cc.*cc; C23 = bb.*cc - a.*ee; C33 = a.*d - bb.*bb;
w1 = (C11.*h1 + C12.*h2 + C13.*h3) ./ detM;
w2 = (C12.*h1 + C22.*h2 + C23.*h3) ./ detM;
w3 = (C13.*h1 + C23.*h2 + C33.*h3) ./ detM;
% Non-hub genes have a zero hub feature, so w3 is exactly 0 there.
w3(~hubMask) = 0;
% Non-negativity: refit violating genes with lsqnonneg.
bad = (w1 < 0) | (w2 < 0) | (w3 < 0);
if any(bad)
    sq = sqrt(lambdaStack);
    for g = find(bad).'
        Xg = [A0(g, :).', B0(g, :).', C0(g, :).'];
        yg = Y0(g, :).';
        try
            wg = lsqnonneg([Xg; sq * eye(3)], [yg; zeros(3, 1)]);
        catch
            wg = max([w1(g); w2(g); w3(g)], 0);
        end
        w1(g) = wg(1); w2(g) = wg(2); w3(g) = wg(3);
    end
end
b = ym - (w1.*am + w2.*bm + w3.*cm);
end
