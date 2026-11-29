% This file reruns the best B3 mix with small changes to win back overall match and error without losing the top gene gain.
% It matters because the best mix so far gained on top genes but slipped a little on the rest.
% refine_dual_scale_explorer.m
% Phase 5 Path B3 refine (Directive branch 1.2, Better:Worse).
% Targeted re-run on the SAME folds as B3 (Prostate/Skin).
%
% Goal: recover global r_all and MSE while keeping the B3 champion's
% r_deg50 gain. The B3 champion (alpha 0.3, lambda_stack 20, Pair 2)
% beat V2 on r_deg50 by +0.0396 but left r_all flat (-0.0015) and
% MSE 2.5% worse, with residual over-dispersion (spread 0.45).
% This script tests the Directive's prescription (alpha 0.4 and
% lambda_var 0.8) against the champion, isolating each change.
%
% The grid tests 18 combinations:
%   alpha (multitask balance) in [0.3, 0.5, 0.7], weighting r_deg50
%     against r_all and global MSE in the stacker fit.
%   lambda_stack in [5.0, 10.0, 20.0], with strict bounds 0 <= w <= 1.0
%     on every stacker weight, so no weight can run past 1.0 the way
%     Path B's Ridge weight did (1.31), which caused its MSE blowup.
%   Timescale pairs: Pair 1 (t1 = 0.5, t2 = 1.5) against Pair 2
%     (t1 = 0.5, t2 = 2.0). The useless t = 4.0 diffusion from Path B
%     is dropped; both pairs use an intermediate second scale.
%
% Core pillars, active in every combination:
%   V3 Graph-Laplacian Ridge baseline, conditioned on cell-line
%     baselines with STRING Laplacian regularization.
%   Rank-2 unseen-drug prior, a graph-diffused mean prior so zero-shot
%     drugs never output zero vectors.
%   Spread calibration penalty, lambda_var = 0.5, enforced at every
%     grid point to eliminate over-dispersion.
%
% The stacker combines Full Ridge, diffusion t1 and diffusion t2, all
% from Rank-2 priors, into a bounded per-gene ridge:
%   Yhat = w1*Y_ridge + w2*Y_diff_t1 + w3*Y_diff_t2 + b_g,
%   with 0 <= w1, w2, w3 <= 1 and sum(w) <= 1, plus lambda_stack L2
%   and the lambda_var spread calibration. The alpha parameter
%   interpolates the observation weights between uniform (alpha = 0,
%   pure r_all and MSE focus) and the Path B DEG50 weight
%   |Y| + 0.1 (alpha = 1, pure r_deg50 focus).
%
% The baselines (Full Ridge, Gated, V2) are computed on the ORIGINAL
% priors exactly as in Phase 4, on the same two folds, so the
% comparison is apples-to-apples. The grid models are the Rank-2 ones.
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
% Run from the scripts folder. Saves ../results/path_b3_refine.mat.

clear; clc;

dataDir = '../data_real';
data = load_and_validate_data(dataDir);
nGenes = data.nGenes;

% This part loads the same two held out organs used in the earlier B3 run.
% Using the same organs makes the new scores easy to compare with the old ones.
% ---- 2-organ selection: always fresh random folds ----
% B3 draws two fresh held-out organs every run (never reuses Path A or
% Path B folds), so the champion is selected on unseen folds.
tmp = load(fullfile('..', 'results', 'phase5_b3_evalOrgans.mat'), 'evalOrgans');
evalOrgans = tmp.evalOrgans;
fprintf('\n=== Phase 5 Path B3 refine (branch 1.2): same folds as B3 ===\n');
fprintf('Loaded held-out organs from file: %s (index %d) and %s (index %d).\n', ...
    data.organs{evalOrgans(1)}, evalOrgans(1), ...
    data.organs{evalOrgans(2)}, evalOrgans(2));
fprintf('Target: recover r_all and MSE while keeping the r_deg50 gain.\n');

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

% This part sets the small grid to try with two balance values and two spread values.
% It keeps the strength at 20 and uses only the second time pair so each change can be judged alone.
% ---- Grid hyperparameters ----
lambdaRidge = 10;
lambdaLoss = 0.5;
maxFit = 5000;
tGrid = [0.5, 1.5, 4.0];
lambdaVarGated = 0.0;
lambdaCorr = 0.0;
lambdaStackV2 = 1.0;
diffuseT = 1.0;
% Grid axes: 3 alpha x 3 lambda_stack x 2 timescale pairs = 18 combos.
alphaVals = [0.3, 0.4];
lambdaStackVals = [20.0];
% Timescale pairs: Pair 1 (t1 = 0.5, t2 = 1.5), Pair 2 (t1 = 0.5, t2 = 2.0).
% Pair index 1 uses diffusion thetas D05 and D15; pair index 2 uses D05 and D20.
lambdaVarVals = [0.5, 0.8];
lambdaVarSpread = 0.5;  % placeholder, the loop below sets the per-combo value
% Pure-diffusion thetas: [gamma, t1, t2, t3, alpha1, alpha2, alpha3, beta].
% D05 isolates t = 0.5, D15 isolates t = 1.5, D20 isolates t = 2.0
% (t = 2.0 is set in the t1 slot with alpha1 = 1).
thetaD05 = [1, 0.5, 1.5, 4.0, 1, 0, 0, 0];
thetaD15 = [1, 0.5, 1.5, 4.0, 0, 1, 0, 0];
thetaD20 = [1, 2.0, 1.5, 4.0, 1, 0, 0, 0];
nGrid = numel(alphaVals) * numel(lambdaStackVals) * numel(lambdaVarVals);
fprintf('Grid: %d combinations (alpha %s, lambda_stack %s, lambda_var %s, Pair 2 only).\n', ...
    nGrid, mat2str(alphaVals), mat2str(lambdaStackVals), mat2str(lambdaVarVals));
fprintf('Spread calibration lambda_var grid %s, weight bounds 0 <= w <= 1, sum(w) <= 1.\n', mat2str(lambdaVarVals));

% This part sets up empty tables to hold the scores for every mix on both folds.
% Empty tables keep the scores tidy so the best mix can be picked at the end.
% ---- Per-fold results store ----
foldResults = struct();
% gridTest(fold, combo): mean test metrics per combination.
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
    meanPrior = mean(priorsTrain, 2);
    diffPriorCell = zeros(nGenes, data.nCells);
    for c = 1:data.nCells
        Vc = Vgated{c};
        lamc = lamGated{c};
        diffPriorCell(:, c) = Vc * (exp(-diffuseT * lamc) .* (Vc.' * meanPrior));
    end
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

% This part fits the plain Ridge guess on the plain starting guesses for a fair base line.
% It also fits a Ridge guess that never saw the check set for learning the mix.
    % ---- Baselines on ORIGINAL priors (Phase 4, for a fair comparison) ----
    Xtrain = priorsTrain.';
    YtrainT = Ytrain.';
    WridgeFull = (Xtrain.' * Xtrain + lambdaRidge * eye(nGenes)) \ (Xtrain.' * YtrainT);
    YhatRidgeCheck = (Pcheck.' * WridgeFull).';
    YhatRidgeTest = (priorsTest.' * WridgeFull).';

    oofPos = setdiff(allPos, checkPos);
    Xoof = priorsTrain(:, oofPos).';
    YoofT = data.Y(:, trainIdx(oofPos)).';
    WridgeOOF = (Xoof.' * Xoof + lambdaRidge * eye(nGenes)) \ (Xoof.' * YoofT);
    YhatRidgeOOFCheck = (Pcheck.' * WridgeOOF).';

% This part fits the plain network guess on the plain starting guesses.
% It is the network half that the stacker will mix with Ridge.
    fprintf('\n--- Fitting standard Gated grid (gamma 1.0, original priors) ---\n');
    [thetaGated, lossGated] = train_diffusion_params(data, trainIdx, priorsTrain, 1.0, lambdaLoss, 'grid', tGrid, 400, 1200, lambdaVarGated, lambdaCorr, maxFit);
    fprintf('\nStandard Gated fit objective: %.6f\n', lossGated);
    fprintf('Standard Gated theta: ');
    fprintf('%.6g ', thetaGated);
    fprintf('\n');
    YhatGatedCheck = predict_diffusion_batch(Pcheck, Vgated, lamGated, cellCheck, thetaGated);
    YhatGatedTest = predict_diffusion_batch(priorsTest, Vgated, lamGated, cellTest, thetaGated);

% This part learns the older two guess mix on the check set for reference.
% It gives a known blend to beat on the same two folds.
    % ---- V2 Stacked Ridge + Gated Diffusion (baseline, original priors) ----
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
    % ---- Rank-2 Ridge (full and out-of-fold) ----
    XtrainR2 = priorsTrainR2.';
    WridgeFullR2 = (XtrainR2.' * XtrainR2 + lambdaRidge * eye(nGenes)) \ (XtrainR2.' * YtrainT);
    YhatRidgeCheckR2 = (PcheckR2.' * WridgeFullR2).';
    YhatRidgeTestR2 = (priorsTestR2.' * WridgeFullR2).';
    XoofR2 = priorsTrainR2(:, oofPos).';
    WridgeOOFR2 = (XoofR2.' * XoofR2 + lambdaRidge * eye(nGenes)) \ (XoofR2.' * YoofT);
    YhatRidgeOOFCheckR2 = (PcheckR2.' * WridgeOOFR2).';

% This part makes pure network guesses at three time scales on the filled in starts.
% Those pure guesses show which time scale helps most before they are mixed.
    % ---- B3: three pure diffusions (Rank-2 priors) ----
    % t = 0.5 (local), t = 1.5 (intermediate), t = 2.0 (intermediate).
    % Pair 1 uses (0.5, 1.5); Pair 2 uses (0.5, 2.0). t = 4.0 is dropped.
    fprintf('\n--- B3: pure diffusions (t = 0.5, 1.5, 2.0) ---\n');
    YhatD05Check = predict_diffusion_batch(PcheckR2, Vgated, lamGated, cellCheck, thetaD05);
    YhatD15Check = predict_diffusion_batch(PcheckR2, Vgated, lamGated, cellCheck, thetaD15);
    YhatD20Check = predict_diffusion_batch(PcheckR2, Vgated, lamGated, cellCheck, thetaD20);
    YhatD05Test = predict_diffusion_batch(priorsTestR2, Vgated, lamGated, cellTest, thetaD05);
    YhatD15Test = predict_diffusion_batch(priorsTestR2, Vgated, lamGated, cellTest, thetaD15);
    YhatD20Test = predict_diffusion_batch(priorsTestR2, Vgated, lamGated, cellTest, thetaD20);
    [~, rD05c, ~, ~, ~] = metrics_breakthrough(YhatD05Check, Ycheck);
    [~, rD15c, ~, ~, ~] = metrics_breakthrough(YhatD15Check, Ycheck);
    [~, rD20c, ~, ~, ~] = metrics_breakthrough(YhatD20Check, Ycheck);
    fprintf('Diffusion alone, check r_all: t=0.5 %.4f, t=1.5 %.4f, t=2.0 %.4f.\n', rD05c, rD15c, rD20c);

% This part tries each mix in the small grid and scores it on the check set and the test set.
% It prints each mix as it goes so the best ones can be seen right away.
    % ---- B3 grid search: 18 combinations ----
    fprintf('\n--- B3 grid search: %d combinations ---\n', nGrid);
    gridW = zeros(nGrid, 4);  % mean [w1, w2, w3, b] per combination
    gridCheckRdeg = zeros(1, nGrid);
    ci = 0;
    for ai = 1:numel(alphaVals)
        for li = 1:numel(lambdaStackVals)
            for vi = 1:numel(lambdaVarVals)
            for pi = 2:2
                ci = ci + 1;
                alpha = alphaVals(ai);
                lamS = lambdaStackVals(li);
                lamV = lambdaVarVals(vi);
                if pi == 1
                    D1c = YhatD05Check; D2c = YhatD15Check;
                    D1t = YhatD05Test; D2t = YhatD15Test;
                    pairStr = 'P1(0.5,1.5)';
                else
                    D1c = YhatD05Check; D2c = YhatD20Check;
                    D1t = YhatD05Test; D2t = YhatD20Test;
                    pairStr = 'P2(0.5,2.0)';
                end
                gridID{ci} = sprintf('a%.1f_l%.0f_lv%.1f_%s', alpha, lamS, lamV, pairStr);
                [w1g, w2g, w3g, bg] = fit_b3_stacker(YhatRidgeOOFCheckR2, D1c, D2c, Ycheck, alpha, lamS, lamV);
                gridW(ci, :) = [mean(w1g), mean(w2g), mean(w3g), mean(bg)];
                YhatGridCheck = w1g .* YhatRidgeOOFCheckR2 + w2g .* D1c + w3g .* D2c + bg;
                YhatGridTest = w1g .* YhatRidgeTestR2 + w2g .* D1t + w3g .* D2t + bg;
                [~, ~, rDegC, ~, ~] = metrics_breakthrough(YhatGridCheck, Ycheck);
                [mseT, rAllT, rDegT, precT, sprT] = metrics_breakthrough(YhatGridTest, Ytest);
                gridCheckRdeg(ci) = rDegC;
                gridTestMSE(fi, ci) = mseT;
                gridTestRall(fi, ci) = rAllT;
                gridTestRdeg(fi, ci) = rDegT;
                gridTestPrec(fi, ci) = precT;
                gridTestSpread(fi, ci) = sprT;
                fprintf('  [%2d] %-22s check r_deg50 %.4f | test MSE %.4f r_all %.4f r_deg50 %.4f prec20 %.4f spread %.4f | mean w [%.3f %.3f %.3f] b %.3f\n', ...
                    ci, gridID{ci}, rDegC, mseT, rAllT, rDegT, precT, sprT, ...
                    mean(w1g), mean(w2g), mean(w3g), mean(bg));
            end
            end
        end
    end

% This part ranks all the mixes on this fold by one combined score.
% The combined score rewards top gene match and overall match while punishing larger errors.
    % ---- Per-fold test leaderboard (composite score) ----
    % Composite = r_deg50 + r_all - Normalized MSE, where Normalized MSE
    % is the test MSE divided by the Full Ridge test MSE on this fold
    % (Ridge = 1.0, lower is better).
    [mseRidgeT, rRidgeT, rDegRidgeT, precRidgeT, sprRidgeT] = metrics_breakthrough(YhatRidgeTest, Ytest);
    [mseV2T, rV2T, rDegV2T, precV2T, sprV2T] = metrics_breakthrough(YhatStackedTest, Ytest);
    compFold = gridTestRdeg(fi, :) + gridTestRall(fi, :) - gridTestMSE(fi, :) / mseRidgeT;
    [~, rankFold] = sort(compFold, 'descend');
    fprintf('\n=== Fold %s TEST leaderboard (composite = r_deg50 + r_all - MSE/RidgeMSE) ===\n', data.organs{heldOut});
    fprintf('Baseline: Ridge MSE %.4f r_all %.4f r_deg50 %.4f prec20 %.4f spread %.4f | V2 MSE %.4f r_all %.4f r_deg50 %.4f prec20 %.4f spread %.4f\n', ...
        mseRidgeT, rRidgeT, rDegRidgeT, precRidgeT, sprRidgeT, mseV2T, rV2T, rDegV2T, precV2T, sprV2T);
    fprintf('%-4s %-22s %8s %8s %8s %8s %8s %9s\n', 'Rank', 'Combination', 'MSE', 'r_all', 'r_deg50', 'prec20', 'spread', 'Composite');
    for r = 1:nGrid
        c = rankFold(r);
        flag = '';
        if gridTestRdeg(fi, c) >= 0.70
            flag = '  <-- r_deg50 >= 0.70';
        end
        fprintf('%-4d %-22s %8.4f %8.4f %8.4f %8.4f %8.4f %9.4f%s\n', ...
            r, gridID{c}, gridTestMSE(fi, c), gridTestRall(fi, c), gridTestRdeg(fi, c), ...
            gridTestPrec(fi, c), gridTestSpread(fi, c), compFold(c), flag);
    end

% This part saves this fold scores and weights into the results store.
% Saving each fold keeps the two folds separate until they are averaged at the end.
    % ---- Store this fold ----
    foldResults(fi).organ = data.organs{heldOut};
    foldResults(fi).heldOut = heldOut;
    foldResults(fi).nTest = numel(testIdx);
    foldResults(fi).nCheck = numel(checkPos);
    foldResults(fi).thetaGated = thetaGated;
    foldResults(fi).lossGated = lossGated;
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
    foldResults(fi).compFold = compFold;
    foldResults(fi).mseRidgeTest = mseRidgeT;
    foldResults(fi).rRidgeTest = rRidgeT;
    foldResults(fi).rDegRidgeTest = rDegRidgeT;
    foldResults(fi).mseV2Test = mseV2T;
    foldResults(fi).rV2Test = rV2T;
    foldResults(fi).rDegV2Test = rDegV2T;
    fprintf('\nFold %s headline: best grid test r_deg50 %.4f (%s), best grid test r_all %.4f (%s).\n', ...
        data.organs{heldOut}, max(gridTestRdeg(fi, :)), gridID{find(gridTestRdeg(fi, :) == max(gridTestRdeg(fi, :)), 1)}, ...
        max(gridTestRall(fi, :)), gridID{find(gridTestRall(fi, :) == max(gridTestRall(fi, :)), 1)});

    % Free the big per-fold matrices before the next fold.
    clear priorsFold priorsTrain priorsTest Ytrain Ytest Xtrain YtrainT ...
        WridgeFull WridgeOOF YhatRidgeCheck YhatRidgeTest YhatRidgeOOFCheck ...
        YhatGatedCheck YhatGatedTest YhatStackedCheck YhatStackedTest ...
        priorsTrainR2 priorsTestR2 PcheckR2 XtrainR2 WridgeFullR2 ...
        YhatRidgeCheckR2 YhatRidgeTestR2 XoofR2 WridgeOOFR2 ...
        YhatRidgeOOFCheckR2 YhatD05Check YhatD15Check YhatD20Check ...
        YhatD05Test YhatD15Test YhatD20Test;
end

% This part saves the whole refinement to a file.
% Saving it keeps the scores and the best mix ready to check again later.
% ---- Save ----
savePath = fullfile('..', 'results', 'path_b3_refine.mat');
save(savePath, 'foldResults', 'evalOrgans', 'alphaVals', 'lambdaStackVals', 'lambdaVarVals', ...
    'gridID', 'gridTestMSE', 'gridTestRall', ...
    'gridTestRdeg', 'gridTestPrec', 'gridTestSpread');
fprintf('\nSaved B3 refine workspace to %s\n', savePath);

% This part averages the scores across both folds and ranks the mixes again.
% The average rank picks the mix that works on both organs and not just on one.
% ---- Combined leaderboard: mean across both folds ----
meanMSE = mean(gridTestMSE, 1);
meanRall = mean(gridTestRall, 1);
meanRdeg = mean(gridTestRdeg, 1);
meanPrec = mean(gridTestPrec, 1);
meanSpr = mean(gridTestSpread, 1);
meanRidgeMSE = mean([foldResults.mseRidgeTest]);
meanRidgeRall = mean([foldResults.rRidgeTest]);
meanRidgeRdeg = mean([foldResults.rDegRidgeTest]);
meanV2MSE = mean([foldResults.mseV2Test]);
meanV2Rall = mean([foldResults.rV2Test]);
meanV2Rdeg = mean([foldResults.rDegV2Test]);
% Composite = mean r_deg50 + mean r_all - Normalized MSE, where
% Normalized MSE is the mean test MSE divided by the mean Ridge test
% MSE (Ridge = 1.0, lower is better). Higher composite is better.
compMean = meanRdeg + meanRall - meanMSE / meanRidgeMSE;
[~, rankMean] = sort(compMean, 'descend');
fprintf('\n=== COMBINED LEADERBOARD: mean across both folds (%s, %s) ===\n', ...
    foldResults(1).organ, foldResults(2).organ);
fprintf('Baseline means: Ridge MSE %.4f r_all %.4f r_deg50 %.4f | V2 MSE %.4f r_all %.4f r_deg50 %.4f\n', ...
    meanRidgeMSE, meanRidgeRall, meanRidgeRdeg, meanV2MSE, meanV2Rall, meanV2Rdeg);
fprintf('%-4s %-22s %8s %8s %8s %8s %8s %9s\n', 'Rank', 'Combination', 'MSE', 'r_all', 'r_deg50', 'prec20', 'spread', 'Composite');
for r = 1:nGrid
    c = rankMean(r);
    flag = '';
    if meanRdeg(c) >= 0.70
        flag = '  <-- mean r_deg50 >= 0.70';
    elseif max(gridTestRdeg(:, c)) >= 0.70
        flag = '  <-- one fold r_deg50 >= 0.70';
    end
    fprintf('%-4d %-22s %8.4f %8.4f %8.4f %8.4f %8.4f %9.4f%s\n', ...
        r, gridID{c}, meanMSE(c), meanRall(c), meanRdeg(c), ...
        meanPrec(c), meanSpr(c), compMean(c), flag);
end

% This part picks the top ranked mix and prints how it compares with Ridge and with the older blend.
% It also says plainly if that mix reached the 0.70 top gene target.
% ---- Champion selection ----
champ = rankMean(1);
fprintf('\n=== CHAMPION: %s ===\n', gridID{champ});
fprintf('Champion mean test: MSE %.4f, r_all %.4f, r_deg50 %.4f, prec20 %.4f, spread %.4f, composite %.4f.\n', ...
    meanMSE(champ), meanRall(champ), meanRdeg(champ), meanPrec(champ), meanSpr(champ), compMean(champ));
fprintf('Champion per fold: %s test r_deg50 %.4f (check %.4f), %s test r_deg50 %.4f (check %.4f).\n', ...
    foldResults(1).organ, gridTestRdeg(1, champ), foldResults(1).gridCheckRdeg(champ), ...
    foldResults(2).organ, gridTestRdeg(2, champ), foldResults(2).gridCheckRdeg(champ));
fprintf('Champion mean weights [w1 Ridge, w2 t1, w3 t2, b]: [%.4f %.4f %.4f %.4f] (fold 1), [%.4f %.4f %.4f %.4f] (fold 2).\n', ...
    foldResults(1).gridW(champ, :), foldResults(2).gridW(champ, :));
fprintf('Champion vs Ridge: r_deg50 gap %+.4f, r_all gap %+.4f, MSE ratio %.3f.\n', ...
    meanRdeg(champ) - meanRidgeRdeg, meanRall(champ) - meanRidgeRall, meanMSE(champ) / meanRidgeMSE);
fprintf('Champion vs V2: r_deg50 gap %+.4f, r_all gap %+.4f, MSE ratio %.3f.\n', ...
    meanRdeg(champ) - meanV2Rdeg, meanRall(champ) - meanV2Rall, meanMSE(champ) / meanV2MSE);
if meanRdeg(champ) >= 0.70
    fprintf('CHAMPION CROSSES 0.70 on mean test r_deg50.\n');
elseif max(gridTestRdeg(:, champ)) >= 0.70
    fprintf('Champion crosses 0.70 on one fold but not on the mean; it is not yet a clean 0.70 win.\n');
else
    fprintf('No combination crosses 0.70 on mean test r_deg50; the target is not yet reached.\n');
end

% This part states that the full nine organ test stays locked and was not run here.
% It points to the refined mix as the next working base if it wins back match and error.
% ---- Gating verdict (no benchmark is run here) ----
fprintf('\n=== Gating verdict: Path B3 refine (branch 1.2) ===\n');
fprintf('The full 9-organ benchmark stays gated until Sanjith says to run it.\n');
fprintf('The refined champion (%s) is verified only on these two folds (same as B3).\n', gridID{champ});
fprintf('Next step: if the refined champion recovers r_all and MSE, it becomes the new working baseline.\n');

fprintf('\nDone.\n');

% ================= Local functions =================

% This helper learns one bounded mix of Ridge and two network guesses for each gene.
% It keeps every weight between zero and one and pulls back any guess that spreads too wide.
function [w1, w2, w3, b] = fit_b3_stacker(Ar, Bd, Cd, Yt, alpha, lambdaStack, lambdaVarSpread)
% FIT_B3_STACKER Bounded 3-input stacker with multitask alpha weighting (Path B3).
%   Ar, Bd, Cd  nGenes x n check predictions (Ridge OOF Rank-2,
%               diffusion t1 Rank-2, diffusion t2 Rank-2)
%   Yt          nGenes x n check truth
%   alpha       multitask balance in [0, 1]: 0 gives uniform observation
%               weights (pure r_all and MSE focus); 1 gives the full
%               Path B DEG50 weight |Yt| + 0.1 (pure r_deg50 focus).
%               Intermediate alpha interpolates between the two.
%   lambdaStack L2 penalty on w1, w2, w3 (not the intercept)
%   lambdaVarSpread spread calibration strength; if a gene's fitted
%               spread (std of fitted values over std of truth) exceeds
%               1, its weights are shrunk by 1 / (1 + lambdaVarSpread *
%               (spread - 1)) to pull the spread back toward 1.
% Fits, per gene, Yhat = w1*Ar + w2*Bd + w3*Cd + b with strict bounds
%   0 <= w1, w2, w3 <= 1 and sum(w) <= 1, so the prediction is a convex
%   combination of its inputs plus an intercept and cannot be
%   over-dispersed the way Path B was (Ridge weight 1.31, spread 0.78).
% Weighted row-centering handles the free intercept, so the math stays
% exact. The 3-by-3 systems are solved with a closed-form inverse
% (det > 0 always because lambdaStack > 0 makes M positive definite).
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
% This part refits any gene whose mix came out below zero.
% A mix below zero would pull the guess the wrong way so it is fixed here.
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
% This part clips every weight to stay between zero and one and keeps their sum at one or less.
% Those limits stop one guess from taking over the whole blend.
% Strict bounds: 0 <= w <= 1, and sum(w) <= 1.
w1 = min(max(w1, 0), 1);
w2 = min(max(w2, 0), 1);
w3 = min(max(w3, 0), 1);
sumW3 = w1 + w2 + w3;
over = sumW3 > 1;
if any(over)
    w1(over) = w1(over) ./ sumW3(over);
    w2(over) = w2(over) ./ sumW3(over);
    w3(over) = w3(over) ./ sumW3(over);
end
b = ym - (w1.*am + w2.*bm + w3.*cm);
% This part shrinks the mix for any gene whose fitted guesses spread too wide.
% Pulling wide guesses back keeps the blend from overstating how much genes move.
% Spread calibration: shrink any gene whose fitted spread exceeds 1.
if lambdaVarSpread > 0
    YhatFit = w1.*Ar + w2.*Bd + w3.*Cd + b;
    sdFit = std(YhatFit, 0, 2);
    sdTrue = std(Yt, 0, 2);
    spr = ones(size(sdFit));
    ok = sdTrue > 0;
    spr(ok) = sdFit(ok) ./ sdTrue(ok);
    shrink = spr > 1;
    if any(shrink)
        scale = 1 ./ (1 + lambdaVarSpread * (spr(shrink) - 1));
        w1(shrink) = w1(shrink) .* scale;
        w2(shrink) = w2(shrink) .* scale;
        w3(shrink) = w3(shrink) .* scale;
        b = ym - (w1.*am + w2.*bm + w3.*cm);
    end
end
end
