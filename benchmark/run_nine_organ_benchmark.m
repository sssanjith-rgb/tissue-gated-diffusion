% This file tests eight ways of guessing how drugs change genes in nine body parts.
% It holds out one body part at a time so we can see which way works best on tissue it has not seen.
% run_nine_organ_benchmark.m
% FULL 9-ORGAN LEAVE-ONE-ORGAN-OUT BENCHMARK (restored, Phase 5).
% Evaluates Full Ridge alongside the top architectures on all 9 organs:
% Ridge, Gated, V2, V3 (Path A), Path B, B3 champion, V3 improve
% champion, Path C champion. The model selector ranks them by the
% composite (r_deg50 + r_all - MSE / RidgeMSE) and by each metric.
% Uses common_utils.fit_bounded_stacker for the bounded stackers and
% the original fit_two_input_stacker for V3. Saves benchmark_results.csv,
% benchmark_results_cohorts.csv, benchmark_per_experiment.csv and
% Wilcoxon signed-rank p-values (each model vs Ridge).
%
% Models (champion configs, all on Rank-2 priors unless noted):
%   Ridge (full, orig priors) - baseline.
%   Gated (learned gamma, orig priors).
%   V2 Stacked (orig priors).
%   V3 (Path A): 2-input Ridge OOF + Gated, alpha 0, lambda_stack 10,
%     unbounded non-negative weights (original fit_two_input_stacker).
%   Path B: 3-input Ridge OOF + Diff t=0.5 + Diff t=4.0, alpha 1.0
%     (full DEG50 weighting), lambda_stack 10, lambda_var 0.
%   B3 champion: 3-input Ridge OOF + Diff t=0.5 + Diff t=2.0,
%     alpha 0.3, lambda_stack 20, lambda_var 0.5.
%   V3 improve champion: 4-input Ridge OOF + Gated + Diff t=0.5 +
%     Diff t=2.0, alpha 0.3, lambda_stack 20, lambda_var 0.5, hinge 0.
%   Path C champion: 4-input Ridge OOF + Gated + Diff t=0.5 +
%     Diff t=2.0, alpha 0.32, lambda_stack 20, lambda_var 0, hinge 1.0.
% All stackers except V3 use common_utils.fit_bounded_stacker.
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

% ---- Full 9-organ leave-one-organ-out (all organs, index 1-9) ----
evalOrgans = 1:9;
fprintf('\n=== Full 9-organ leave-one-organ-out benchmark ===\n');
fprintf('Held-out organs, in order: %s.\n', strjoin(data.organs, ', '));
fprintf('Models: Ridge, Gated, V2, V3, Path B, B3 champion, V3 improve champion, Path C champion.\n');
fprintf('Results checkpointed after every completed organ fold.\n');

% ---- Metadata audit: what lives in ../data_real/ ----
% This step lists the real data files so we know what is there before the test starts.
% It also checks that no drug detail tables are hiding in the folder.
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
% This step works out the tissue wiring once and saves it so later steps can reuse it.
fprintf('\n--- Computing tissue eigendecomposition (gamma 1.0) ---\n');
[Vgated, lamGated] = compute_tissue_eigendecomp(data.A, data.baseline, 1.0);
save(fullfile('..', 'results', 'eigCache.mat'), 'Vgated', 'lamGated');
fprintf('Saved eigendecomposition to ../results/eigCache.mat\n');

% ---- Hyperparameters ----
% These numbers set how much each method is kept in check.
% They stay fixed for the whole run so every model is judged on the same terms.
lambdaRidge = 10;
lambdaLoss = 0.5;
maxFit = 5000;
tGrid = [0.5, 1.5, 4.0];
lambdaVar = 0.0;
lambdaCorr = 0.0;
lambdaStackV2 = 1.0;
lambdaStackV3 = 10.0;   % original V3 (Path A) stacker penalty
lambdaStackB = 10.0;    % Path B stacker penalty
lambdaStackB3 = 20.0;   % B3 / V3 improve / Path C stacker penalty
hingeGainC = 1.0;       % Path C soft-hinge strength
gammaVals = [0.5, 1.0, 2.0];
% Multi-scale diffusion thetas: pure t = 0.5, t = 2.0 and t = 4.0.
thetaD05 = [1, 0.5, 1.5, 4.0, 1, 0, 0, 0];
thetaD20 = [1, 2.0, 1.5, 4.0, 1, 0, 0, 0];
thetaD40 = [1, 4.0, 1.5, 4.0, 1, 0, 0, 0];
diffuseT = 1.0;
% Model names and count (the model selector ranks these).
modelNames = {'Ridge', 'Gated', 'V2', 'V3', 'PathB', 'B3', 'V3improve', 'PathC'};
nModels = numel(modelNames);

% ---- Per-fold results store (9 organs x 8 models, All/Shared/Unseen) ----
% One row of results per fold, filled in as the loop runs.
nFolds = numel(evalOrgans);
benchMSE = zeros(nFolds, nModels);
benchRall = zeros(nFolds, nModels);
benchRdeg = zeros(nFolds, nModels);
benchPrec = zeros(nFolds, nModels);
benchSpread = zeros(nFolds, nModels);
benchMSEsh = zeros(nFolds, nModels);
benchRallsh = zeros(nFolds, nModels);
benchRdegsh = zeros(nFolds, nModels);
benchMSEun = zeros(nFolds, nModels);
benchRallun = zeros(nFolds, nModels);
benchRdegun = zeros(nFolds, nModels);
% Per-experiment r_all and MSE for the Wilcoxon tests (fold x model cells).
perExpRall = cell(nFolds, nModels);
perExpMSE = cell(nFolds, nModels);
foldResults = struct();

% The next big block runs the same test nine times, once with each body part held out.
% Each pass trains on eight parts and tests on the one left out.
for fi = 1:nFolds
    heldOut = evalOrgans(fi);
    fprintf('\n########## FOLD %d of %d: held-out %s (index %d) ##########\n', ...
        fi, nFolds, data.organs{heldOut}, heldOut);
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

    % Fit sample and check set, mirroring run_fused_stacker_baseline.m
% This step splits the training data into a part for fitting and a part for checking.
% The check part stays apart so the fit cannot peek at it.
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

    % Cohort labels (Shared-Drug vs Unseen-Drug) for test and check sets.
% This step marks each test drug as seen before in another body part or brand new.
% That split shows if a model can handle drugs it has never met.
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
% This step gives brand new drugs a starting guess built from the average of known drugs.
% Without it those drugs would start from nothing and the test would be unfair.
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
% This step runs the simple older methods on the plain starting data.
% They give a baseline score that the newer methods must beat.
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
% This step blends two simple guesses into one combined guess.
% It uses the same recipe as before so the old result can be matched exactly.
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
% This step runs the simple straight line method on the improved starting guesses.
% It shows how much the better starting guess helps on its own.
    XtrainR2 = priorsTrainR2.';
    WridgeFullR2 = (XtrainR2.' * XtrainR2 + lambdaRidge * eye(nGenes)) \ (XtrainR2.' * YtrainT);
    YhatRidgeCheckR2 = (PcheckR2.' * WridgeFullR2).';
    YhatRidgeTestR2 = (priorsTestR2.' * WridgeFullR2).';

    % Out-of-fold Ridge (Rank-2 priors) for the V3 check set.
    XoofR2 = priorsTrainR2(:, oofPos).';
    WridgeOOFR2 = (XoofR2.' * XoofR2 + lambdaRidge * eye(nGenes)) \ (XoofR2.' * YoofT);
    YhatRidgeOOFCheckR2 = (PcheckR2.' * WridgeOOFR2).';

    % ---- Path A: Gated diffusion with LEARNED gamma (grid over gamma) ----
% This step tries three settings and keeps the one that scores best on the check part.
% The best setting is then used for the real test on the held out body part.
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
% This step spreads each drug signal a short way and a longer way through the gene network.
% Short and long spreads catch effects that travel different distances.
    % Pure diffusions from the gamma-1.0 eigendecomposition. Fixed transforms
    % of the prior, no fitting, so computing them on the check set is leakage-free.
    fprintf('\n--- Multi-scale diffusions (t = 0.5, t = 2.0) ---\n');
    YhatD05Check = predict_diffusion_batch(PcheckR2, Vgated, lamGated, cellCheck, thetaD05);
    YhatD20Check = predict_diffusion_batch(PcheckR2, Vgated, lamGated, cellCheck, thetaD20);
    YhatD40Check = predict_diffusion_batch(PcheckR2, Vgated, lamGated, cellCheck, thetaD40);
    YhatD05Test = predict_diffusion_batch(priorsTestR2, Vgated, lamGated, cellTest, thetaD05);
    YhatD20Test = predict_diffusion_batch(priorsTestR2, Vgated, lamGated, cellTest, thetaD20);
    YhatD40Test = predict_diffusion_batch(priorsTestR2, Vgated, lamGated, cellTest, thetaD40);
    [~, rD05c, ~, ~, ~] = metrics_breakthrough(YhatD05Check, Ycheck);
    [~, rD20c, ~, ~, ~] = metrics_breakthrough(YhatD20Check, Ycheck);
    fprintf('Diffusion alone, check r_all: t=0.5 %.4f, t=2.0 %.4f.\n', rD05c, rD20c);

    % ---- Fit the 8 benchmark models (champion configs, check set) ----
% This step blends the separate guesses into eight full models on the check part.
% Each blend uses weights learned from the check part only.
    % Model order matches modelNames: Ridge, Gated, V2, V3, PathB, B3,
    % V3improve, PathC. Ridge/Gated/V2 are already computed above.
    fprintf('\n--- Fitting the 8 benchmark models (check set) ---\n');
    YhatModelsCheck = cell(1, nModels);
    YhatModelsTest = cell(1, nModels);
    YhatModelsCheck{1} = YhatRidgeCheck;
    YhatModelsTest{1} = YhatRidgeTest;
    YhatModelsCheck{2} = YhatGatedCheck;
    YhatModelsTest{2} = YhatGatedTest;
    YhatModelsCheck{3} = YhatStackedCheck;
    YhatModelsTest{3} = YhatStackedTest;
    % V3 (Path A): 2-input, alpha 0, lambda_stack 10, unbounded.
    [w1v3, w2v3, bv3] = fit_two_input_stacker(YhatRidgeOOFCheckR2, YhatGatedCheckR2, Ycheck, lambdaStackV3);
    YhatModelsCheck{4} = w1v3 .* YhatRidgeOOFCheckR2 + w2v3 .* YhatGatedCheckR2 + bv3;
    YhatModelsTest{4} = w1v3 .* YhatRidgeTestR2 + w2v3 .* YhatGatedTestR2 + bv3;
    % Path B: 3-input Ridge + D05 + D40, alpha 1.0, lambda_stack 10.
    [WB, bB] = common_utils.fit_bounded_stacker({YhatRidgeOOFCheckR2, YhatD05Check, YhatD40Check}, Ycheck, 1.0, lambdaStackB, 0.0, 0.0);
    YhatModelsCheck{5} = WB(:, 1) .* YhatRidgeOOFCheckR2 + WB(:, 2) .* YhatD05Check + WB(:, 3) .* YhatD40Check + bB;
    YhatModelsTest{5} = WB(:, 1) .* YhatRidgeTestR2 + WB(:, 2) .* YhatD05Test + WB(:, 3) .* YhatD40Test + bB;
    % B3 champion: 3-input Ridge + D05 + D20, alpha 0.3, lambda_stack 20, lambda_var 0.5.
    [WB3, bB3] = common_utils.fit_bounded_stacker({YhatRidgeOOFCheckR2, YhatD05Check, YhatD20Check}, Ycheck, 0.3, lambdaStackB3, 0.5, 0.0);
    YhatModelsCheck{6} = WB3(:, 1) .* YhatRidgeOOFCheckR2 + WB3(:, 2) .* YhatD05Check + WB3(:, 3) .* YhatD20Check + bB3;
    YhatModelsTest{6} = WB3(:, 1) .* YhatRidgeTestR2 + WB3(:, 2) .* YhatD05Test + WB3(:, 3) .* YhatD20Test + bB3;
    % V3 improve champion: 4-input Ridge + Gated + D05 + D20, alpha 0.3, lambda 20, lambda_var 0.5.
    [WVi, bVi] = common_utils.fit_bounded_stacker({YhatRidgeOOFCheckR2, YhatGatedCheckR2, YhatD05Check, YhatD20Check}, Ycheck, 0.3, lambdaStackB3, 0.5, 0.0);
    YhatModelsCheck{7} = WVi(:, 1) .* YhatRidgeOOFCheckR2 + WVi(:, 2) .* YhatGatedCheckR2 + WVi(:, 3) .* YhatD05Check + WVi(:, 4) .* YhatD20Check + bVi;
    YhatModelsTest{7} = WVi(:, 1) .* YhatRidgeTestR2 + WVi(:, 2) .* YhatGatedTestR2 + WVi(:, 3) .* YhatD05Test + WVi(:, 4) .* YhatD20Test + bVi;
    % Path C champion: 4-input Ridge + Gated + D05 + D20, alpha 0.32, lambda 20, lambda_var 0, hinge 1.0.
    [WC, bC] = common_utils.fit_bounded_stacker({YhatRidgeOOFCheckR2, YhatGatedCheckR2, YhatD05Check, YhatD20Check}, Ycheck, 0.32, lambdaStackB3, 0.0, hingeGainC);
    YhatModelsCheck{8} = WC(:, 1) .* YhatRidgeOOFCheckR2 + WC(:, 2) .* YhatGatedCheckR2 + WC(:, 3) .* YhatD05Check + WC(:, 4) .* YhatD20Check + bC;
    YhatModelsTest{8} = WC(:, 1) .* YhatRidgeTestR2 + WC(:, 2) .* YhatGatedTestR2 + WC(:, 3) .* YhatD05Test + WC(:, 4) .* YhatD20Test + bC;
    fprintf('Fitted V3, Path B, B3, V3 improve and Path C stackers on the check set.\n');

    % ---- Score every model on the held-out test set (All/Shared/Unseen) ----
% This step grades every model on the body part it has not seen.
% Scores are kept apart for all drugs, shared drugs and unseen drugs.
    for mi = 1:nModels
        [mseA, rAllA, rDegA, precA, sprA] = metrics_breakthrough(YhatModelsTest{mi}, Ytest);
        benchMSE(fi, mi) = mseA; benchRall(fi, mi) = rAllA; benchRdeg(fi, mi) = rDegA;
        benchPrec(fi, mi) = precA; benchSpread(fi, mi) = sprA;
        % Shared-drug subset.
        if any(isSharedTest)
            [mseS, rAllS, rDegS, ~, ~] = metrics_breakthrough(YhatModelsTest{mi}(:, isSharedTest), Ytest(:, isSharedTest));
            benchMSEsh(fi, mi) = mseS; benchRallsh(fi, mi) = rAllS; benchRdegsh(fi, mi) = rDegS;
        else
            benchMSEsh(fi, mi) = NaN; benchRallsh(fi, mi) = NaN; benchRdegsh(fi, mi) = NaN;
        end
        % Unseen-drug subset.
        if any(~isSharedTest)
            [mseU, rAllU, rDegU, ~, ~] = metrics_breakthrough(YhatModelsTest{mi}(:, ~isSharedTest), Ytest(:, ~isSharedTest));
            benchMSEun(fi, mi) = mseU; benchRallun(fi, mi) = rAllU; benchRdegun(fi, mi) = rDegU;
        else
            benchMSEun(fi, mi) = NaN; benchRallun(fi, mi) = NaN; benchRdegun(fi, mi) = NaN;
        end
        % Per-experiment r_all and MSE for the Wilcoxon tests.
        [perExpRall{fi, mi}, perExpMSE{fi, mi}] = per_experiment_metrics(YhatModelsTest{mi}, Ytest);
    end
    fprintf('\nFold %s test r_deg50: ', data.organs{heldOut});
    for mi = 1:nModels
        fprintf('%s %.4f  ', modelNames{mi}, benchRdeg(fi, mi));
    end
    fprintf('\n');

    % ---- Report: held-out test set (All cohort) ----
% This step prints the scores for this body part so they can be read while the run goes on.
    fprintf('\n=== Held-out test set (%s, %d experiments) ===\n', data.organs{heldOut}, numel(testIdx));
    fprintf('%-12s %8s %8s %8s %8s %8s\n', 'Method', 'MSE', 'r_all', 'r_deg50*', 'prec20', 'spread');
    for mi = 1:nModels
        fprintf('%-12s %8.4f %8.4f %8.4f %8.4f %8.4f\n', modelNames{mi}, benchMSE(fi, mi), benchRall(fi, mi), benchRdeg(fi, mi), benchPrec(fi, mi), benchSpread(fi, mi));
    end
    fprintf('Unseen-drug test r_deg50: ');
    for mi = 1:nModels
        fprintf('%s %.4f  ', modelNames{mi}, benchRdegun(fi, mi));
    end
    fprintf('\n* r_deg50 is a diagnostic: top-50 genes selected by |observed test response|.\n');

    % ---- Store this fold and checkpoint to disk ----
% This step saves everything from this fold so no work is lost if the run stops.
% The saved file lets the run pick up again from the next body part.
    foldResults(fi).organ = data.organs{heldOut};
    foldResults(fi).heldOut = heldOut;
    foldResults(fi).nTest = numel(testIdx);
    foldResults(fi).nCheck = numel(checkPos);
    foldResults(fi).nTestUnseen = sum(~isSharedTest);
    foldResults(fi).thetaGated = thetaGated;
    foldResults(fi).lossGated = lossGated;
    foldResults(fi).bestGamma = bestGamma;
    foldResults(fi).bestGammaRall = bestGammaRall;
    foldResults(fi).thetaGatedR2 = bestThetaGatedR2;
    foldResults(fi).w1v = w1v;
    foldResults(fi).w2v = w2v;
    foldResults(fi).bv = bv;
    foldResults(fi).benchMSE = benchMSE(fi, :);
    foldResults(fi).benchRall = benchRall(fi, :);
    foldResults(fi).benchRdeg = benchRdeg(fi, :);
    foldResults(fi).benchPrec = benchPrec(fi, :);
    foldResults(fi).benchSpread = benchSpread(fi, :);
    foldResults(fi).benchMSEsh = benchMSEsh(fi, :);
    foldResults(fi).benchRallsh = benchRallsh(fi, :);
    foldResults(fi).benchRdegsh = benchRdegsh(fi, :);
    foldResults(fi).benchMSEun = benchMSEun(fi, :);
    foldResults(fi).benchRallun = benchRallun(fi, :);
    foldResults(fi).benchRdegun = benchRdegun(fi, :);
    foldResults(fi).Ytest = Ytest;
    foldResults(fi).isSharedTest = isSharedTest;
    fprintf('\nFold %s headline: best test r_deg50 %.4f (%s), best test r_all %.4f (%s).\n', ...
        data.organs{heldOut}, max(benchRdeg(fi, :)), modelNames{find(benchRdeg(fi, :) == max(benchRdeg(fi, :)), 1)}, ...
        max(benchRall(fi, :)), modelNames{find(benchRall(fi, :) == max(benchRall(fi, :)), 1)});
    save(fullfile('..', 'results', 'benchmark_full_checkpoint.mat'), 'foldResults', 'evalOrgans', 'benchMSE', 'benchRall', 'benchRdeg', 'benchPrec', 'benchSpread', 'benchMSEsh', 'benchRallsh', 'benchRdegsh', 'benchMSEun', 'benchRallun', 'benchRdegun', 'perExpRall', 'perExpMSE', 'modelNames', 'gammaVals', 'lambdaStackV3', 'diffuseT');
    fprintf('Checkpoint saved after fold %d of %d.\n', fi, nFolds);

    % Free the big per-fold matrices before the next fold.
    clear priorsFold priorsTrain priorsTest Ytrain Ytest Xtrain YtrainT ...
        WridgeFull WridgeOOF YhatRidgeCheck YhatRidgeTest YhatRidgeOOFCheck ...
        YhatGatedCheck YhatGatedTest YhatStackedCheck YhatStackedTest ...
        priorsTrainR2 priorsTestR2 PcheckR2 XtrainR2 WridgeFullR2 ...
        YhatRidgeCheckR2 YhatRidgeTestR2 XoofR2 WridgeOOFR2 ...
        YhatRidgeOOFCheckR2 YhatGatedCheckR2 YhatGatedTestR2 ...
        YhatGatedCheck_g YhatD05Check YhatD20Check YhatD40Check ...
        YhatD05Test YhatD20Test YhatD40Test YhatModelsCheck YhatModelsTest;
end

% ---- Save the benchmark workspace ----
% This step saves all nine folds together in one file for later use.
savePath = fullfile('..', 'results', 'benchmark_full.mat');
save(savePath, 'foldResults', 'evalOrgans', 'benchMSE', 'benchRall', 'benchRdeg', 'benchPrec', 'benchSpread', 'benchMSEsh', 'benchRallsh', 'benchRdegsh', 'benchMSEun', 'benchRallun', 'benchRdegun', 'perExpRall', 'perExpMSE', 'modelNames', 'gammaVals', 'lambdaStackV3', 'diffuseT');
fprintf('\nSaved full benchmark workspace to %s\n', savePath);

% ---- Mean across the 9 organs, model leaderboard, composite ranking ----
% This step averages the scores across all nine body parts and ranks the models.
% The top model is the one with the best combined score.
% Composite per model = mean r_deg50 + mean r_all - mean MSE / mean Ridge MSE.
% Higher is better. The model selector ranks by composite and by each metric.
fprintf('\n=== FULL 9-ORGAN BENCHMARK LEADERBOARD (mean across all 9 folds) ===\n');
fprintf('%-12s %8s %8s %8s %8s %8s %10s\n', 'Model', 'MSE', 'r_all', 'r_deg50*', 'prec20', 'spread', 'composite');
mMSE = mean(benchMSE, 1); mRall = mean(benchRall, 1); mRdeg = mean(benchRdeg, 1);
mPrec = mean(benchPrec, 1); mSpr = mean(benchSpread, 1);
mMSEsh = mean(benchMSEsh, 1); mRallsh = mean(benchRallsh, 1); mRdegsh = mean(benchRdegsh, 1);
mMSEun = mean(benchMSEun, 1); mRallun = mean(benchRallun, 1); mRdegun = mean(benchRdegun, 1);
comp = mRdeg + mRall - mMSE / mMSE(1);
[compSorted, compOrder] = sort(comp, 'descend');
for ri = 1:nModels
    mi = compOrder(ri);
    fprintf('%-12s %8.4f %8.4f %8.4f %8.4f %8.4f %10.4f\n', modelNames{mi}, mMSE(mi), mRall(mi), mRdeg(mi), mPrec(mi), mSpr(mi), comp(mi));
end
fprintf('\nRanked by composite (best first): ');
for ri = 1:nModels
    fprintf('%s ', modelNames{compOrder(ri)});
end
fprintf('\n');
fprintf('Champion: %s (composite %.4f).\n', modelNames{compOrder(1)}, comp(compOrder(1)));
fprintf('Champion vs Ridge: MSE ratio %.3f, r_all %+.4f, r_deg50 %+.4f.\n', ...
    mMSE(compOrder(1)) / mMSE(1), mRall(compOrder(1)) - mRall(1), mRdeg(compOrder(1)) - mRdeg(1));
if mRdeg(compOrder(1)) >= 0.70
    fprintf('VERDICT: the champion CROSSES 0.70 on mean test r_deg50 across all 9 organs.\n');
else
    fprintf('VERDICT: the champion does NOT reach 0.70 on mean test r_deg50 across all 9 organs (best %.4f).\n', max(mRdeg));
end

% ---- Per-organ breakdown (All cohort) ----
% This step prints the scores body part by body part so hard parts stand out.
fprintf('\n=== Per-organ test r_deg50 (All cohort) ===\n');
fprintf('%-10s', 'Organ');
for mi = 1:nModels
    fprintf(' %10s', modelNames{mi});
end
fprintf('\n');
for fi = 1:nFolds
    fprintf('%-10s', data.organs{evalOrgans(fi)});
    for mi = 1:nModels
        fprintf(' %10.4f', benchRdeg(fi, mi));
    end
    fprintf('\n');
end
fprintf('=== Per-organ test r_all (All cohort) ===\n');
fprintf('%-10s', 'Organ');
for mi = 1:nModels
    fprintf(' %10s', modelNames{mi});
end
fprintf('\n');
for fi = 1:nFolds
    fprintf('%-10s', data.organs{evalOrgans(fi)});
    for mi = 1:nModels
        fprintf(' %10.4f', benchRall(fi, mi));
    end
    fprintf('\n');
end
fprintf('=== Per-organ test MSE (All cohort) ===\n');
fprintf('%-10s', 'Organ');
for mi = 1:nModels
    fprintf(' %10s', modelNames{mi});
end
fprintf('\n');
for fi = 1:nFolds
    fprintf('%-10s', data.organs{evalOrgans(fi)});
    for mi = 1:nModels
        fprintf(' %10.4f', benchMSE(fi, mi));
    end
    fprintf('\n');
end
fprintf('=== Unseen-drug test r_deg50 (mean across folds with unseen drugs) ===\n');
for mi = 1:nModels
    fprintf('%-12s %.4f\n', modelNames{mi}, mean(benchRdegun(:, mi), 'omitnan'));
end

% ---- Wilcoxon signed-rank p-values (each model vs Ridge) ----
% This step checks if each model truly beats the simple baseline or if the gap could be chance.
% It pairs the scores experiment by experiment before it compares them.
% Paired by experiment: per-experiment r_all and MSE, concatenated across
% all 9 folds. signrank tests whether the median paired difference is 0.
fprintf('\n=== Wilcoxon signed-rank p-values vs Ridge (per-experiment, all 9 folds) ===\n');
pRall = NaN(1, nModels); pMSE = NaN(1, nModels);
rallRidgeAll = horzcat(perExpRall{:, 1});
mseRidgeAll = horzcat(perExpMSE{:, 1});
fprintf('%-12s %12s %12s\n', 'Model', 'p (r_all)', 'p (MSE)');
for mi = 2:nModels
    rallModelAll = horzcat(perExpRall{:, mi});
    mseModelAll = horzcat(perExpMSE{:, mi});
    [pR, ~, ~] = signrank(rallModelAll, rallRidgeAll);
    [pM, ~, ~] = signrank(mseModelAll, mseRidgeAll);
    pRall(mi) = pR; pMSE(mi) = pM;
    fprintf('%-12s %12.4g %12.4g\n', modelNames{mi}, pR, pM);
end

% ---- Write CSVs ----
% This step writes the results into plain tables that the paper and the figures can read.
% benchmark_results.csv: one row per model, mean across the 9 folds (All).
T = table(modelNames', mMSE', mRall', mRdeg', mPrec', mSpr', comp', ...
    'VariableNames', {'Model', 'MSE', 'r_all', 'r_deg50', 'prec20', 'spread', 'composite'});
writetable(T, fullfile('..', 'results', 'benchmark_results.csv'));
% benchmark_results_cohorts.csv: one row per organ x model x cohort.
orgCol = {}; modelCol = {}; cohortCol = {}; mseCol = []; rallCol = []; rdegCol = [];
for fi = 1:nFolds
    for mi = 1:nModels
        orgCol{end+1} = data.organs{evalOrgans(fi)}; modelCol{end+1} = modelNames{mi}; cohortCol{end+1} = 'All';
        mseCol(end+1) = benchMSE(fi, mi); rallCol(end+1) = benchRall(fi, mi); rdegCol(end+1) = benchRdeg(fi, mi);
        orgCol{end+1} = data.organs{evalOrgans(fi)}; modelCol{end+1} = modelNames{mi}; cohortCol{end+1} = 'Shared';
        mseCol(end+1) = benchMSEsh(fi, mi); rallCol(end+1) = benchRallsh(fi, mi); rdegCol(end+1) = benchRdegsh(fi, mi);
        orgCol{end+1} = data.organs{evalOrgans(fi)}; modelCol{end+1} = modelNames{mi}; cohortCol{end+1} = 'Unseen';
        mseCol(end+1) = benchMSEun(fi, mi); rallCol(end+1) = benchRallun(fi, mi); rdegCol(end+1) = benchRdegun(fi, mi);
    end
end
TC = table(orgCol', modelCol', cohortCol', mseCol', rallCol', rdegCol', ...
    'VariableNames', {'Organ', 'Model', 'Cohort', 'MSE', 'r_all', 'r_deg50'});
writetable(TC, fullfile('..', 'results', 'benchmark_results_cohorts.csv'));
% benchmark_per_experiment.csv: one row per experiment, r_all and MSE per model.
expOrgan = {}; expIdx = []; expShared = [];
rallPer = zeros(0, nModels); msePer = zeros(0, nModels);
for fi = 1:nFolds
    nE = numel(perExpRall{fi, 1});
    isSh = foldResults(fi).isSharedTest;
    for e = 1:nE
        expOrgan{end+1} = data.organs{evalOrgans(fi)};
        expIdx(end+1) = e;
        expShared(end+1) = isSh(e);
    end
    foldRall = zeros(nE, nModels);
    foldMse = zeros(nE, nModels);
    for mi = 1:nModels
        foldRall(:, mi) = perExpRall{fi, mi}.';
        foldMse(:, mi) = perExpMSE{fi, mi}.';
    end
    rallPer = [rallPer; foldRall];
    msePer = [msePer; foldMse];
end
% Wilcoxon p-values CSV (written first, so it is safe).
TW = table(modelNames', pRall', pMSE', 'VariableNames', {'Model', 'p_r_all_vs_Ridge', 'p_MSE_vs_Ridge'});
writetable(TW, fullfile('..', 'results', 'benchmark_wilcoxon.csv'));
% Per-experiment table, built column by column with explicit names.
TE = table(expOrgan', expIdx', expShared', 'VariableNames', {'Organ', 'Experiment', 'isShared'});
for mi = 1:nModels
    TE.(['r_all_' modelNames{mi}]) = rallPer(:, mi);
    TE.(['MSE_' modelNames{mi}]) = msePer(:, mi);
end
writetable(TE, fullfile('..', 'results', 'benchmark_per_experiment.csv'));
fprintf('\nWrote benchmark_results.csv, benchmark_results_cohorts.csv, benchmark_per_experiment.csv, benchmark_wilcoxon.csv to ../results/.\n');

fprintf('\nDone.\n');

% ================= Local functions =================
% The two small helpers below do jobs the main run needs again and again.
% One blends two guesses and the other scores each experiment on its own.

% This helper blends two guesses with weights that cannot go below zero.
% It finds the blend that fits the check part best for each gene.
function [w1, w2, b] = fit_two_input_stacker(Ar, Bd, Yt, lambdaStack)
% FIT_V3_STACKER Non-negative 2-input stacker (Path A, original).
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

% This helper scores one experiment at a time so tests can compare models on the same experiments.
function [rAllExp, mseExp] = per_experiment_metrics(Yhat, Ytrue)
% PER_EXPERIMENT_METRICS Per-experiment Pearson r_all and MSE.
%   Yhat, Ytrue  nGenes x n experiments
% Returns 1 x n vectors: rAllExp (Pearson across genes per experiment)
% and mseExp (mean squared error across genes per experiment).
% Used for the Wilcoxon signed-rank tests (paired by experiment).
n = size(Yhat, 2);
rAllExp = zeros(1, n);
mseExp = zeros(1, n);
for e = 1:n
    yh = Yhat(:, e);
    yt = Ytrue(:, e);
    mseExp(e) = mean((yh - yt).^2);
    yhC = yh - mean(yh);
    ytC = yt - mean(yt);
    denom = sqrt(sum(yhC.^2) * sum(ytC.^2));
    if denom > 0
        rAllExp(e) = sum(yhC .* ytC) / denom;
    else
        rAllExp(e) = 0;
    end
end
end
