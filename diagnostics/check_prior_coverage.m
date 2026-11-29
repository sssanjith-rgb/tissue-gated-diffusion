% This file counts how many test cases have a starting guess and how many start from zero.
% It matters because cases with no starting guess are much harder to predict well.
% check_prior_coverage.m
% Phase 1 Step 1: audit prior coverage across all 9 folds.
% Quantifies, for each held-out organ, how many test experiments
% belong to a Shared-Drug (drug appears in at least one other organ,
% so the leakage-free prior exists) versus an Unseen-Drug (drug
% appears only in the held-out organ, so the prior is a zero vector).
% Run from the scripts folder. Saves results/prior_coverage_audit.csv
% and prints the overall unseen-drug fraction, which is the share of
% the test set where the model starts from a zero prior.
%
% This reuses the drug-by-organ count logic from
% verify_stage2_alignment.m, so the numbers match the Stage 2 audit.

clear; clc;

% This part loads the real data and makes a folder for the results if it is missing.
% Loading first keeps every count below working from the same data.
dataDir = '../data_real';
data = load_and_validate_data(dataDir);
resultsDir = '../results';
if ~exist(resultsDir, 'dir')
    mkdir(resultsDir);
end

% This part counts how often each drug shows up in each organ.
% That count tells us which drugs are shared and which are seen only once.
% Drug-by-organ experiment counts.
[~, drugNum] = ismember(data.drugIDsAll, data.drugIDs);
drugOrganCount = accumarray([drugNum, data.organIdx], 1, ...
    [numel(data.drugIDs), numel(data.organs)]);
drugShared = sum(drugOrganCount > 0, 2) > 1;
expShared = drugShared(drugNum);

nOrgans = numel(data.organs);
outOrgan = strings(nOrgans + 1, 1);
outNTest = zeros(nOrgans + 1, 1);
outSharedExp = zeros(nOrgans + 1, 1);
outUnseenExp = zeros(nOrgans + 1, 1);
outUnseenFrac = zeros(nOrgans + 1, 1);
outNDrugs = zeros(nOrgans + 1, 1);
outSharedDrugs = zeros(nOrgans + 1, 1);
outUnseenDrugs = zeros(nOrgans + 1, 1);

fprintf('\n=== Prior coverage audit, all %d folds ===\n', nOrgans);
fprintf('%-10s %8s %8s %8s %8s %8s %8s %8s\n', ...
    'Organ', 'n_test', 'shared', 'unseen', 'unseen%', ...
    'n_drugs', 'shared', 'unseen');

totalTest = 0;
totalSharedExp = 0;
totalUnseenExp = 0;
totalDrugs = 0;
totalSharedDrugs = 0;
totalUnseenDrugs = 0;

% This part goes through each organ in turn and counts its shared and unseen cases.
% It also counts the drugs in each group so the gap can be seen organ by organ.
% Check each organ in turn and print how many of its experiments have a prior.
for oi = 1:nOrgans
    testIdx = find(data.organIdx == oi);
    sharedExp = sum(expShared(testIdx));
    unseenExp = numel(testIdx) - sharedExp;
    testDrugs = unique(drugNum(testIdx));
    sharedDrugs = sum(drugShared(testDrugs));
    unseenDrugs = numel(testDrugs) - sharedDrugs;
    unseenFrac = unseenExp / numel(testIdx);

    outOrgan(oi) = string(data.organs{oi});
    outNTest(oi) = numel(testIdx);
    outSharedExp(oi) = sharedExp;
    outUnseenExp(oi) = unseenExp;
    outUnseenFrac(oi) = unseenFrac;
    outNDrugs(oi) = numel(testDrugs);
    outSharedDrugs(oi) = sharedDrugs;
    outUnseenDrugs(oi) = unseenDrugs;

    totalTest = totalTest + numel(testIdx);
    totalSharedExp = totalSharedExp + sharedExp;
    totalUnseenExp = totalUnseenExp + unseenExp;
    totalDrugs = totalDrugs + numel(testDrugs);
    totalSharedDrugs = totalSharedDrugs + sharedDrugs;
    totalUnseenDrugs = totalUnseenDrugs + unseenDrugs;

    fprintf('%-10s %8d %8d %8d %7.2f%% %8d %8d %8d\n', ...
        data.organs{oi}, numel(testIdx), sharedExp, unseenExp, ...
        100 * unseenFrac, numel(testDrugs), sharedDrugs, unseenDrugs);
end

% This part adds up the counts across all organs into one overall share.
% The overall share shows how much of the whole test set starts from zero.
overallUnseenFrac = totalUnseenExp / totalTest;
outOrgan(nOrgans + 1) = "OVERALL";
outNTest(nOrgans + 1) = totalTest;
outSharedExp(nOrgans + 1) = totalSharedExp;
outUnseenExp(nOrgans + 1) = totalUnseenExp;
outUnseenFrac(nOrgans + 1) = overallUnseenFrac;
outNDrugs(nOrgans + 1) = totalDrugs;
outSharedDrugs(nOrgans + 1) = totalSharedDrugs;
outUnseenDrugs(nOrgans + 1) = totalUnseenDrugs;

fprintf('%-10s %8d %8d %8d %7.2f%% %8d %8d %8d\n', ...
    'OVERALL', totalTest, totalSharedExp, totalUnseenExp, ...
    100 * overallUnseenFrac, totalDrugs, totalSharedDrugs, totalUnseenDrugs);
fprintf('\nOverall unseen-drug share of the test set: %.2f%% (%d of %d experiments start from a zero prior).\n', ...
    100 * overallUnseenFrac, totalUnseenExp, totalTest);
fprintf('Shared-drug experiments are the true zero-shot tissue-transfer test; unseen-drug experiments measure the zero-prior fallback.\n');

% This part puts all the counts into a table and saves it to a file.
% Saving the table keeps the audit so it can be checked again later.
auditTable = table(outOrgan, outNTest, outSharedExp, outUnseenExp, ...
    outUnseenFrac, outNDrugs, outSharedDrugs, outUnseenDrugs, ...
    'VariableNames', {'Organ', 'n_test_exps', 'shared_exps', ...
    'unseen_exps', 'unseen_frac', 'n_test_drugs', 'shared_drugs', ...
    'unseen_drugs'});
writetable(auditTable, fullfile(resultsDir, 'prior_coverage_audit.csv'));
fprintf('Saved %s with %d rows\n', ...
    fullfile(resultsDir, 'prior_coverage_audit.csv'), height(auditTable));
fprintf('Done.\n');
