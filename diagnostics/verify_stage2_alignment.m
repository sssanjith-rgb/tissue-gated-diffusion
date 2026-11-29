% This file checks that the three parts of the data were stitched together in the right order.
% It matters because every later result depends on the rows lining up with the right experiments.
%
% verify_stage2_alignment.m
% Stage 2 alignment check: prints order-sensitive boundary fingerprints
% of the stitched response matrix, the metadata counts, and the
% prior-coverage audit (shared-drug vs unseen-drug) per organ.
% Run from the scripts folder. It loads the data with
% load_and_validate_data, which stacks the three 326-row parts
% vertically in part1, part2, part3 order.
%
% Reference fingerprints, computed 2026-11-26 from the original single
% perturbation_responses.csv (978 x 69563) on the local machine:
%   row 1:   first5 [-0.268531 -0.142923 1.149362 0.579900 -0.338400], sum 6775.673085
%   row 326: first5 [0.657127 0.002994 -0.027185 -0.877550 0.000000], sum -7183.890861
%   row 327: first5 [-0.770095 0.474059 -0.547421 0.080750 -0.267067], sum -13954.290651
%   row 652: first5 [-1.064099 -0.480239 -0.031821 -0.490900 0.428600], sum 4120.211985
%   row 653: first5 [-0.963437 0.229342 -0.686630 0.935100 0.003500], sum -19515.329808
%   row 978: first5 [0.322051 -0.265895 0.464569 0.089300 -0.234833], sum -10618.920708
% If the printed values match these, the three parts are the correct row
% blocks in the correct order with the correct column order, and the
% stitched matrix is the same data as the original single file.

clear; clc;
% This line wipes the workspace clean, so old numbers cannot mix into this run.

dataDir = '../data_real';
% Load the real data and check the shapes and values line up.
% This line loads the real data and makes sure its shape is right before anything is checked.
data = load_and_validate_data(dataDir);
% This line loads the real drug response data, so the script has something to work on.

% The lines below print a fingerprint of six rows, so the stitching can be checked against the known values.
fprintf('\n=== Stage 2 boundary fingerprints (stitched Y, 978 x 69563) ===\n');
bRows = [1, 326, 327, 652, 653, 978];
for k = 1:numel(bRows)
    r = bRows(k);
    fprintf('row %d: first5 [%.6f %.6f %.6f %.6f %.6f] mid %.6f last %.6f sum %.6f\n', ...
        r, data.Y(r, 1), data.Y(r, 2), data.Y(r, 3), data.Y(r, 4), data.Y(r, 5), ...
        data.Y(r, 34782), data.Y(r, end), sum(data.Y(r, :)));
end

fprintf('\nMetadata rows %d, unique Exp_ID %d, drugs %d, cells %d, organs %d\n', ...
    height(data.meta), numel(unique(string(data.meta.Exp_ID))), ...
    numel(data.drugIDs), data.nCells, numel(data.organs));

% Prior coverage audit: for each held-out organ, how many of its test
% experiments belong to a drug that also appears in another organ
% (shared-drug, so the prior exists) versus a drug seen only in that
% organ (unseen-drug, so the prior is a zero vector).
% This part counts, for each organ, how many test runs come from drugs seen elsewhere and how many come from drugs seen only there.
[~, drugNum] = ismember(data.drugIDsAll, data.drugIDs);
drugOrganCount = accumarray([drugNum, data.organIdx], 1, ...
    [numel(data.drugIDs), numel(data.organs)]);
drugShared = sum(drugOrganCount > 0, 2) > 1;
expShared = drugShared(drugNum);

fprintf('\n=== Prior coverage per held-out organ ===\n');
for oi = 1:numel(data.organs)
    testIdx = find(data.organIdx == oi);
    sharedExp = sum(expShared(testIdx));
    unseenExp = numel(testIdx) - sharedExp;
    testDrugs = unique(drugNum(testIdx));
    sharedDrugs = sum(drugShared(testDrugs));
    unseenDrugs = numel(testDrugs) - sharedDrugs;
    fprintf('%s: test exps %d (shared-drug %d, unseen-drug %d); test drugs %d (shared %d, unseen %d)\n', ...
        data.organs{oi}, numel(testIdx), sharedExp, unseenExp, ...
        numel(testDrugs), sharedDrugs, unseenDrugs);
end
fprintf('Done. Compare the fingerprints with the reference values in the header.\n');
