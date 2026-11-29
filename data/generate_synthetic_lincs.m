% This file makes fake drug data that looks like real lab data so the method can be tested.
% The true answers are known in advance so we can check if the method finds them back.
% generate_synthetic_lincs.m
% Creates realistic synthetic versions of the 4 standardized CSV files
% for Context-Conditioned Spectral Graph Diffusion.
%
% Outputs in data_synthetic/ (created next to this script if missing):
%   adj_978.csv                  978 x 978 symmetric STRING-like adjacency
%   baseline_cells.csv           978 x 9   normalized baseline expression
%   perturbation_responses.csv   978 x 450 ground-truth Z-score responses
%   metadata.csv                 450 rows, Exp_ID,Drug_ID,Cell_Line,Cell_Idx,Organ_System
%   ground_truth_params.txt      true parameters used to generate responses
%
% Ground truth dynamics:
%   Wc = A .* ((xc + eps) * (xc + eps)') .^ gamma
%   Lc = I - Dc^(-1/2) * Wc * Dc^(-1/2)
%   y  = (sum_k alpha_k * exp(-t_k * Lc)) * s_d + beta * s_d + noise
% with gamma = 1.0, t = [0.3, 1.5, 4.0], alpha = [0.5, 0.3, 0.2], beta = 0.3.
% s_d is a sparse drug target vector. This is the exact forward model
% that train_diffusion_params.m must recover in Stage 2.
%
% Tested logic uses rng, eig, writematrix, writetable, randn, randperm.
% Runs in seconds on MATLAB Online.
% Run from this folder:  >> generate_synthetic_lincs

clear; clc;

rng(42);  % fixed seed so results are reproducible

%% Parameters
% These numbers set the size of the fake data and the true values hidden inside it.
% The test later tries to find those true values back.
% Ground-truth parameters and experiment layout.
% These values define the data the benchmark must later recover, so fitted values can be checked against known truth.
nGenes  = 978;
cellLines = {'A549','MCF7','PC3','HL60','A375','HEPG2','HT29','HA1E','NPC'};
organs    = {'Lung','Breast','Prostate','Blood','Skin','Liver','Colon','Kidney','Brain'};
nCells = numel(cellLines);
nDrugs = 50;
nExp   = nDrugs * nCells;  % 450 experiments, every drug in every cell line

gammaTrue = 1.0;
tTrue     = [0.3, 1.5, 4.0];
alphaTrue = [0.5, 0.3, 0.2];
betaTrue  = 0.3;
epsVal    = 1e-4;
noiseSD   = 0.15;

outDir = fullfile(fileparts(mfilename('fullpath')), '..', 'data_synthetic');
if ~exist(outDir, 'dir')
    mkdir(outDir);
end

fprintf('Generating synthetic LINCS data: %d genes, %d cell lines, %d drugs, %d experiments\n', ...
    nGenes, nCells, nDrugs, nExp);

%% 1. STRING-like adjacency A, 978 x 978
% This step builds the map of which genes are linked to which other genes.
% Genes with many links act as hubs just like in real gene networks.
% A sparse, hub-like protein interaction network.
% Hub genes carry more edges, as in real interaction data, and the weights stand in for STRING scores scaled to the unit interval.
% Hub genes get higher connection probability, mimicking real PPI degree
% heterogeneity. Edge weights are in [0.7, 1.0] before symmetrization,
% matching the STRING combined_score >= 700 filter scaled to [0, 1].

hubScore = rand(nGenes, 1).^3;          % few strong hubs, many weak nodes
hubScore = hubScore / max(hubScore);
probMat = 0.004 + 0.05 * (hubScore * hubScore.');  % outer product of hubness
probMat = min(probMat, 0.12);

R = rand(nGenes, nGenes);
A = zeros(nGenes, nGenes);
mask = (R < probMat) & ~eye(nGenes);
A(mask) = 0.7 + 0.3 * rand(nnz(mask), 1);
A = max(A, A.');                          % symmetrize
A(1:nGenes+1:end) = 0;                    % zero diagonal
A = min(max(A, 0), 1);

fprintf('Adjacency: %d edges, density %.3f%%, mean degree %.1f\n', ...
    nnz(A)/2, 100*nnz(A)/(nGenes*nGenes), mean(sum(A > 0, 2)));

%% 2. Baseline expression, 978 x 9, min-max normalized to [0, 1] per line
% Tissue-specific baseline expression per cell line.
% Each line silences a random share of genes, which is what makes the gated wiring differ from one tissue to the next.
% Log-normal expression plus tissue-specific silencing: each line silences
% a random 15% of genes to near zero, which is what gates diffusion.

baseline = zeros(nGenes, nCells);
for c = 1:nCells
    x = exp(0.5 * randn(nGenes, 1) + 0.2 * randn);  % log-normal bulk
    silent = randperm(nGenes, round(0.15 * nGenes));
    x(silent) = 0.02 * rand(numel(silent), 1);
    x = (x - min(x)) / (max(x) - min(x) + 1e-12);
    baseline(:, c) = x;
end

%% 3. Tissue eigendecompositions, one per cell line
% This step works out the wiring for each cell line once so it can be reused for every drug.
% One spectral decomposition per cell line.
% The Laplacian depends only on the gate and the cell line, so it is decomposed once here and reused for every drug.
% Lc depends only on gamma and cell line, so eigendecompose once here
% and reuse it for every drug. This mirrors compute_tissue_eigendecomp.m.

Vcell = cell(1, nCells);
Lcell = cell(1, nCells);
for c = 1:nCells
    xc = baseline(:, c);
    Wc = A .* ((xc + epsVal) * (xc + epsVal).').^gammaTrue;
    dc = sum(Wc, 2) + 1e-8;
    Dm12 = diag(1 ./ sqrt(dc));
    Lc = eye(nGenes) - Dm12 * Wc * Dm12;
    Lc = (Lc + Lc.') / 2;  % enforce symmetry against roundoff
    [Vc, DcEig] = eig(Lc);
    Vcell{c} = real(Vc);
    Lcell{c} = real(diag(DcEig));
    fprintf('Cell %s (%s): eig range [%.4f, %.4f]\n', ...
        cellLines{c}, organs{c}, min(Lcell{c}), max(Lcell{c}));
end

%% 4. Drug target vectors and diffused responses, 978 x 450
% Sparse drug target vectors spread by diffusion.
% Each drug perturbs a small target set, and the gated operator spreads that signal across the network before noise is added.
% Each drug hits 15 to 25 target genes with Z-score-like effects in
% [-4, -2] U [2, 4]. Diffusion spreads that signal through the gated
% graph, then Gaussian noise is added.

responses = zeros(nGenes, nExp);
drugIDs = strings(nExp, 1);
cellLineCol = strings(nExp, 1);
cellIdxCol = zeros(nExp, 1);
organCol = strings(nExp, 1);
expIDs = strings(nExp, 1);

idx = 0;
% Give each drug its own response pattern across the landmark genes.
for d = 1:nDrugs
    nTargets = randi([15, 25]);
    targets = randperm(nGenes, nTargets);
    s = zeros(nGenes, 1);
    signs = 2 * (rand(nTargets, 1) > 0.5) - 1;
    s(targets) = signs .* (2 + 2 * rand(nTargets, 1));

% Build the response of this drug in each cell line.
    for c = 1:nCells
        idx = idx + 1;
        Vc = Vcell{c};
        lam = Lcell{c};
        % exp(-t*Lc) * s via spectral form: V * (exp(-t*lam) .* (V' * s))
        Vs = Vc.' * s;
        y = betaTrue * s;
        for k = 1:3
            y = y + alphaTrue(k) * (Vc * (exp(-tTrue(k) * lam) .* Vs));
        end
        y = y + noiseSD * randn(nGenes, 1);
        responses(:, idx) = y;

        expIDs(idx) = sprintf('EXP%04d', idx);
        drugIDs(idx) = sprintf('DRUG%02d', d);
        cellLineCol(idx) = cellLines{c};
        cellIdxCol(idx) = c;
        organCol(idx) = organs{c};
    end
end

%% 5. Write the 4 standardized CSV files
% This step saves the four tables and the true values to files for the test to read.
% The four standard files and the ground truth.
% These files match the pipeline schema exactly, so the same loader and benchmark run unchanged on synthetic and real data.
writematrix(A, fullfile(outDir, 'adj_978.csv'));
writematrix(baseline, fullfile(outDir, 'baseline_cells.csv'));
writematrix(responses, fullfile(outDir, 'perturbation_responses.csv'));

meta = table(expIDs, drugIDs, cellLineCol, cellIdxCol, organCol, ...
    'VariableNames', {'Exp_ID','Drug_ID','Cell_Line','Cell_Idx','Organ_System'});
writetable(meta, fullfile(outDir, 'metadata.csv'));

% Ground truth for Stage 2 validation
fid = fopen(fullfile(outDir, 'ground_truth_params.txt'), 'w');
fprintf(fid, 'gamma_true = %.4f\n', gammaTrue);
fprintf(fid, 't_true = [%.4f, %.4f, %.4f]\n', tTrue(1), tTrue(2), tTrue(3));
fprintf(fid, 'alpha_true = [%.4f, %.4f, %.4f]\n', alphaTrue(1), alphaTrue(2), alphaTrue(3));
fprintf(fid, 'beta_true = %.4f\n', betaTrue);
fprintf(fid, 'noise_sd = %.4f\n', noiseSD);
fprintf(fid, 'n_genes = %d\n', nGenes);
fprintf(fid, 'n_cells = %d\n', nCells);
fprintf(fid, 'n_drugs = %d\n', nDrugs);
fprintf(fid, 'n_experiments = %d\n', nExp);
fclose(fid);

%% 6. Sanity checks printed for the user
% Printed checks that the data look as intended.
% The checks confirm the response scale and that one drug gives related but distinct signatures in two tissues.
fprintf('\nWrote 4 files to %s\n', outDir);
fprintf('responses: mean %.3f, sd %.3f, range [%.2f, %.2f]\n', ...
    mean(responses(:)), std(responses(:)), min(responses(:)), max(responses(:)));
fprintf('baseline: mean %.3f, fraction < 0.05 is %.3f\n', ...
    mean(baseline(:)), mean(baseline(:) < 0.05));
% Quick leakage-free check: same drug in two tissues should correlate
% but not be identical, because gating changes the graph.
% Pearson value computed from scratch.
a12 = responses(:, 1) - mean(responses(:, 1));
b12 = responses(:, 2) - mean(responses(:, 2));
r12 = sum(a12 .* b12) / (sqrt(sum(a12 .^ 2)) * sqrt(sum(b12 .^ 2)));
fprintf('Same drug DRUG01 in A549 vs MCF7: Pearson r = %.3f (expect 0.3 to 0.8)\n', r12);
fprintf('Done. Next: run load_and_validate_data.m on data_synthetic/.\n');
