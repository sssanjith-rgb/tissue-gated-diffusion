% This file checks whether the genes the model flags most fall inside known biology pathways.
% It matters because a model that only fits numbers could still point at genes with no shared biology.
function enrichTable = pathway_enrichment_validation(data, resultsInput, geneSymbols)
%PATHWAY_ENRICHMENT_VALIDATION Pathway enrichment of the gated predictions.
%   enrichTable = pathway_enrichment_validation(data, resultsInput, geneSymbols)
%   checks whether the genes the gated model predicts as most changed
%   in each held-out organ fall inside known biological pathways more
%   often than chance would allow. A model that only fits numbers
%   could win the benchmark while predicting genes with no shared
%   biology; this check asks whether the winning predictions point at
%   real drug and cancer signalling instead.
%
%   For each held-out organ, the gated predictions are rebuilt from
%   the fitted thetas stored in the benchmark results, the mean
%   absolute predicted value is computed per gene across the organ's
%   test experiments, and the 50 genes with the largest values are
%   taken as that organ's predicted differential set. Each set is then
%   compared with 8 reference pathway gene sets, which are simplified
%   landmark-gene subsets of KEGG and Reactome cancer and drug
%   signalling pathways. Every pathway member listed below was
%   checked against the 978 LINCS L1000 landmark genes, so each set
%   contains only genes the data can actually measure.
%
%   Overlap is scored two ways. The Jaccard coefficient is the size
%   of the intersection divided by the size of the union, so it runs
%   from 0 for no shared genes to 1 for identical sets. The p value
%   is the hypergeometric tail probability
%     p = 1 - sum_{i=0}^{k-1} C(K,i) C(N-K,n-i) / C(N,n)
%   with N = 978 landmark genes, K = pathway genes present in the
%   landmark list, n = 50 predicted genes, and k = overlap. It is the
%   probability that a random draw of 50 genes would overlap the
%   pathway at least this much. Binomial coefficients are evaluated
%   in log space with gammaln, so the computation stays finite for
%   large factorials. P values are raw tail probabilities, not
%   corrected for the number of pathways tested.
%
%   Inputs:
%     data          struct from load_and_validate_data, with fields A,
%                   baseline, Y, organIdx, organs, cellIdx, nGenes
%     resultsInput  table read from benchmark_results.csv, or a file
%                   path to it. Rows with Method 'Gated' carry one
%                   fitted theta per held-out organ, which is what lets
%                   the predictions be rebuilt here.
%     geneSymbols   978 by 1 cell array of landmark gene symbols, in
%                   the same order as the rows of data.Y. The length
%                   is checked and the function stops with a clear
%                   error when it is not equal to the number of genes.
%
%   Output:
%     enrichTable   table with one row per organ per pathway: Organ,
%                   Pathway, Overlap_k, Pathway_Size_K, Jaccard,
%                   P_Value, MinusLog10P. The same table is saved as
%                   ../results/pathway_enrichment_results.csv in the
%                   results folder.
%
%   Example:
%     enrich = pathway_enrichment_validation(data, '../results/benchmark_results.csv', geneSymbols);

% Reference pathway gene sets, simplified landmark-gene subsets of
% KEGG and Reactome cancer and drug signalling pathways. Every gene
% listed here is one of the 978 LINCS L1000 landmark genes, checked
% against GSE92742_Broad_LINCS_gene_info.txt.
% The known pathways below are the yardstick, so each predicted set can be judged against real biology.
pathwayNames = {'MAPK signaling', 'PI3K-Akt signaling', 'p53 signaling', ...
    'Apoptosis', 'Cell cycle', 'DNA repair', 'Focal adhesion', 'Wnt signaling'};
pathwayGenes = {
    {'MAPK9', 'MAPK13', 'MAP2K5', 'MAP3K4', 'MAPKAPK2', 'MAPKAPK3', ...
     'DUSP3', 'DUSP4', 'DUSP6', 'FOS', 'JUN', 'EGR1', 'ETS1', 'SHC1', 'NRAS'}, ...
    {'PIK3CA', 'PIK3C2B', 'PIK3C3', 'PIK3R3', 'PIK3R4', 'AKT1', ...
     'FOXO3', 'FOXO4', 'RPS6KA1', 'RPS6', 'EIF4EBP1', 'EIF4G1'}, ...
    {'TP53', 'CDKN1A', 'CDKN2A', 'CDKN1B', 'GADD45A', 'GADD45B', ...
     'PMAIP1', 'BAX', 'CHEK1', 'CHEK2', 'SESN1', 'TP53BP1'}, ...
    {'BAX', 'BCL2', 'BID', 'BAD', 'CYCS', 'CASP2', 'CASP3', 'CASP7', ...
     'CASP10', 'FAS', 'BIRC2', 'BIRC5', 'TNFRSF21'}, ...
    {'CCND1', 'CCND3', 'CCNA2', 'CCNB1', 'CCNE2', 'CDK1', 'CDK2', ...
     'CDK4', 'CDK6', 'CDK7', 'CDKN1A', 'CDKN1B', 'CDKN2A', 'RB1', ...
     'CDC20', 'PCNA'}, ...
    {'BRCA1', 'RAD9A', 'RAD51C', 'PARP1', 'PARP2', 'MSH6', 'DDB2', ...
     'POLB', 'CHEK1', 'CHEK2'}, ...
    {'PTK2', 'PTK2B', 'PXN', 'SRC', 'RHOA', 'RAC2', 'CDC42', 'ILK', ...
     'ITGB5', 'ITGAE'}, ...
    {'FZD1', 'FZD7', 'AXIN1', 'CSNK1A1', 'CSNK1E', 'CSNK2A2', 'MYC', 'CCND1'}};
nPathways = numel(pathwayNames);

% Gene symbols must line up with the rows of the data matrices, one
% symbol per gene, in the same order. A short list would silently
% mislabel every gene after the gap, so stop here instead.
if ~iscell(geneSymbols)
    geneSymbols = cellstr(geneSymbols);
end
geneSymbols = geneSymbols(:);
if numel(geneSymbols) ~= data.nGenes
    error('pathway_enrichment_validation: expected %d gene symbols, got %d. The list must hold one symbol per landmark gene, in data row order.', ...
        data.nGenes, numel(geneSymbols));
end

% Benchmark results, either as a table or as a file path to it.
% The results can arrive as a table in memory or as a file, so both forms are handled here.
if ischar(resultsInput) || isstring(resultsInput)
    results = readtable(char(resultsInput));
else
    results = resultsInput;
end
% Gated fold rows only. The OVERALL rows carry no fitted theta, so
% they are left out here.
isGated = strcmp(results.Method, 'Gated');
isOverall = strcmp(results.Organ, 'OVERALL_MEAN') | strcmp(results.Organ, 'OVERALL_SD');
gatedRows = find(isGated & ~isOverall);
if isempty(gatedRows)
    error('pathway_enrichment_validation: no Gated fold rows found in the benchmark results');
end
nOrgansRun = numel(gatedRows);

% Pathway membership as row indices into the landmark list. A pathway
% gene that is not in the landmark list cannot be measured, so it is
% left out of the pathway size K and named in a warning.
pathwayIdx = cell(1, nPathways);
pathwayK = zeros(1, nPathways);
for p = 1:nPathways
    [found, loc] = ismember(pathwayGenes{p}, geneSymbols);
    if ~all(found)
        warning('pathway_enrichment_validation: %s genes not in the landmark list and left out: %s', ...
            pathwayNames{p}, strjoin(pathwayGenes{p}(~found), ', '));
    end
    pathwayIdx{p} = loc(found);
    pathwayK(p) = numel(pathwayIdx{p});
end

% One result row per organ per pathway.
% Space for one row per organ and pathway is set aside before the loop starts.
nGenes = data.nGenes;
nDraw = 50;
outOrgan = strings(nOrgansRun * nPathways, 1);
outPathway = strings(nOrgansRun * nPathways, 1);
outK = zeros(nOrgansRun * nPathways, 1);
outPathK = zeros(nOrgansRun * nPathways, 1);
outJaccard = zeros(nOrgansRun * nPathways, 1);
outP = zeros(nOrgansRun * nPathways, 1);
outLogP = zeros(nOrgansRun * nPathways, 1);
row = 0;

for f = 1:nOrgansRun
    organName = char(results.Organ(gatedRows(f)));
    oi = find(strcmp(data.organs, organName), 1);
    if isempty(oi)
        error('pathway_enrichment_validation: organ %s in the benchmark results is not in the data', organName);
    end
    % Fitted gated theta for this fold, read back from the results.
    theta = [results.gamma(gatedRows(f)), results.t1(gatedRows(f)), ...
        results.t2(gatedRows(f)), results.t3(gatedRows(f)), ...
        results.alpha1(gatedRows(f)), results.alpha2(gatedRows(f)), ...
        results.alpha3(gatedRows(f)), results.beta(gatedRows(f))];
    % Rebuild the gated predictions for this organ's test experiments,
    % using the same leakage-free priors the benchmark used.
    testIdx = find(data.organIdx == oi);
    priorsFold = compute_fold_priors(data, oi);
    priorsTest = priorsFold(:, testIdx);
    [Vcell, lamCell] = compute_tissue_eigendecomp(data.A, data.baseline, theta(1));
    nTest = numel(testIdx);
    Yhat = zeros(nGenes, nTest);
    for j = 1:nTest
        c = data.cellIdx(testIdx(j));
        Yhat(:, j) = predict_diffusion(priorsTest(:, j), Vcell{c}, lamCell{c}, theta);
    end
    % The organ's predicted differential set: the 50 genes with the
    % largest mean absolute predicted value across its test experiments.
    % The mean absolute value is used so that a gene predicted strongly
    % up in some experiments and strongly down in others still ranks
    % high, instead of cancelling itself out.
    score = mean(abs(Yhat), 2);
    [~, order] = sort(score, 'descend');
    top50 = order(1:nDraw);
    for p = 1:nPathways
        k = numel(intersect(top50, pathwayIdx{p}));
        K = pathwayK(p);
        if K == 0
            jaccard = 0;
            pval = 1;
        else
            jaccard = k / (nDraw + K - k);
% How likely this overlap is by chance, from the hypergeometric tail.
            pval = hypergeometric_tail(k, K, nDraw, nGenes);
        end
        row = row + 1;
        outOrgan(row) = organName;
        outPathway(row) = pathwayNames{p};
        outK(row) = k;
        outPathK(row) = K;
        outJaccard(row) = jaccard;
        outP(row) = pval;
        outLogP(row) = -log10(max(pval, 1e-300));
    end
    % Best pathway for this organ, by smallest p value.
    % The pathway with the smallest chance score is then printed for this organ.
    organRows = (row - nPathways + 1):row;
    [~, bestLocal] = min(outP(organRows));
    fprintf('  %s: top pathway %s, overlap %d of %d, Jaccard %.3f, p = %.4g\n', ...
        organName, pathwayNames{bestLocal}, outK(organRows(bestLocal)), ...
        outPathK(organRows(bestLocal)), outJaccard(organRows(bestLocal)), outP(organRows(bestLocal)));
end

enrichTable = table(outOrgan, outPathway, outK, outPathK, outJaccard, outP, outLogP, ...
    'VariableNames', {'Organ', 'Pathway', 'Overlap_k', 'Pathway_Size_K', 'Jaccard', 'P_Value', 'MinusLog10P'});
if ~exist('../results','dir'), mkdir('../results'); end
writetable(enrichTable, '../results/pathway_enrichment_results.csv');
fprintf('Saved ../results/pathway_enrichment_results.csv with %d rows\n', height(enrichTable));
end

function p = hypergeometric_tail(k, K, n, N)
%HYPERGEOMETRIC_TAIL Tail probability of the hypergeometric draw.
%   p = hypergeometric_tail(k, K, n, N) returns P(X >= k) for a draw
%   of n genes from N, of which K belong to the pathway. It is
%   computed as 1 - sum_{i=0}^{k-1} C(K,i) C(N-K,n-i) / C(N,n), with
%   every binomial coefficient evaluated in log space through
%   gammaln, so the factorials never overflow. The terms are summed
%   with a log-sum-exp step, which keeps the sum accurate when the
% This part works out how likely an overlap this big is if genes were picked at random.
% A small chance score means the overlap is hard to explain by luck alone.
%   terms span many orders of magnitude.
if k <= 0
    p = 1;
    return;
end
if k > min(K, n)
    p = 0;
    return;
end
logDenom = log_binom(N, n);
terms = zeros(k, 1);
for i = 0:(k - 1)
    terms(i + 1) = log_binom(K, i) + log_binom(N - K, n - i) - logDenom;
end
m = max(terms);
cum = m + log(sum(exp(terms - m)));
p = 1 - exp(cum);
p = min(max(p, 0), 1);
end

function lb = log_binom(a, b)
%LOG_BINOM Natural log of a binomial coefficient, via gammaln.
%   lb = log_binom(a, b) returns log C(a, b). It is -Inf when b is
%   outside 0 to a, which marks a term that cannot occur and drops it
%   from the sum.
% This part works out the log of a choose number without letting huge factorials overflow.
if b < 0 || b > a
    lb = -Inf;
else
    lb = gammaln(a + 1) - gammaln(b + 1) - gammaln(a - b + 1);
end
end
