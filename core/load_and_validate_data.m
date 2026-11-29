% This file reads the four data files and checks that they fit together before any work starts.
% It matters because a bad file caught here saves hours of wrong results later.
function data = load_and_validate_data(dataDir)
%LOAD_AND_VALIDATE_DATA Load and check the 4 standardized CSV files.
%   data = load_and_validate_data(dataDir) reads adj_978.csv,
%   baseline_cells.csv, the perturbation response CSV file(s), and
%   metadata.csv from dataDir. It returns a struct with fields A,
%   baseline, Y, meta, cellLines, organs, drugIDs, nGenes, nCells,
%   nExp, cellIdx and organIdx. It prints a short validation report
%   and stops with a plain error message when a size or value is wrong.
%
%   For a split response matrix, it reads
%   perturbation_responses_part1.csv,
%   perturbation_responses_part2.csv, and
%   perturbation_responses_part3.csv, then stacks their gene rows.
%
%   Uses readmatrix and readtable.
%
%   Example:
%     data = load_and_validate_data('../data_synthetic');
%     data = load_and_validate_data('../data_real');

% Default input folder and file paths.
% The standard file names are fixed by the pipeline schema.
if nargin < 1 || isempty(dataDir)
    dataDir = '../data_synthetic';
end

adjFile = fullfile(dataDir, 'adj_978.csv');
baseFile = fullfile(dataDir, 'baseline_cells.csv');
metaFile = fullfile(dataDir, 'metadata.csv');

% The response matrix may be stored as three uploaded row parts.
% These are 326-gene row blocks with the same experiment columns.
respPartFiles = cell(1, 3);
for partIdx = 1:3
    respPartFiles{partIdx} = fullfile(dataDir, ...
        sprintf('perturbation_responses_part%d.csv', partIdx));
end

% Check that all required files exist before reading them.
requiredFiles = [{adjFile, baseFile, metaFile}, respPartFiles];
for k = 1:numel(requiredFiles)
    if ~exist(requiredFiles{k}, 'file')
        error('Missing required file: %s', requiredFiles{k});
    end
end

% Read the standard files.
% The adjacency, baselines, responses and metadata are checked against each other.
A = readmatrix(adjFile);
baseline = readmatrix(baseFile);
meta = readtable(metaFile);

% Check the adjacency dimensions before using its gene count to orient responses.
[nGenes, nGenes2] = size(A);
if nGenes ~= nGenes2
    error('adj_978.csv must be square, got %d by %d', nGenes, nGenes2);
end

% Check the baseline dimensions.
% The baseline file must have one row for each gene, so its size is checked next.
if size(baseline, 1) ~= nGenes
    error('baseline_cells.csv must have %d rows, got %d', ...
        nGenes, size(baseline, 1));
end

% Read and stack the response row parts in part order.
% Each part must have the same number of experiment columns.
Y = [];
nResponseColumns = [];

for partIdx = 1:numel(respPartFiles)
    Ypart = readmatrix(respPartFiles{partIdx});

    % Orient each part so genes are in rows and experiments are in columns.
    if size(Ypart, 1) ~= nGenes && size(Ypart, 2) == nGenes
        Ypart = Ypart.';
        warning(['Response file %s was transposed to put genes in ' ...
            'rows.'], respPartFiles{partIdx});
    end

    if isempty(nResponseColumns)
        nResponseColumns = size(Ypart, 2);
    elseif size(Ypart, 2) ~= nResponseColumns
        error(['Response part %s has %d columns, but earlier parts ' ...
            'have %d. The parts must contain matching experiments.'], ...
            respPartFiles{partIdx}, size(Ypart, 2), nResponseColumns);
    end

    % Each split file contains gene rows, so append vertically.
    Y = [Y; Ypart]; %#ok<AGROW>
end

% Ensure the combined response matrix has one row per gene.
if size(Y, 1) ~= nGenes
    error(['Combined response parts have %d rows; expected %d gene rows. ' ...
        'Each part should contain one row block in part1, part2, part3 order.'], ...
        size(Y, 1), nGenes);
end

% Size checks across the four files.
% The metadata must list one row per experiment.
nCells = size(baseline, 2);
nExp = size(Y, 2);
if height(meta) ~= nExp
    error(['metadata.csv has %d rows, but the combined response matrix ' ...
        'has %d experiment columns. Check that these response parts ' ...
        'belong with this metadata file.'], height(meta), nExp);
end

% Value checks on the loaded matrices.
% Non-finite entries, asymmetry, a nonzero diagonal and weights outside the unit interval stop the run with an error.
% Stop early when a value is missing or out of range, before it corrupts a result.
if any(~isfinite(A(:)))
    error('adj_978.csv contains a non-finite value');
end
if any(~isfinite(baseline(:))) || any(~isfinite(Y(:)))
    error('baseline or response matrix contains a non-finite value');
end
if max(max(abs(A - A.'))) > 1e-6
    error('adj_978.csv is not symmetric, max asymmetry is %g', ...
        max(max(abs(A - A.'))));
end
if any(diag(A) ~= 0)
    error('adj_978.csv diagonal must be zero');
end
if min(A(:)) < -1e-9 || max(A(:)) > 1 + 1e-9
    error('adj_978.csv weights must sit in [0, 1]');
end
if min(baseline(:)) < -1e-9 || max(baseline(:)) > 1 + 1e-9
    warning('baseline_cells.csv has values outside [0, 1], they will be clipped');
    baseline = min(max(baseline, 0), 1);
end

% Metadata columns and cell line ordering.
% Cell lines are ordered by Cell_Idx, the authoritative index into the baseline columns.
expIDs = cellstr(meta.Exp_ID);
drugIDsAll = cellstr(meta.Drug_ID);
cellAll = cellstr(meta.Cell_Line);
organAll = cellstr(meta.Organ_System);
cellIdx = double(meta.Cell_Idx);

% Cell_Idx is set in both the synthetic generator and real-data
% preparation as the one-based index into the baseline columns.
% Each cell line index points to one column of the baseline file, so the order stays fixed.
organs = unique(organAll, 'stable');
drugIDs = unique(drugIDsAll, 'stable');
cellIdxUnique = unique(cellIdx);
cellLines = cell(numel(cellIdxUnique), 1);

for ci = 1:numel(cellIdxUnique)
    rowsCi = (cellIdx == cellIdxUnique(ci));
    namesCi = unique(cellAll(rowsCi), 'stable');
    if numel(namesCi) ~= 1
        error('Cell_Idx %d maps to more than one cell line name', ...
            cellIdxUnique(ci));
    end
    cellLines{ci} = namesCi{1};
end
cellLines = cellLines(:).';

if numel(cellLines) ~= nCells
    error('baseline has %d columns but metadata lists %d cell lines', ...
        nCells, numel(cellLines));
end
if any(cellIdx < 1) || any(cellIdx > nCells)
    error('metadata Cell_Idx is out of range');
end
if ~isequal(sort(cellIdxUnique(:)), (1:nCells).')
    error('metadata Cell_Idx values must cover 1 to %d, one per baseline column', ...
        nCells);
end

% Organ index for every experiment.
% Each experiment is mapped to its organ by name for leave-one-organ-out folds.
organIdx = zeros(nExp, 1);
for i = 1:nExp
    organIdx(i) = find(strcmp(organs, organAll{i}), 1);
    if isempty(organIdx(i))
        error('Could not map metadata organ %s to an organ index.', organAll{i});
    end
end

% Pack the validated data and report.
% The struct carries every matrix and index the benchmark needs.
data.A = A;
data.baseline = baseline;
data.Y = Y;
data.meta = meta;
data.expIDs = expIDs;
data.drugIDsAll = drugIDsAll;
data.cellAll = cellAll;
data.organAll = organAll;
data.cellLines = cellLines;
data.organs = organs;
data.drugIDs = drugIDs;
data.nGenes = nGenes;
data.nCells = nCells;
data.nExp = nExp;
data.cellIdx = cellIdx;
data.organIdx = organIdx;

fprintf('Loaded %s\n', dataDir);
fprintf('  genes %d, cell lines %d, experiments %d, drugs %d, organs %d\n', ...
    nGenes, nCells, nExp, numel(drugIDs), numel(organs));
fprintf('  cell lines: ');
for c = 1:nCells
    fprintf('%s ', cellLines{c});
end
fprintf('\n  organs: ');
for o = 1:numel(organs)
    fprintf('%s ', organs{o});
end
fprintf('\n  adjacency edges %d, density %.3f%%\n', ...
    nnz(A) / 2, 100 * nnz(A) / (nGenes * nGenes));
fprintf('  responses mean %.3f sd %.3f range [%.2f, %.2f]\n', ...
    mean(Y(:)), std(Y(:)), min(Y(:)), max(Y(:)));
end
