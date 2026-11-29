% This file finds the eight numbers that control how far and how strongly the spreading runs.
% It matters because good values here decide how well the model predicts new organs.
function [thetaBest, lossBest] = train_diffusion_params(data, trainIdx, priorsTrain, fixedGamma, lambdaLoss)
%TRAIN_DIFFUSION_PARAMS Diagnose and fit the 8 diffusion parameters.
%   theta = [gamma, t1, t2, t3, alpha1, alpha2, alpha3, beta].
%   A deterministic sample of up to 2000 training experiments is used
%   during fitting. The benchmark still evaluates every test experiment.
%
%   This diagnostic version tries three starting points and reports
%   the initial/final objective and optimizer status for each one.

% Defaults.
% When no gate strength or loss weight is given, the usual values are used instead.
if nargin < 4 || isempty(fixedGamma)
    fixedGamma = 1.0;
end
if nargin < 5 || isempty(lambdaLoss)
    lambdaLoss = 0.5;
end

if numel(fixedGamma) ~= 1
    error('Diagnostic mode expects one fixedGamma value.');
end

trainIdx = trainIdx(:);
if size(priorsTrain, 2) ~= numel(trainIdx)
    error('priorsTrain must have %d columns, got %d', ...
        numel(trainIdx), size(priorsTrain, 2));
end

% Deterministic fitting sample.
% At most two thousand training tests are used for fitting, so the run stays fast and gives the same answer each time.
maxFitExperiments = 2000;
if numel(trainIdx) > maxFitExperiments
    samplePositions = unique(round(linspace(1, numel(trainIdx), ...
        maxFitExperiments)));
else
    samplePositions = 1:numel(trainIdx);
end

fitIdx = trainIdx(samplePositions);
Yfit = data.Y(:, fitIdx);
Pfit = priorsTrain(:, samplePositions);
cellFit = data.cellIdx(fitIdx);

% Parameter bounds.
% Each number is kept inside a safe range, so the spreading times stay positive and the weights stay in bounds.
tLo = 0.1;
tHi = 5.0;
aLo = -5.0;
aHi = 5.0;

% Three starting points, expressed in natural parameter units.
% Three different starting guesses are tried, so the search is less likely to get stuck in a poor spot.
startsNatural = [
    0.5, 1.5, 4.0, 0.5, 0.3, 0.2, 0.3
    0.2, 0.8, 2.0, 0.6, 0.2, 0.3, 0.4
    1.0, 2.0, 4.5, 0.4, 0.4, 0.1, 0.2
];

invSig = @(x, lo, hi) log((x - lo) ./ (hi - x));
startsQ = zeros(size(startsNatural, 1), 7);
for k = 1:size(startsNatural, 1)
    startsQ(k, :) = [ ...
        invSig(startsNatural(k, 1:3), tLo, tHi), ...
        invSig(startsNatural(k, 4:7), aLo, aHi)];
end

opts = struct('MaxIter', 100, 'MaxFunEvals', 500, ...
    'TolX', 1e-4, 'TolFun', 1e-5, 'Display', 'off');

gamma = fixedGamma;
fprintf('Diagnostic fit: gamma %.2f, %d of %d training experiments, 3 starts.\n', ...
    gamma, numel(samplePositions), numel(trainIdx));

[Vcell, lamCell] = compute_tissue_eigendecomp( ...
    data.A, data.baseline, gamma);

lossFun = @(q) diffusion_loss(q, gamma, Vcell, lamCell, ...
    Yfit, Pfit, cellFit, data.nCells, lambdaLoss, ...
    tLo, tHi, aLo, aHi);

thetaBest = zeros(8, 1);
lossBest = inf;

% Try three different starting points and keep the one with the lowest loss.
for k = 1:size(startsQ, 1)
    q0 = startsQ(k, :).';
    initialLoss = lossFun(q0);

    [qOpt, lossOpt, exitflag, output] = fminsearch(lossFun, q0, opts);
    thetaInitial = [gamma; boundParams(q0, tLo, tHi, aLo, aHi)];
    thetaCandidate = [gamma; boundParams(qOpt, tLo, tHi, aLo, aHi)];

    fprintf('\nStart %d\n', k);
    fprintf('  initial objective: %.8f\n', initialLoss);
    fprintf('  final objective:   %.8f\n', lossOpt);
    fprintf('  exit flag: %d; iterations: %d; evaluations: %d\n', ...
        exitflag, output.iterations, output.funcCount);
    fprintf('  initial parameters: ');
    fprintf('%.6g ', thetaInitial);
    fprintf('\n  fitted parameters:  ');
    fprintf('%.6g ', thetaCandidate);
    fprintf('\n  parameter changes:  ');
    fprintf('%.6g ', thetaCandidate - thetaInitial);
    fprintf('\n');

    if isfinite(lossOpt) && lossOpt < lossBest
        lossBest = lossOpt;
        thetaBest = thetaCandidate;
    end
end

if ~isfinite(lossBest)
    error('Parameter fitting did not produce a finite loss.');
end

fprintf('\nBest diagnostic objective: %.8f\n', lossBest);
fprintf('Best diagnostic theta: ');
fprintf('%.6g ', thetaBest);
fprintf('\n');
end

% Composite objective: mean squared error plus cosine-direction penalty.
% The loss the optimizer sees, built from one candidate parameter vector.
% This part scores one candidate set of numbers by how far its predictions sit from the truth.
function loss = diffusion_loss(q, gamma, Vcell, lamCell, ...
    Yfit, Pfit, cellFit, nCells, lambdaLoss, tLo, tHi, aLo, aHi)

theta = [gamma; boundParams(q, tLo, tHi, aLo, aHi)];
total = 0;
count = 0;

for c = 1:nCells
    cols = find(cellFit == c);
    if isempty(cols)
        continue;
    end

    Pc = Pfit(:, cols);
    Yc = Yfit(:, cols);
    Yhat = predict_diffusion(Pc, Vcell{c}, lamCell{c}, theta);

    msePerExperiment = mean((Yhat - Yc).^2, 1);
    numerator = sum(Yhat .* Yc, 1);
    denominator = sqrt(sum(Yhat.^2, 1)) .* ...
        sqrt(sum(Yc.^2, 1)) + 1e-8;
    cosineLossPerExperiment = 1 - numerator ./ denominator;

    total = total + sum(msePerExperiment + ...
        lambdaLoss * cosineLossPerExperiment);
    count = count + numel(cols);
end

if count == 0
    loss = 1e6;
else
    loss = total / count;
end
end

% Map seven unconstrained optimizer values into bounded parameters.
% Keeps each parameter inside its allowed range after the optimizer moves it.
function p = boundParams(q, tLo, tHi, aLo, aHi)
q = q(:);
if numel(q) ~= 7
    error('boundParams requires 7 values, got %d', numel(q));
end

p = zeros(7, 1);
p(1:3) = tLo + (tHi - tLo) ./ (1 + exp(-q(1:3)));
p(4:7) = aLo + (aHi - aLo) ./ (1 + exp(-q(4:7)));
end
