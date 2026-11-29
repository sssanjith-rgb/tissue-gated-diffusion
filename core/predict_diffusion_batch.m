% This file runs the same spreading prediction for many experiments at once, grouped by cell line.
% It matters because doing a whole group at once is much faster than doing one experiment at a time.
function Yhat = predict_diffusion_batch(P, Vcell, lamCell, cellIdxVec, theta)
%PREDICT_DIFFUSION_BATCH Batched multi-scale spectral diffusion predictions.
%   Yhat = predict_diffusion_batch(P, Vcell, lamCell, cellIdxVec, theta)
%   predicts every column of P at once, grouped by cell line, so each
%   cell's V' * P is formed once for the whole block instead of once
%   per experiment. Identical math to calling predict_diffusion once
%   per experiment; only the batching changes, which makes the BLAS
%   calls much larger and faster.
%
%   Inputs:
%     P          nGenes by nExp prior matrix
%     Vcell      1 by C cell array of eigenvector matrices
%     lamCell    1 by C cell array of eigenvalue vectors
%     cellIdxVec nExp by 1 cell-line index per experiment
%     theta      8 by 1 parameter vector (gamma was already used to
%                build V and lam, so it is not used again here)
%
%   Output:
%     Yhat   nGenes by nExp matrix, same size as P.
%
%   Example:
%     YhatGated = predict_diffusion_batch(priorsTest, Vgated, lamGated, data.cellIdx(testIdx), thetaGated);

Yhat = zeros(size(P));
cellIdxVec = cellIdxVec(:);
% Handle one cell line at a time, so each cell's matrix product is built once.
for c = 1:numel(Vcell)
    cols = find(cellIdxVec == c);
    if isempty(cols)
        continue;
    end
    Yhat(:, cols) = predict_diffusion(P(:, cols), Vcell{c}, lamCell{c}, theta);
end
end
