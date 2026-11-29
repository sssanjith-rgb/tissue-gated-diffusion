% This file spreads a starting drug guess along the gene wiring of one tissue to make a prediction.
% It matters because spreading the guess this way is the heart of the whole model.
function yhat = predict_diffusion(prior, V, lam, theta)
%PREDICT_DIFFUSION Multi-scale spectral graph heat diffusion prediction.
%   yhat = predict_diffusion(prior, V, lam, theta) returns
%     yhat = (sum_k alpha_k * exp(-t_k * Lc)) * prior + beta * prior
%   evaluated through the spectral form
%     exp(-t_k * Lc) * prior = V * (exp(-t_k * lam) .* (V' * prior))
%   so no matrix exponential is ever formed.
%
%   Inputs:
%     prior  n by m matrix, one column per experiment, or n by 1 vector
%     V      n by n real eigenvector matrix for this cell line
%     lam    n by 1 real eigenvalue vector for this cell line
%     theta  8 by 1 vector [gamma, t1, t2, t3, alpha1, alpha2, alpha3, beta]
%            gamma is not used here, it was already used to build V and lam.
%            t1, t2, t3 must be positive, alpha and beta are free weights.
%
%   Output:
%     yhat   n by m matrix, same size as prior.
%
%   Uses mean-free matrix products only.
%
%   Example:
%     yhat = predict_diffusion(prior, Vcell{c}, lamCell{c}, theta);

% Validate the parameter vector and unpack it.
% Theta must hold exactly eight entries, and the diffusion times must be positive, so bad inputs stop here with a plain error.
theta = theta(:);
if numel(theta) ~= 8
    error('theta must have 8 entries, got %d', numel(theta));
end
tVec = theta(2:4);
alphaVec = theta(5:7);
beta = theta(8);
if any(tVec <= 0)
    error('diffusion times t1, t2, t3 must be positive');
end

% Spectral projection of the prior.
% The prior is expressed in the eigenvector basis of the tissue, which turns each matrix exponential into a diagonal scaling.
% Project the prior into the eigenvector basis of this tissue.
Vp = V.' * prior;
% Multi-scale diffusion prediction.
% The direct term and the three diffusion terms are added, one per time scale, so short and long range spreading both contribute.
yhat = beta * prior;
for k = 1:3
    yhat = yhat + alphaVec(k) * (V * (exp(-tVec(k) * lam) .* Vp));
end
% Real output of the same size as the input.
% The negligible imaginary part from roundoff is discarded, so the returned prediction is a real matrix matching the prior.
yhat = real(yhat);
end
