% This file finds one simple stretch and shift that lines predictions up with the truth.
% It matters because predictions that are squeezed toward the middle get stretched back to their true spread.
function [a, b] = fit_affine(YhatRef, YRef)
%FIT_AFFINE Fit a global affine calibration for predictions.
%   [a, b] = fit_affine(YhatRef, YRef) fits the map
%       Y ≈ a * Yhat + b
%   by least squares over all entries of the reference matrices
%   (flattened), so a single global scale a and shift b map the
%   predictions onto the truth's scale. This is the spread / variance
%   calibration for Phase 1 Step 2: if diffusion predictions are
%   compressed toward the mean (small spread), a comes out above 1
%   and stretches them back. Fit it only on training data (never on
%   the test set), then apply Yhat_cal = a * Yhat + b to held-in and
%   held-out predictions and compare raw versus calibrated metrics.
%   When the reference predictions have zero variance, the map is the
%   identity (a = 1, b = 0) instead of an error.

if ~isequal(size(YhatRef), size(YRef))
    error('fit_affine: YhatRef and YRef must have identical sizes.');
end
x = YhatRef(:);
y = YRef(:);
mx = mean(x);
my = mean(y);
vx = mean((x - mx).^2);
% A flat reference has no spread to learn from, so fall back to the identity map.
if vx == 0
    a = 1;
    b = 0;
    return;
end
% Least squares slope and shift from the reference predictions to the truth.
% The best stretch and shift are worked out from how the predictions and the truth move together.
a = mean((x - mx) .* (y - my)) / vx;
b = my - a * mx;
end
