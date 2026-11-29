% This file runs a paired test that asks whether one method truly beats another on the same tests.
% It matters because a small average gain could be luck, and this test weighs the evidence.
function [p, W, z] = wilcoxon_signed_rank_base(x, y)
%WILCOXON_SIGNED_RANK_BASE Two-sided paired Wilcoxon signed-rank test.
%   [p, W, z] = wilcoxon_signed_rank_base(x, y) compares two paired
%   vectors x and y of the same length, for example per-experiment
%   scores of two methods on the same held-out experiments.
%
%   Steps, written from scratch:
%     d = x - y, zero differences are dropped, ranks are assigned
%     to abs(d) with average ranks for ties, W is the sum of ranks
%     for positive d, and the two-sided p value comes from the
%     normal approximation with mean n*(n+1)/4 and variance
%     n*(n+1)*(2*n+1)/24, with a tie correction in the variance.
%     The normal tail uses erf.
%
%   Outputs:
%     p  two-sided p value in (0, 1]
%     W  sum of positive ranks
%     z  normal statistic (W minus mean) divided by sd
%
%   Uses sort, sum, sqrt, erf.
%
%   Example:
%     [p, W, z] = wilcoxon_signed_rank_base(scoresA, scoresB);

% Shape the inputs and take differences.
% The two paired vectors are flattened to columns, and the test works on their differences, so each pair contributes one value.
x = x(:);
y = y(:);
if numel(x) ~= numel(y)
    error('x and y must have the same length, got %d and %d', numel(x), numel(y));
end
d = x - y;
d = d(d ~= 0);
n = numel(d);
% No usable pairs means no test, so report no difference and stop.
if n == 0
    p = 1;
    W = 0;
    z = 0;
    return;
end
if n < 6
    warning('Wilcoxon normal approximation is weak for n = %d, p is approximate', n);
end

% Ranks with average ranks for ties.
% Absolute differences are ranked, and tied values share the mean of their ranks, which keeps the test valid when scores repeat.
absd = abs(d);
[sortedAbs, order] = sort(absd);
ranks = zeros(n, 1);
i = 1;
while i <= n
    j = i;
    while j < n && sortedAbs(j + 1) == sortedAbs(i)
        j = j + 1;
    end
    avgRank = (i + j) / 2;
    ranks(order(i:j)) = avgRank;
    i = j + 1;
end

% Test statistic and its null mean.
% W sums the ranks of the positive differences, and its mean under no difference follows from the count of nonzero pairs.
W = sum(ranks(d > 0));
meanW = n * (n + 1) / 4;

% Tie-corrected variance.
% The variance of W is reduced for tied ranks, so the normal approximation stays accurate when many differences tie.
% Tie correction: sum over tie groups of t^3 minus t, divided by 48
varW = n * (n + 1) * (2 * n + 1) / 24;
i = 1;
tieSum = 0;
while i <= n
    j = i;
    while j < n && sortedAbs(j + 1) == sortedAbs(i)
        j = j + 1;
    end
    t = j - i + 1;
    if t > 1
        tieSum = tieSum + (t ^ 3 - t);
    end
    i = j + 1;
end
varW = varW - tieSum / 48;
if varW <= 0
    varW = 1e-12;
end
sdW = sqrt(varW);
% Normal statistic and two-sided p value.
% The standardized statistic is turned into a p value through the error function, which is the tail of the normal curve.
z = (W - meanW) / sdW;
% Two-sided normal tail from erf: Phi(-|z|) = 0.5 * (1 - erf(|z| / sqrt(2)))
p = 1 - erf(abs(z) / sqrt(2));
p = min(max(p, 0), 1);
end
