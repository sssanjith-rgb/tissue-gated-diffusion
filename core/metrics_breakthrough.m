% This file scores one set of predictions against the truth with five simple measures.
% It matters because these scores show at a glance how close the predictions are and whether the top genes are right.
function [mse, rAll, rDeg, prec20, spread] = metrics_breakthrough(Yhat, Ytrue)
% Mean per-experiment metrics: MSE, r_all, r_deg50 diagnostic,
% precision at 20, and spread. r_deg50 selects the top 50 genes by
% |observed response| per experiment, so it is an oracle diagnostic.
err = Yhat - Ytrue;
mse = mean(err(:).^2);
nExp = size(Ytrue, 2);
rAll = 0;
rDeg = 0;
prec20 = 0;
sHat = 0;
sTrue = 0;
% Score each experiment on its own, then average across them.
for j = 1:nExp
    y = Ytrue(:, j);
    yh = Yhat(:, j);
    rAll = rAll + pearson_b(yh, y);
    [~, oT] = sort(abs(y), 'descend');
    top50 = oT(1:50);
    rDeg = rDeg + pearson_b(yh(top50), y(top50));
    [~, oH] = sort(abs(yh), 'descend');
    prec20 = prec20 + numel(intersect(oT(1:20), oH(1:20))) / 20;
    sHat = sHat + std(yh);
    sTrue = sTrue + std(y);
end
rAll = rAll / nExp;
rDeg = rDeg / nExp;
prec20 = prec20 / nExp;
spread = sHat / sTrue;
end
