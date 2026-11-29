% This file prints the scores for one model, split into shared drug tests and unseen drug tests.
% It matters because unseen drugs are the hard part, so their scores deserve their own line.
% Prints one model's scores split into shared-drug and unseen-drug experiments.
% The split matters because unseen drugs are the hard part of this problem.
function score_cohort_b(name, Yhat, Ytrue, isShared)
% Prints All, Shared-Drug and Unseen-Drug metrics on one line each,
% with MSE, r_all, r_deg50 (diagnostic), prec20 and spread.
[mseA, rA, rDegA, pA, sA] = metrics_breakthrough(Yhat, Ytrue);
fprintf('%-28s %8.6f %8.4f %8.4f %8.4f %8.4f\n', name, mseA, rA, rDegA, pA, sA);
if any(isShared)
    [mseS, rS, rDegS, pS, sS] = metrics_breakthrough(Yhat(:, isShared), Ytrue(:, isShared));
    fprintf('%-28s %8.6f %8.4f %8.4f %8.4f %8.4f\n', [name, ' (Shared)'], mseS, rS, rDegS, pS, sS);
end
if any(~isShared)
    [mseU, rU, rDegU, pU, sU] = metrics_breakthrough(Yhat(:, ~isShared), Ytrue(:, ~isShared));
    fprintf('%-28s %8.6f %8.4f %8.4f %8.4f %8.4f\n', [name, ' (Unseen)'], mseU, rU, rDegU, pU, sU);
end
end
