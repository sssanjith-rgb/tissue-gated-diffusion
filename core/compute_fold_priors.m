% This file builds the starting guess for each drug test before any spreading happens.
% It matters because the guess uses only other organs, so the held out organ stays truly unseen.
function priors = compute_fold_priors(data, heldOutOrgan)
%COMPUTE_FOLD_PRIORS Leakage-free drug prior, plain cross-tissue mean.
%   priors = compute_fold_priors(data, heldOutOrgan) builds, for every
%   experiment, the prior drug vector that graph heat diffusion starts
%   from. The prior is the best guess of a drug response that can be
%   made without ever looking at the held-out organ.
%
%   The prior is the leakage-free cross-tissue mean. For a test
%   experiment, the prior is the mean response of the same drug across
%   all allowed organs. For a training experiment in organ o, the
%   prior is the mean across allowed organs except o, so its own
%   organ never enters its own prior. Allowed organs are all organs
%   except heldOutOrgan. This is what makes the benchmark a strict
%   zero-shot test: no information from the held-out organ reaches
%   the model through the prior.
%
%   There is no per-gene scaling on the prior. An earlier version
%   multiplied it gene by gene by baseline and binding weights, and
%   that shrinkage depressed the Mean baseline from 0.89 to 0.70, so
%   the scaling was removed and the plain mean was restored. The
%   prior adds no new learnable parameters.
%
%   Inputs:
%     data           struct from load_and_validate_data, with fields A,
%                    baseline, Y, drugIDs, drugIDsAll, organIdx, organs,
%                    cellIdx, nGenes, nCells, nExp
%     heldOutOrgan   index of the held-out organ in data.organs
%
%   Output:
%     priors   nGenes by nExp matrix, one plain leakage-free prior
%              vector per experiment, with no per-gene scaling.
%
%   Example:
%     priorsFold = compute_fold_priors(data, oi);
%     priorsTrain = priorsFold(:, trainIdx);
%     priorsTest = priorsFold(:, testIdx);

nExp = data.nExp;
priors = zeros(data.nGenes, nExp);
% Work drug by drug, since each drug gets its own prior.
for di = 1:numel(data.drugIDs)
    drug = data.drugIDs{di};
    idxDrug = find(strcmp(data.drugIDsAll, drug));
    % Mean response per organ for this drug
    % For each organ the average response to this drug is worked out first.
    organMeans = zeros(data.nGenes, numel(data.organs));
    organHas = false(1, numel(data.organs));
    for oi = 1:numel(data.organs)
        sel = idxDrug(data.organIdx(idxDrug) == oi);
        if ~isempty(sel)
            organMeans(:, oi) = mean(data.Y(:, sel), 2);
            organHas(oi) = true;
        end
    end
    allowed = organHas;
    allowed(heldOutOrgan) = false;
% Give each experiment the mean of the allowed organs, leaving its own organ out.
    for j = 1:numel(idxDrug)
        n = idxDrug(j);
        o = data.organIdx(n);
        if o == heldOutOrgan
            use = allowed;
        else
            use = allowed;
            use(o) = false;
        end
        if any(use)
            priors(:, n) = mean(organMeans(:, use), 2);
        else
            priors(:, n) = zeros(data.nGenes, 1);
        end
    end
end
end
