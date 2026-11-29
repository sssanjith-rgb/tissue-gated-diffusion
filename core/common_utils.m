% This file holds the shared helper that blends several predictions into one better prediction for each gene.
% It matters because blending the models this way gives steadier scores than using any one model alone.
classdef common_utils
% COMMON_UTILS Consolidated shared helpers for the Tissue-Gated Diffusion
% Phase 5 scripts (Path C onward). This replaces the duplicated stacker
% functions that were copy-pasted across the Phase 5 scripts:
%   fit_two_input_stacker (2-input, Path A), fit_b3_stacker (3-input, Path B3),
%   fit_v3_improve_stacker (4-input, V3 improvement).
% The unified fit_bounded_stacker below handles any number of inputs and
% adds the Path C soft-hinge penalty on background gene error. Scripts
% call it as common_utils.fit_bounded_stacker(...).
% The older standalone helpers score_cohort_b, metrics_breakthrough and
% pearson_b stay as separate files (already extracted and verified); they
% are not moved here so the verified scripts that use them keep working.

    methods (Static)
        % The helpers below are grouped together so every script can call them by name.

        function [W, b] = fit_bounded_stacker(Preds, Yt, alpha, lambdaStack, lambdaVar, hingeGain)
        % FIT_BOUNDED_STACKER Unified non-negative bounded stacker.
        %   Preds       cell array of nInputs prediction matrices, each
        %               nGenes x n check predictions
        %   Yt          nGenes x n check truth
        %   alpha       multitask balance in [0, 1]: 0 gives uniform
        %               observation weights (pure r_all and MSE focus);
        %               1 gives the full DEG50 weight |Yt| + 0.1
        %               (pure r_deg50 focus). Intermediate alpha
        %               interpolates between the two.
        %   lambdaStack L2 penalty on the weights (not the intercept)
        %   lambdaVar   spread calibration strength; if a gene's fitted
        %               spread (std of fitted values over std of truth)
        %               exceeds 1, its weights are shrunk by
        %               1 / (1 + lambdaVar * (spread - 1)). Set to 0 to
        %               disable (the bounded weights already hold the
        %               spread below 1, so this is a no-op when the
        %               weights are bounded and sum-constrained).
        %   hingeGain   soft-hinge strength on background gene error.
        %               After an initial fit, each gene's background
        %               experiments (those where |Yt| is below that
        %               gene's median |Yt|) whose squared residual
        %               exceeds the median background squared residual
        %               get their observation weight boosted by
        %               1 + hingeGain * (sqResid - threshold) / threshold
        %               (capped at 3), and the stacker is refit. This
        %               pulls the fit back toward the background genes
        %               and protects global r_all while alpha pushes the
        %               top DEGs. Set to 0 to disable (single pass).
        % Fits, per gene, Yhat = sum_i w_i * Preds{i} + b with strict
        %   bounds 0 <= w_i <= 1 and sum(w) <= 1, so the prediction is
        %   a convex combination of its inputs plus an intercept.
        % Weighted row-centering handles the free intercept, so the math
        % stays exact. The nInputs-by-nInputs systems are solved per
        % gene with a backslash on M = G + lambda*I (positive definite
        % because lambdaStack > 0). Genes with a negative unconstrained
        % weight are refit with lsqnonneg on the weighted
        % ridge-augmented system, then clipped to [0, 1].
        % Returns W (nGenes x nInputs weights) and b (nGenes x 1 intercept).
        % This part finds the best mix of predictions for each gene while keeping every weight between zero and one.
        % The mix is kept small and steady so no single prediction can take over the answer.
            nInputs = numel(Preds);
            nGenes = size(Yt, 1);

            % ---- Alpha-interpolated observation weights ----
% Experiments that score well on the top genes count more in the fit.
            Wdeg = abs(Yt) + 0.1;
            WdegNorm = Wdeg ./ mean(Wdeg, 2);
            Wm = (1 - alpha) * 1 + alpha * WdegNorm;

            [W, b] = common_utils.fit_weighted_ridge(Preds, Yt, Wm, lambdaStack);

            % ---- Soft-hinge on background gene error (second pass) ----
% Background genes with large errors get extra weight on a second pass.
            if hingeGain > 0
                Yhat = b;
                for ii = 1:nInputs
                    Yhat = Yhat + W(:, ii) .* Preds{ii};
                end
                Resid = Yt - Yhat;
                SqResid = Resid .^ 2;
                % Background: experiments where this gene's |Yt| is below
                % its median |Yt| (the gene is not a strong responder there).
                medAbs = median(abs(Yt), 2);
                isBg = abs(Yt) < medAbs;
                % Hinge threshold per gene: median squared residual over
                % that gene's background experiments.
                boost = ones(nGenes, size(Yt, 2));
                for g = 1:nGenes
                    bgIdx = find(isBg(g, :));
                    if numel(bgIdx) < 4
                        continue;
                    end
                    thr = median(SqResid(g, bgIdx));
                    if thr <= 0
                        continue;
                    end
                    over = SqResid(g, bgIdx) > thr;
                    if ~any(over)
                        continue;
                    end
                    excess = (SqResid(g, bgIdx(over)) - thr) / thr;
                    mult = 1 + hingeGain * excess;
                    mult = min(mult, 3);
                    boost(g, bgIdx(over)) = mult;
                end
                if any(boost(:) > 1)
                    Wm2 = Wm .* boost;
                    [W, b] = common_utils.fit_weighted_ridge(Preds, Yt, Wm2, lambdaStack);
                end
            end

            % ---- Spread calibration (only when lambdaVar > 0) ----
% Pulls the spread of the predictions toward the spread of the truth.
            if lambdaVar > 0
                Yhat = b;
                for ii = 1:nInputs
                    Yhat = Yhat + W(:, ii) .* Preds{ii};
                end
                spr = std(Yhat, 0, 2) ./ std(Yt, 0, 2);
                shrink = ones(nGenes, 1);
                overSpr = spr > 1;
                shrink(overSpr) = 1 ./ (1 + lambdaVar * (spr(overSpr) - 1));
                W = W .* shrink;
                % Refit the intercept after shrinking.
                [~, b] = common_utils.refit_intercept(Preds, Yt, W, Wm);
            end
        end

        function [W, b] = fit_weighted_ridge(Preds, Yt, Wm, lambdaStack)
        % FIT_WEIGHTED_RIDGE One weighted ridge fit for the stacker.
        % This part does one weighted fit that finds the best mix for the given weights.
        % It is used twice, once for the first fit and again after the background genes get extra weight.
        %   Preds, Yt, Wm as in fit_bounded_stacker. Returns the bounded
        %   weights W and intercept b. Used by fit_bounded_stacker for
        %   both the initial fit and the soft-hinge refit.
            nInputs = numel(Preds);
            nGenes = size(Yt, 1);
            sumW = sum(Wm, 2);
            ym = sum(Wm .* Yt, 2) ./ sumW;
            % Weighted row-centred inputs and truth.
            % The inputs and the truth are centred first so the shift can be handled on its own.
            Y0 = Yt - ym;
            C0 = cell(1, nInputs);
            cm = zeros(nGenes, nInputs);
            for ii = 1:nInputs
                cm(:, ii) = sum(Wm .* Preds{ii}, 2) ./ sumW;
                C0{ii} = Preds{ii} - cm(:, ii);
            end
            % Gram matrix G (nInputs x nInputs) and right-hand side h,
            % This part builds the small tables that the fit solves for each gene.
            % per gene. G(i,j) = sum(Wm .* C0{i} .* C0{j}, 2).
            G = zeros(nGenes, nInputs, nInputs);
            h = zeros(nGenes, nInputs);
            for ii = 1:nInputs
                h(:, ii) = sum(Wm .* C0{ii} .* Y0, 2);
                for jj = ii:nInputs
                    G(:, ii, jj) = sum(Wm .* C0{ii} .* C0{jj}, 2);
                    G(:, jj, ii) = G(:, ii, jj);
                end
            end
            W = zeros(nGenes, nInputs);
            for g = 1:nGenes
                Mg = squeeze(G(g, :, :)) + lambdaStack * eye(nInputs);
                hg = h(g, :).';
                wg = Mg \ hg;
                W(g, :) = wg.';
            end
            % Non-negativity: refit violating genes with lsqnonneg.
            % Genes that got a negative weight are refit so every weight stays at zero or above.
            bad = any(W < 0, 2);
            if any(bad)
                sq = sqrt(lambdaStack);
                for g = find(bad).'
                    Xg = zeros(size(Yt, 2), nInputs);
                    for ii = 1:nInputs
                        Xg(:, ii) = C0{ii}(g, :).';
                    end
                    yg = Y0(g, :).';
                    wg_vec = sqrt(Wm(g, :)).';
                    try
                        wg = lsqnonneg([wg_vec .* Xg; sq * eye(nInputs)], [wg_vec .* yg; zeros(nInputs, 1)]);
                    catch
                        wg = max(W(g, :).', 0);
                    end
                    W(g, :) = wg.';
                end
            end
            % Bound the weights to [0, 1] and enforce sum(w) <= 1.
            % The weights are then clipped and scaled so they stay in range and add up to one at most.
            W = min(max(W, 0), 1);
            sw = sum(W, 2);
            over = sw > 1;
            if any(over)
                sc = 1 ./ sw(over);
                W(over, :) = W(over, :) .* sc;
            end
            % Intercept from the weighted row means.
            % The shift is then worked out from the weighted means so the mix lines up with the truth.
            b = ym - sum(W .* cm, 2);
        end

        function [Wout, b] = refit_intercept(Preds, Yt, W, Wm)
        % REFIT_INTERCEPT Recompute the intercept after the weights change.
        % This part works out a fresh shift after the weights have been shrunk.
        % The weights themselves do not change here, only the shift is redone.
        %   Used after spread-calibration shrinking. W is unchanged.
            nInputs = numel(Preds);
            nGenes = size(Yt, 1);
            sumW = sum(Wm, 2);
            ym = sum(Wm .* Yt, 2) ./ sumW;
            cm = zeros(nGenes, nInputs);
            for ii = 1:nInputs
                cm(:, ii) = sum(Wm .* Preds{ii}, 2) ./ sumW;
            end
            b = ym - sum(W .* cm, 2);
            Wout = W;
        end

    end
end
