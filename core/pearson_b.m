% This file measures how closely two lists of numbers move together.
% It matters because nearly every score in the project rests on this one small measure.
% Pearson correlation between two vectors.
% Returns 0 when either vector has no spread, so a flat input never breaks a score.
% The code uses this helper wherever a correlation is needed.
function r = pearson_b(a, b)
a = a(:);
b = b(:);
ac = a - mean(a);
bc = b - mean(b);
den = sqrt(sum(ac .^ 2)) * sqrt(sum(bc .^ 2));
if den == 0
    r = 0;
else
    r = sum(ac .* bc) / den;
end
end
