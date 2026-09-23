%----------------------------------------------------------------------------
% Vectorized assembly of the Hyperbolic_H2 equilibrium function residual vector F.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function F = formFVec(c, alpha, a, afix)

if nargin < 4
    afix = [];
end

n = length(a);
m = length(afix);

if ~isempty(afix)
    Bfix = bprodVec(afix, alpha);
    c = c .* conj(Bfix);
end

z = [a(:); afix(:)];

% elementary fractions
E = 1 ./ (1 - conj(alpha(:)).*z.');

% Blaschke products
Ba = conj(bprodVec(a, alpha));

F = (E.' * (c(:).*Ba(:)));

end