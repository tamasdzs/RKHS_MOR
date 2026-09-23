%----------------------------------------------------------------------------
% Generates Blaschke products.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------
%
%  This function generates Blaschke-products.

function B = bprod(a, z)
B = ones(size(z));

for k=1:length(a)
    B = B.* (z - a(k))./(1 - conj(a(k)).*z);
end
end

