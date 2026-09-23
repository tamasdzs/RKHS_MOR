%----------------------------------------------------------------------------
% Vectorized evaluation of the elementary Blaschke product term used by the Hyperbolic_H2 equilibrium function.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function B = bprodVec(a,z)

A = reshape(a,[],1);
Z = reshape(z,1,[]);

terms = (Z-A)./(1-conj(A).*Z);

B = prod(terms,1);

B = reshape(B,size(z));

end