%----------------------------------------------------------------------------
% Computes elementary rational functions in H2(D).
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------
%
%  This function computes elementary rational functions in H2(D).

function r = elrat(alpha, z)
    r = 1./(1 - conj(alpha).*z);
end

