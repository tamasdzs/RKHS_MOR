%----------------------------------------------------------------------------
% Pointwise error of the FOM and ROM (given in MT basis), and their derivatives, at the points z.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------
%
% MTERR Pointwise error of FOM and ROM (given in MT basis)
%
% Computes pointwise error of FOM and ROM (given in MT basis) as well as
% their derivatives at the points z.

function [E, dE] = MTErr(alpha, c, a, z)
N = length(alpha);
F = 0;
dF = 0;
for k=1:N
    F = F + c(k).*elrat(alpha(k), z).*conj( bprod(a, alpha(k)) );
    dF = dF + c(k) .* (-conj(alpha(k))) .* ( elrat(alpha(k), z) ).^2 .*conj( bprod(a, alpha(k)) );
end

E = bprod(a, z).*F;
dE = dBprod(a, z).*F + bprod(a, z).'.*dF;

end

