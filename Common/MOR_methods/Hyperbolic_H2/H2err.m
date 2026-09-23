%----------------------------------------------------------------------------
% Computes the H2 error between the full order model (alpha, c) and the reduced order model with poles a.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------
%
% H2ERR  Computes the H2 error between the full order model (alpha, c)
%        and the reduced model with poles a.
%
% Inputs:
%   alpha  - poles of the full order model (column vector)
%   c      - residues of the full order model (column vector)
%   a      - poles of the reduced order model (column vector)
%   N      - (optional) number of quadrature points on the torus (default: 1024)
%
% Outputs:
%   h2     - H2 error norm:  sqrt( (1/N) * E'*E )
%   E      - pointwise error on the torus (length-N vector)

function [h2, E] = H2err(alpha, c, a, N)
if nargin < 4
    N = 1024;
end

fi = linspace(-pi, pi, N+1); fi(end) = [];
T  = exp(1i * fi);

E   = MTErr(alpha, c, a, T);
h2  = sqrt(real(E * E') / N);

end
