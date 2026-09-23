%----------------------------------------------------------------------------
% Projects each component to inside the unit disk with a safety margin.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------
%
% PROJ_DISC Project each component to inside unit disk with margin eps_bd
%
% Inputs:
%   z      - Complex vector (each component should be in unit disk)
%   eps_bd - Safety margin from boundary (default 1e-6)
%
% Output:
%   z - Projected complex vector with |z_k| < 1 - eps_bd

function z = proj_disc(z, eps_bd)

if nargin < 2
    eps_bd = 1e-6;
end

r = abs(z);
if r > 1-eps_bd
    z = (1 - eps_bd) .* z ./ r;
end

end
