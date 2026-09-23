%----------------------------------------------------------------------------
% Elementwise Moebius addition on the complex unit disk.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------
%
% MOBIUS_ADD Elementwise Möbius addition on complex unit disk
%
% For the Poincaré disk with curvature -1:
%   z ⊕ w = (z + w) / (1 + conj(z)*w)
%
% Inputs:
%   z, w - Complex vectors of same size
%
% Output:
%   out - Möbius sum z ⊕ w (elementwise)

function out = mobius_add(z, w)

out = (z + w) ./ (1 + conj(z).*w);

end
