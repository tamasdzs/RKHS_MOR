%----------------------------------------------------------------------------
% Elementwise exponential map on the complex unit disk via the Moebius addition.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------
%
% EXPMAP_DISC Elementwise exponential map on complex unit disk via Möbius
%
% The exponential map from z in direction v (tangent vector) is:
%   Exp_z(v) = z ⊕ tanh(λ(z)|v|/2) * v/|v|
% where λ(z) = 2/(1-|z|^2) is the conformal factor
%
% Inputs:
%   z - Complex vector (base points in disk)
%   v - Complex vector (tangent vectors, same shape as z)
%
% Output:
%   z_next - Result of exponential map

function z_next = expmap_disc(z, v)
nv  = abs(v);
if nv <2*eps
    z_next = z; % No movement if v is zero
else
    lam = 2 ./ (1 - abs(z).^2);              % lambda(z)
    u = tanh((lam .* nv)/2) .* (v(:)./nv); %check that u is not ones
    z_next = mobius_add(z, u);
end



end
