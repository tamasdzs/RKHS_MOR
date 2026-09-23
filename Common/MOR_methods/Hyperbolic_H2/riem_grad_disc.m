%----------------------------------------------------------------------------
% Converts a Euclidean gradient into a Riemannian gradient on the complex unit disk.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------
%
% RIEM_GRAD_DISC Convert Euclidean gradient to Riemannian gradient
%
% Convert Euclidean gradient to Riemannian gradient
% grad f(z) = (1/lambda(z)^2) * nabla_E f(z)

function gR = riem_grad_disc(z, gE)
lam = 2 ./ (1 - abs(z).^2);
gR = gE ./ (lam.^2);
end