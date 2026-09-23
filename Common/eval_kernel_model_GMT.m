%----------------------------------------------------------------------------
% Evaluates a model expressed in the GMT kernel-slice basis.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function F = eval_kernel_model_GMT(z, c, c_gmt, lambda_gmt, xi)
    z=z(:);
    N = length(z);
    F = zeros(N, 1);
    n = length(c);
    Phi = RKHS_eval_basis(z, xi, c_gmt, lambda_gmt);
    for k=1:n
        F = F + c(k)*Phi(:,k);
    end
end