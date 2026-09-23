%----------------------------------------------------------------------------
% Evaluates orthonormal RKHS basis functions produced by RKHS_GS_Chol.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function F = RKHS_eval_basis(x, xi, c, alpha)
%RKHS_EVAL_BASIS Evaluate orthonormal RKHS basis functions
%
% Inputs:
%   x      - evaluation points (m x 1)
%   xi     - reproducing kernel function handle, xi(x,y)
%   c      - cell array of coefficients from RKHS_GS_Chol
%   alpha  - cell array of knots from RKHS_GS_Chol
%
% Output:
%   F      - matrix (m x n), where F(:,k) = f_k(x)

    m = length(x);
    n = length(c);

    F = zeros(m, n);

    for k = 1:n
        coeffs = c{k};
        knots  = alpha{k};

        for j = 1:length(coeffs)
            F(:,k) = F(:,k) + coeffs(j) * xi(x, knots(j));
        end
    end
end