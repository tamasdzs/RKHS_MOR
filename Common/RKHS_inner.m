%----------------------------------------------------------------------------
% Computes the RKHS inner product of two kernel-slice expansions.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function ip = RKHS_inner(xi, alpha, X, beta, Y)
%RKHS_INNER_PRODUCT Computes inner product of two RKHS kernel expansions
%
% Inputs:
%   xi    - function handle: xi(x, y)
%   alpha - (m x 1) complex coefficients for function a
%   X     - (d x m) or (m x d): knots for function a
%   beta  - (n x 1) complex coefficients for function b
%   Y     - (d x n) or (n x d): knots for function b
%
% Output:
%   ip    - complex scalar inner product <a, b>

    % Ensure column vectors
    alpha = alpha(:);
    beta  = beta(:);

    m = length(alpha);
    n = length(beta);

    % Compute Gram matrix K_ij = xi(X_i, Y_j)
    K = zeros(n, m);

    for j = 1:m
        K(:,j) = xi(Y, X(j));
    end

    % Inner product: alpha^* K beta
    ip = beta' * K * alpha;
end