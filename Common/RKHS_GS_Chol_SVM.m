%----------------------------------------------------------------------------
% Builds an orthonormal RKHS basis via Gram matrix + Cholesky factorization (SVM-experiment variant).
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function [c, alpha] = RKHS_GS_Chol_SVM(xi, lambda, epsi)
%RKHS_GS_CHOL_SVM Orthonormal basis via Gram matrix + Cholesky
%
% Inputs:
%   xi      - reproducing kernel function handle, xi(x,y)
%   lambda  - vector of knots (n x 1)
%
% Outputs:
%   c       - cell array of coefficients (row vectors) so that each
%             orthonormal function is sum_j c{k}(j) * xi(., alpha{k}(j))
%   alpha   - cell array of knots (same for all k)

    if nargin < 3
        epsi = 0.01;
    end

    n = length(lambda);

    % --- Step 1: build Gram matrix of normalized kernels ---
    % g_i = xi(., lambda(i)) / sqrt(xi(lambda(i),lambda(i)))
    % K(i,j) = <g_i, g_j> = xi(lambda(i),lambda(j)) / sqrt(xi(lambda(i),lambda(i)) * xi(lambda(j),lambda(j)))
    K = zeros(n,n);
    diagVals = zeros(n,1);
    for i = 1:n
        diagVals(i) = xi(lambda(i), lambda(i));
        if abs(diagVals(i)) < 10^(-8)
            diagVals(i) = diagVals(i) + 10^(-8);
        end
    end

    % guard against nonpositive or tiny diagonal values
    for i = 1:n
        for j = 1:n
            K(i,j) = xi(lambda(i), lambda(j))/sqrt(diagVals(i)*diagVals(j));
        end
    end

    % Ensure Hermitian (numerical safety)
    K = (K + K') / 2;

    K = K + epsi * norm(K, 'fro') * eye(size(K));

    R = chol(K);

    % --- Step 3: compute coefficients ---
    % The orthonormal vectors in the basis of normalized kernels are columns of inv(R).
    % Each orthonormal function f_k = sum_j v_jk * g_j, where v = inv(R)
    V = R \ eye(n);   % inv(R)

    % Convert coefficients w.r.t. original (unnormalized) kernels xi(.,lambda(j)):
    % g_j = xi(.,lambda(j)) / sqrt(xi(lambda(j),lambda(j)))
    % so coefficients for xi(.,lambda(j)) are v_jk / sqrt(diagVals(j))
    c = cell(1,n);
    alpha = cell(1,n);
    invSqrtDiag = 1 ./ sqrt(diagVals(:)); % n x 1

    for k = 1:n
        coeffs = V(:,k) .* invSqrtDiag;   % column vector of coefficients for xi(.,lambda)
        c{k} = coeffs.';                  % store as row vector
        alpha{k} = lambda(:).';           % same knots for all
    end
end
