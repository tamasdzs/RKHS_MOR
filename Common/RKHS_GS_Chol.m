%----------------------------------------------------------------------------
% Builds an orthonormal RKHS basis via Gram matrix + Cholesky factorization.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function [c, alpha] = RKHS_GS_Chol(xi, lambda, epsi)
%RKHS_GS_CHOL Orthonormal basis via Gram matrix + Cholesky (Supports Complex Knots)
%
% Inputs:
%   xi      - reproducing kernel function handle, xi(x,y)
%   lambda  - vector of knots (n x 1), can be complex
%
% Outputs:
%   c       - cell array of coefficients (row vectors) 
%   alpha   - cell array of knots (same for all k)

    n = length(lambda);
    lambda = lambda(:); % Ensure column vector
    
    % --- Step 1: build Gram matrix of normalized kernels ---
    diagVals = zeros(n, 1);
    for i = 1:n
        diagVals(i) = xi(lambda(i), lambda(i));
    end
    
    % Guard against nonpositive or tiny diagonal values (keep real for norms)
    diagVals = max(real(diagVals), 0);
    epsdiag = 1e-16;
    diagVals = diagVals + epsdiag;
    
    K = zeros(n, n);
    for i = 1:n
        for j = 1:n
            % Note: For complex kernels, ensure proper evaluation
            K(i,j) = xi(lambda(i), lambda(j)) / sqrt(diagVals(i) * diagVals(j));
        end
    end
    
    % Ensure Hermitian using conjugate transpose (') instead of non-conjugate (')
    K = (K + K') / 2;
    
    % Regularize tiny numerical issues
    epsilon = epsdiag * norm(K, 'fro');
    K = K + epsilon * eye(n);
    
    % --- Step 2: Cholesky factorization for complex matrices ---
    % R is upper-triangular such that R' * R = K
    R = chol(K);
    
    % --- Step 3: compute coefficients ---
    % Solve R * V = I  =>  V = inv(R)
    V = R \ eye(n);   
    
    c = cell(1, n);
    alpha = cell(1, n);
    invSqrtDiag = 1 ./ sqrt(diagVals); % n x 1
    
    for k = 1:n
        % For complex coefficients, maintain conjugate consistency where necessary
        coeffs = V(:, k) .* invSqrtDiag;   
        c{k} = coeffs.';                  % store as row vector
        alpha{k} = lambda.';              % same knots for all
    end
end