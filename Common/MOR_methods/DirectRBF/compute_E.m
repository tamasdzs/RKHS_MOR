%----------------------------------------------------------------------------
% Evaluates the RBF equilibrium-function error vector and its projection coefficients.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function [E, d, A, g] = compute_E(tilde_lambda, lambda, c, gamma)
    % COMPUTE_E Evaluates the error vector E(tilde_lambda)
    % inputs:
    %   tilde_lambda : (r x 1) vector of target complex centers
    %   lambda       : (n x 1) vector of source complex centers
    %   c            : (n x 1) vector of complex coefficients
    %   gamma        : positive scalar kernel length scale parameter

    % Gram matrix A and evaluation vector g
    D_tilde = tilde_lambda - tilde_lambda.';          % D_tilde(m,p) = tilde_lambda_m - tilde_lambda_p
    A = exp(-gamma * abs(D_tilde).^2);
    
    D_G = tilde_lambda - lambda.';                    % D_G(m,k) = tilde_lambda_m - lambda_k
    K_G = exp(-gamma * abs(D_G).^2);
    g = K_G * c;
    
    % Projection coefficients
    d = A \ g;
    
    % Compute G'(tilde_lambda_j) wrt z
    G_prime = -gamma * (K_G .* conj(D_G)) * c;
    
    % Compute (P_V[G])'(tilde_lambda_j) wrt z
    % Note: Diagonal term (m = j) in D_tilde is 0, inherently handling the diagonal case
    PV_G_prime = -gamma * (A .* conj(D_tilde)) * d;
    
    % Residual error vector
    E = G_prime - PV_G_prime;
end