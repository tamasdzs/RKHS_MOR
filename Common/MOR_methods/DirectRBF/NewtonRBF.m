%----------------------------------------------------------------------------
% Newton-based zero-finding scheme for the RBF equilibrium function (direct/no-transform ROM).
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function [tilde_lambda, norm_E] = NewtonRBF(res, lambda, tres_init, gamma, max_it, etol, step_size)
%NEWTONRBF Run Newton based zero finding scheme for RBF-equilibrium
%function
arguments (Input)
    res
    lambda
    tres_init
    gamma
    max_it = 100
    etol = 10^(-11)
    step_size = 1
end

arguments (Output)
    tilde_lambda
    norm_E
end

% TODO: make this nicer: Levenberg-Marquardt?
origState = warning('off', 'all');

%% Set up problem
tilde_lambda = tres_init;
r = length(tres_init);

fprintf('Iter \t ||E||_2\n');
fprintf('---------------------\n');

for iter = 1:max_it
    [E, d, A, ~] = compute_E(tilde_lambda, lambda, res, gamma);
    norm_E = norm(E);
    fprintf('%2d \t %e\n', iter, norm_E);
    
    if norm_E < etol
        fprintf('Converged in %d iterations!\n', iter);
        break;
    end
    
    % Compute Jacobians
    [J_z, J_zbar] = compute_Jacobian_E(tilde_lambda, lambda, res, gamma, d, A);
    
    % Form augmented Wirtinger Jacobian system
    J_aug = [zeros(size(J_z)),         J_zbar; 
             conj(J_zbar), zeros(size(conj(J_z)))];
         
    E_aug = [E; conj(E)];
    
    % Solve Newton step
    delta_aug = - J_aug \ E_aug;
    
    % Extract delta_lambda (first r elements)
    delta_lambda = delta_aug(r+1:end);
    
    % Step update with basic line search / dampening
    tilde_lambda = tilde_lambda + step_size * delta_lambda;
end

warning(origState);
end