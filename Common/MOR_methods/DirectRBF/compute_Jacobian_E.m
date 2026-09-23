%----------------------------------------------------------------------------
% Computes the Wirtinger derivatives of the RBF equilibrium-function error vector.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function [J_z, J_zbar] = compute_Jacobian_E(tilde_lambda, lambda, c, gamma, d, A)
    % COMPUTE_JACOBIAN_E Computes Wirtinger derivatives dE/d(tilde_lambda) and dE/d(conj(tilde_lambda))
    
    r = length(tilde_lambda);
    
    % Differences & Kernel Matrices
    D_tilde = tilde_lambda - tilde_lambda.';          % (r x r)
    A = exp(-gamma * abs(D_tilde).^2);                % (r x r)
    
    D_G = tilde_lambda - lambda.';                    % (r x n)
    K_G = exp(-gamma * abs(D_G).^2);                  % (r x n)
    
    % --- Step 1: Derivative of projection coefficients d wrt tilde_lambda_l and conj(tilde_lambda_l) ---
    dd_dz = zeros(r, r);
    dd_dzbar = zeros(r, r);
    
    % G derivatives at tilde_lambda
    dG_dz = -gamma * (K_G .* conj(D_G)) * c;          % (r x 1)
    dG_dzbar = -gamma * (K_G .* D_G) * c;             % (r x 1)
    
    for l = 1:r
        % dA/d(tilde_lambda_l) and dA/d(conj(tilde_lambda_l))
        dA_dz_l = zeros(r, r);
        dA_dzbar_l = zeros(r, r);
        
        for m = 1:r
            if m ~= l
                % Row l and Col l entries
                dA_dz_l(l, m) = -gamma * conj(D_tilde(l, m)) * A(l, m);
                dA_dz_l(m, l) =  gamma * conj(D_tilde(m, l)) * A(m, l);
                
                dA_dzbar_l(l, m) = -gamma * D_tilde(l, m) * A(l, m);
                dA_dzbar_l(m, l) =  gamma * D_tilde(m, l) * A(m, l);
            end
        end
        
        % dg/d(tilde_lambda_l)
        dg_dz_l = zeros(r, 1);
        dg_dz_l(l) = dG_dz(l);
        
        dg_dzbar_l = zeros(r, 1);
        dg_dzbar_l(l) = dG_dzbar(l);
        
        % Implicit derivative solve: A * dd = (dg - dA * d)
        dd_dz(:, l) = A \ (dg_dz_l - dA_dz_l * d);
        dd_dzbar(:, l) = A \ (dg_dzbar_l - dA_dzbar_l * d);
    end
    
    % --- Step 2: Assemble J_z and J_zbar ---
    J_z = zeros(r, r);
    J_zbar = zeros(r, r);
    
    for j = 1:r
        for l = 1:r
            % --- 1. Partial wrt tilde_lambda_l ---
            term1_z = 0;
            if j == l
                term1_z = (gamma^2) * sum(c .* (conj(D_G(j, :)).').^2 .* K_G(j, :).');
            end
            
            % Derivative of PV_G_prime(j) wrt tilde_lambda_l
            term2_z = 0;
            for m = 1:r
                if m == j, continue; end
                
                % Direct derivative wrt tilde_lambda
                if j == l
                    d_kernel = -gamma * conj(D_tilde(j, m)) * A(j, m);
                    term2_z = term2_z - gamma * d(m) * conj(D_tilde(j, m)) * d_kernel;
                elseif m == l
                    d_kernel = gamma * conj(D_tilde(j, m)) * A(j, m);
                    term2_z = term2_z - gamma * d(m) * conj(D_tilde(j, m)) * d_kernel;
                end
                
                % Derivative through d_m
                term2_z = term2_z - gamma * dd_dz(m, l) * conj(D_tilde(j, m)) * A(j, m);
            end
            
            J_z(j, l) = term1_z - term2_z;
            
            % --- 2. Partial wrt conj(tilde_lambda_l) ---
            term1_zbar = 0;
            if j == l
                term1_zbar = -gamma * sum(c .* (1 - gamma * abs(D_G(j, :)).').^2 .* K_G(j, :).');
            end
            
            % Derivative of PV_G_prime(j) wrt conj(tilde_lambda_l)
            term2_zbar = 0;
            for m = 1:r
                if m == j, continue; end
                
                if j == l
                    d_diff = 1;
                    d_kernel = -gamma * D_tilde(j, m) * A(j, m);
                    term2_zbar = term2_zbar - gamma * d(m) * (d_diff * A(j, m) + conj(D_tilde(j, m)) * d_kernel);
                elseif m == l
                    d_diff = -1;
                    d_kernel = gamma * D_tilde(j, m) * A(j, m);
                    term2_zbar = term2_zbar - gamma * d(m) * (d_diff * A(j, m) + conj(D_tilde(j, m)) * d_kernel);
                end
                
                % Derivative through d_m
                term2_zbar = term2_zbar - gamma * dd_dzbar(m, l) * conj(D_tilde(j, m)) * A(j, m);
            end
            
            J_zbar(j, l) = term1_zbar - term2_zbar;
        end
    end
end