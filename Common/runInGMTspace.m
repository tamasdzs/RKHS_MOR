%----------------------------------------------------------------------------
% Runs a MOR method in a GMT-transformed RKHS, recomputing the FOM's GMT representation.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function [FOM_orig, FOM_hat, ROM_orig, ROM_hat] = runInGMTspace(xi, xi_hat, res_k, ...
    lambda_k, gamma, gamma_inv, r, action, epsi, epsi_hat, runWeak)
%RUNINGMTSPACE Run a MOR method in a transformed RKHS using
%GMT-transformation
% INPUT:
% - xi: kernel of original space
% - xi_hat: kernel of ambient space
% - res_k: residuals of FOM in original space
% - lambda_k: kernel centers of FOM in original space
% - gamma: function handle, bijection between \Omega and \hat{\Omega}
% - gamma_inv: inverse of gamma
% - action: function handle, algorithm to be run in ambient RKHS (MOR method)
%
% OUTPUT:
% - FOM: struct with GMT_coeffs, GMT_kernel params and GMT kernel centers
% of FOM in original space
% - FOM_hat: struct with GMT_coeffs, GMT_kernel params and GMT kernel centers
% of FOM in ambient space
arguments (Input)
    xi
    xi_hat
    res_k
    lambda_k
    gamma
    gamma_inv
    r
    action
    epsi = 0.01
    epsi_hat = 0.01
    runWeak = true
end

arguments (Output)
    FOM_orig
    FOM_hat
    ROM_orig
    ROM_hat
end

%% Make sure everything is column vector
res_k = res_k(:);
lambda_k = lambda_k(:);
n = length(res_k);

%% Original space -> Generate GMT representation of FOM

% Compute coefficients of GMT-functions in kernel-slice basis
[gmt_ker_coeffs, lambda_gmt] = RKHS_GS_Chol(xi, lambda_k, epsi);

% Compute GMT-Fourier coefficients of FOM
c_gmt = zeros(n, 1);
for k=1:n
    c_gmt(k) = RKHS_inner(xi, res_k, lambda_k, gmt_ker_coeffs{k}, lambda_gmt{k});
end

FOM_orig = struct;
FOM_orig.coeffs = c_gmt;
FOM_orig.gmt_coeffs_tight = gmt_ker_coeffs;
FOM_orig.gmt_lambda_tight = lambda_gmt;

%% Move to ambient space
hat_lambda_k = gamma(lambda_k);
[gmt_ker_coeffs_ambient, lambda_gmt_ambient] = ...
    RKHS_GS_Chol(xi_hat, hat_lambda_k, epsi_hat);

FOM_hat = struct;
FOM_hat.coeffs = c_gmt;
FOM_hat.gmt_coeffs_tight = gmt_ker_coeffs_ambient;
FOM_hat.gmt_lambda_tight = lambda_gmt_ambient;

res_hat_k = zeros(n, 1);
for k=1:n
    res_hat_k(1:k) = res_hat_k(1:k) + ...
        c_gmt(k).*gmt_ker_coeffs_ambient{k}(1:k).';
end

% Run MOR Method in ambient space
tlambda_hat_j = action(c_gmt, gmt_ker_coeffs_ambient, ...
    lambda_gmt_ambient, r);

% Compute ROM parameters in ambient space
[rom_gmt_ker_coeffs_ambient, rom_lambda_gmt_ambient] = ...
    RKHS_GS_Chol(xi_hat, tlambda_hat_j, epsi_hat);

% Compute GMT-coeffs of ROM -> it is a projection onto the subspace defined
% by the kernel slices corresponding to tlambda_hat_j
cr_gmt_j = zeros(r, 1);
for j = 1:r
    cr_gmt_j(j) = RKHS_inner(xi_hat, res_hat_k, hat_lambda_k, ...
        rom_gmt_ker_coeffs_ambient{j}, rom_lambda_gmt_ambient{j});
end

% Compute kernel slice basis coefficients of ROM (for completeness)
tres_hat_j = zeros(r, 1);
for j = 1:r
    tres_hat_j(1:j) = tres_hat_j(1:j) + ...
        cr_gmt_j(j).*rom_gmt_ker_coeffs_ambient{j}(1:j).';
end

if runWeak
    % Compute full GMT-basis (describing ROM - FOM) in ambient space
    [full_gmt_ker_coeffs_ambient, full_lambda_gmt_ambient] = ...
        RKHS_GS_Chol(xi_hat, [hat_lambda_k; tlambda_hat_j], epsi_hat);
    
    M = n+r;
    
    ROM_c_gmt_full = zeros(M, 1);
    FOM_c_gmt_full = zeros(M, 1);
    for k=1:M
        ROM_c_gmt_full(k) = RKHS_inner(xi_hat, tres_hat_j, tlambda_hat_j, ...
            full_gmt_ker_coeffs_ambient{k}, full_lambda_gmt_ambient{k});
        FOM_c_gmt_full(k) = RKHS_inner(xi_hat, res_hat_k, hat_lambda_k, ...
            full_gmt_ker_coeffs_ambient{k}, full_lambda_gmt_ambient{k});
    end
end

% ROM
ROM_hat = struct;
ROM_hat.coeffs = cr_gmt_j;
ROM_hat.gmt_coeffs_tight = rom_gmt_ker_coeffs_ambient;
ROM_hat.gmt_lambda_tight = rom_lambda_gmt_ambient;
ROM_hat.lambda = rom_lambda_gmt_ambient{end};
ROM_hat.res = tres_hat_j;

if runWeak
    ROM_hat.coeffs_full_basis = ROM_c_gmt_full;
    ROM_hat.gmt_ker_coeffs_full = full_gmt_ker_coeffs_ambient;
    ROM_hat.gmt_lambda_full = full_lambda_gmt_ambient;
end

% FOM
FOM_hat.lambda = hat_lambda_k;
FOM_hat.res = res_hat_k;

if runWeak
    FOM_hat.coeffs_full_basis = FOM_c_gmt_full;
    FOM_hat.gmt_ker_coeffs_full = full_gmt_ker_coeffs_ambient;
    FOM_hat.gmt_lambda_full = full_lambda_gmt_ambient;
end

%% Return to original space
tlambda_j = gamma_inv(tlambda_hat_j); 

if runWeak
    % Full basis
    [gmt_ker_coeffs_full, lambda_gmt_full] = RKHS_GS_Chol(xi, [lambda_k; tlambda_j], epsi);
    
    % FOM
    FOM_orig.res = res_k;
    FOM_orig.lambda = lambda_k;
    FOM_orig.coeffs_full_basis = FOM_c_gmt_full;
    FOM_orig.gmt_ker_coeffs_full = gmt_ker_coeffs_full;
    FOM_orig.gmt_lambda_full = lambda_gmt_full;
    
    % Compute ROM coefficients in kernel basis
    tres_j = zeros(M, 1);
    for j = 1:M
        tres_j(1:j) = tres_j(1:j) + ...
            ROM_c_gmt_full(j).*gmt_ker_coeffs_full{j}(1:j).';
    end

end

[gmt_ker_coeffs, lambda_gmt] = RKHS_GS_Chol(xi, tlambda_j, epsi);

% Project to subspace in H determined by tlmabda_j
cr_gmt_ROM = zeros(r, 1);
for k=1:r
    cr_gmt_ROM(k) = RKHS_inner(xi, FOM_orig.res, ...
         FOM_orig.lambda, gmt_ker_coeffs{k}, lambda_gmt{k});
end

% Compute kernel-slice basis coeffs of projection
tres = zeros(r, 1);
for j = 1:r
    tres(1:j) = tres(1:j) + ...
        cr_gmt_ROM(j).*gmt_ker_coeffs{j}(1:j).';
end

% ROM
ROM_orig = struct;
ROM_orig.coeffs = cr_gmt_ROM;
ROM_orig.gmt_coeffs_tight = gmt_ker_coeffs;
ROM_orig.gmt_lambda_tight = lambda_gmt;
ROM_orig.res_full = tres_j;
ROM_orig.res = tres;

if runWeak
    ROM_orig.lambda = lambda_gmt_full{end};
    ROM_orig.coeffs_full_basis = ROM_c_gmt_full;
    ROM_orig.gmt_ker_coeffs_full = gmt_ker_coeffs_full;
    ROM_orig.gmt_lambda_full = lambda_gmt_full;
end

end