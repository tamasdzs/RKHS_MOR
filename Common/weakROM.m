%----------------------------------------------------------------------------
% Expresses a projected GMT ROM in the weak (full) GMT basis.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function [c, WV] = weakROM(ROM, ROM_hat, xi_hat)
%WEAKROM Computes the basis functions and r coefficients of a ROM given in
%GMT basis. -> order is r, but no longer associated with r kernel slices
arguments (Input)
    ROM
    ROM_hat
    xi_hat
end

arguments (Output)
    c % weak representation coeffs
    WV % GMT-coefficients of basis funcitons
end

%% Retrieve "tight" and "full" GMT functions in original and ambient RKHSs

% Ambient space
v_hat_gmt_c = ROM_hat.gmt_coeffs_tight;
v_hat_gmt_lambda = ROM_hat.gmt_lambda_tight;

w_hat_gmt_c = ROM_hat.gmt_ker_coeffs_full;
w_hat_gmt_lamdba = ROM_hat.gmt_lambda_full;

% Original space
v_c = ROM.coeffs;
w_c = ROM.coeffs_full_basis;

r = length(v_c);
M = length(w_c);

%% Retrieve basis functions in original space

% First, express the reduced basis v_hat in the basis of w_hat -> ambient
% space

% GMT coefficients of v_j
WV = zeros(M, r);
for k=1:M
    for j=1:r
        WV(k, j) = RKHS_inner(xi_hat, v_hat_gmt_c{j}, v_hat_gmt_lambda{j}, ...
            w_hat_gmt_c{k}, w_hat_gmt_lamdba{k});
    end
end

% Now generate the GMT coefficients of the new basis in the original space
c = WV \ w_c;
end