%----------------------------------------------------------------------------
% Computes the RKHS-norm error between two kernel-slice basis representations.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function err = RKHSErrKerSlice(res_k, lambda_k, tres_j, tlambda_j, xi)
%RKHSERRKERSLICE Compute RKHS error between FOM and ROM given kernel slice
%representations
arguments (Input)
    res_k % linear coefficients of FOM
    lambda_k % kernel centers of FOM
    tres_j % linear coefficients of ROM
    tlambda_j % kernel centers of ROM
    xi % kernel (callback)
end

arguments (Output)
    err
end

% Coefficient vector of residual
c = [res_k; -tres_j];

% Kernel centers of residual
lambda = [lambda_k; tlambda_j]; 

% Compute error
err = RKHS_inner(xi, c, lambda, c, lambda);
err = sqrt(err);

end