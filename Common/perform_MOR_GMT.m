%----------------------------------------------------------------------------
% Wrapper performing GMT-based model order reduction and weak-basis ROM construction.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function [FOM, ROM, FOMhat, ROMhat] = perform_MOR_GMT(xi, xi_hat, gamma, gamma_inv, ...
    res_k, lambda_k, r, MOR_method)
%PERFORM_MOR_GMT Transofrm a MOR problem to an ambient RKHS, run MOR_method
%and return the results.
arguments (Input)
    xi
    xi_hat
    gamma
    gamma_inv
    res_k
    lambda_k
    r
    MOR_method
end

arguments (Output)
    FOM
    ROM
    FOMhat
    ROMhat
end

%% Run GMT-based MOR in ambient space, return results in both spaces
[ FOM, FOMhat, ROM, ROMhat ] = runInGMTspace(xi, xi_hat, res_k, ...
    lambda_k, gamma, gamma_inv, r, MOR_method);

end