%----------------------------------------------------------------------------
% Loads the FOM, gamma map and kernels for a chosen benchmark problem.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function [n, res_k, lambda_k, gamma, gamma_inv, xi, xi_hat, xi_args] = setUpProblem(probID)
%SETUPPROBLEM Load FOM, gamma and kernels for original and ambient RKHS
arguments (Input)
    probID
end

arguments (Output)
    n
    res_k
    lambda_k
    gamma
    gamma_inv
    xi
    xi_hat
    xi_args
end

allowedIDs = fetchProblemList();

%% Sobolev - orig, H2(D) - ambient, n=10
if strcmp(probID, allowedIDs(1))
    n = 10;

    % Kernels of original & ambient RKHSs
    xi = @(x,y) 1 + min(x, y); % Original RKHS W^1_0([-1,1])
    xi_hat = @(z, w) 1./(1 - z.*conj(w)); % Ambient RKHS H2(D)
    
    % Maps between Omega & hat{Omega}
    gamma = @(x) -0.9 + ... 
      max(0, min(1, x)) * (0.9 - (-0.9)); 
    gamma_inv = @(x) (max(-0.9, min(0.9, x)) ... 
        - (-0.9)) / (0.9 - (-0.9));

    res_k = 0.1 + 0.5*rand(n,1); % Linear params of FOM
    lambda_k =sort(0.9*rand(1, n)); % Kernel centers of FOM
    xi_args = [];

%% Sobolev - orig, H2(D) - ambient, n=100
elseif strcmp(probID, allowedIDs(2))
    n = 100;

    % Kernels of original & ambient RKHSs
    xi = @(x,y) 1 + min(x, y); % Original RKHS W^1_0([-1,1])
    xi_hat = @(z, w) 1./(1 - z.*conj(w)); % Ambient RKHS H2(D)
    
    % Maps between Omega & hat{Omega}
    gamma = @(x) -0.99 + ... 
      max(0, min(1, x)) * (0.99 - (-0.99)); 
    gamma_inv = @(x) (max(-0.99, min(0.99, x)) ... 
        - (-0.99)) / (0.99 - (-0.99));

    % Initial knots
    lambda_k = sort(0.99*rand(1, n));          

    % weights
    k = 0:n-1;
    res_k = 3 * sin(2.5 * pi * k / (n-1)) .* (1 + 0.5 * randn(1, n));
    xi_args = [];

%% Sobolev - orig, H2(D) - ambient, n=3000
elseif strcmp(probID, allowedIDs(3))
    n = 3000;

    % Kernels of original & ambient RKHSs
    xi = @(x,y) 1 + min(x, y); % Original RKHS W^1_0([-1,1])
    xi_hat = @(z, w) 1./(1 - z.*conj(w)); % Ambient RKHS H2(D)
    
    % Maps between Omega & hat{Omega}
    gamma = @(x) -0.99 + ... 
      max(0, min(1, x)) * (0.99 - (-0.99)); 
    gamma_inv = @(x) (max(-0.99, min(0.99, x)) ... 
        - (-0.99)) / (0.99 - (-0.99));

    % Initial knots
    lambda_k = sort(0.99*rand(1, n));          

    % weights
    k = 0:n-1;
    res_k = 3 * sin(2.5 * pi * k / (n-1)) .* (1 + 0.5 * randn(1, n));
    xi_args = [];
elseif strcmp(probID, allowedIDs(4)) % Orig: P_100(-1,1), Ambient: H2(D), n = 100
    n = 100;
    xi = @(x,y) (1 - (x.*y).^(n))./(1 - x.*y);
    xi_hat = @(z, w) 1./(1 - z.*conj(w)); % Ambient RKHS H2(D)

    gamma = @(x) x;
    gamma_inv = @(x) x;

    res_k = -0.5 + rand(n, 1);
    lambda_k = linspace(-0.99, 0.99, n)';
    xi_args = struct;
    xi_args.n = n;
else
    error( "Problem ID %s not recognized. Please choose from %s", ...
        probID, join(allowedIDs, " ,") )
end