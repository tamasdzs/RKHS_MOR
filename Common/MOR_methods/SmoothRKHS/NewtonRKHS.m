%----------------------------------------------------------------------------
% Newton-Raphson method (via PyTorch autodiff) to find the optimal kernel centers of a smooth-RKHS ROM.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function [tres, tlambda] = NewtonRKHS(c, lamb, tlamb0, xi, xi_args, bounds, max_iter, err_tol)
% Algorithm 6.1 of the article. Returns the optimal kernel centers of the
% ROM. USES DEEP LEARING TOOLBOX for automatic differentiation. ->
% Currently only works for REAL kernels
arguments (Input)
    c % Residuals of FOM
    lamb % Kernel centers of FOM
    tlamb0 % Initial guess for kernel centers of ROM
    xi % Kernel (callback)
    xi_args % Any additional arguments needed to define kernel (struct) -> this is for python
    bounds % Search interval
    max_iter = 30
    err_tol = 10^(-10);
end

arguments (Output)
    tres
    tlambda
end

%% Set up python
xistr = func2str(xi);
xistr = xistr(7:end); % Removes @(x,y) from beginning. No spaces should be here

% Get the directory of the currently running MATLAB script
[scriptDir, ~, ~] = fileparts(mfilename('fullpath'));

% Check if this specific directory is already in the Python path
if count(py.sys.path, scriptDir) == 0
    % Insert the absolute path of your script's folder into Python's path
    insert(py.sys.path, int32(0), scriptDir);
end
% Force reload module
py.importlib.reload(py.importlib.import_module('RKHSNewtonFJ'));

%% Set up Newton-Raphson iteration
over = false;
curr_it = 0;
tlambda = tlamb0;
Objective = @(tl) formJac(c, lamb, xistr, tl, xi_args);

%% Run iteration
while ~over
    curr_it = curr_it + 1;
    
    [E, J] = Objective(tlambda);

    % Search direction
    p = - pinv(J)*E;

    % Call line search script
    [tlambda_next, alpha, succ] = Armijo(Objective, J, tlambda, p, bounds);

    % Compute current error, display info
    curr_error = norm(E); % Compute the current error
    % Display iteration info: current error, iteration number, and min/max of tlambda
    fprintf('Iter %d: error = %.6e, tlambda_min = %.6e, tlambda_max = %.6e, step size = %.6e, success = %.6e\n', ...
        curr_it, curr_error, min(tlambda(:)), max(tlambda(:)), norm(alpha), succ);
    if curr_error < err_tol || curr_it >= max_iter
        over = true; % Exit condition for the iteration
    end

    if succ
        tlambda = tlambda_next;
    else
        over = true;
    end
end

% Compute linear coefficients of projection
r = length(tlambda);
Gram = buildGramMatrix(tlambda, xi, r);
tres = projectVr(c, lamb, tlambda, Gram, r, xi);

end