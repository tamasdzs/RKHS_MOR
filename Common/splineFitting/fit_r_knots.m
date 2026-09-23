%----------------------------------------------------------------------------
% Greedily selects r knots of a kernel-spline model using an empirical-interpolation-style method.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function [knots, c, predict_fn] = fit_r_knots(f_handle, domain, r, delta)
    % FIT_EXACT_R_KNOTS Greedily selects exactly r knots using EIM.
    %
    % Inputs:
    %   f_handle - Function handle for f(x), e.g., @(x) sin(2*pi*x)
    %   domain   - [a, b] interval vector
    %   r        - Exact number of basis functions / knots to place
    
    a = domain(1); 
    b = domain(2);
    
    knots = zeros(r, 1);
    c = zeros(r, 1);
    
    % Step 1: Initialize first knot at the absolute maximum of |f(x)|
    neg_abs_f = @(x) -abs(f_handle(x));
    [knots(1), ~] = find_global_min_1d(neg_abs_f, a, b, 2);
    
    % Step 2: Iteratively add remaining r-1 knots
    for k = 1:r
        % Compute coefficients for current knots via collocation
        K_mat = 1 + bsxfun(@min, knots(1:k) - delta, knots(1:k)' - delta);
        y_vec = f_handle(knots(1:k));
        c(1:k) = K_mat \ y_vec;
        
        if k < r
            % Define residual handle: R(x) = |f(x) - s_k(x)|
            s_k = @(x) (1 + bsxfun(@min, x(:) - delta, knots(1:k)' - delta)) * c(1:k);
            neg_residual = @(x) -abs(f_handle(x) - s_k(x));
            
            % Search domain for maximum residual location
            [knots(k+1), ~] = find_global_min_1d(neg_residual, a, b, 4);
        end
    end
    
    % Return final function handle
    predict_fn = @(x) (1 + bsxfun(@min, x(:) - delta, knots' - delta)) * c;
end

function [x_min, f_min] = find_global_min_1d(func, a, b, num_subintervals)
    % Multi-start 1D optimizer using fminbnd across sub-intervals
    grid = linspace(a, b, num_subintervals);
    best_val = Inf;
    x_min = a;
    
    for i = 1:(num_subintervals-1)
        [x_cand, val] = fminbnd(func, grid(i), grid(i+1));
        if val < best_val
            best_val = val;
            x_min = x_cand;
        end
    end
    f_min = best_val;
end