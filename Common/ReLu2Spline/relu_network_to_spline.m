%----------------------------------------------------------------------------
% Converts a 1D ReLU network into its piecewise-linear spline representation.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function [knots, alpha, q1, q0] = relu_network_to_spline(A, b, c, tol)
%RELU_NETWORK_TO_SPLINE
%   Convert a 1D ReLU network into its linear-spline representation
%
%       f(t) = q1*t + q0 + sum_k alpha(k)*ReLU(t-knots(k))
%
%   The network has the form
%
%       F1(t) = A{1}*t + b{1}
%
%       Fl(t) = A{l}*ReLU(F{l-1}(t)) + c{l}*t + b{l},
%               l = 2,...,L-1
%
%       f(t)  = A{L}*ReLU(F{L-1}(t)) + c{L}*t + b{L}.
%
%   INPUT:
%       A   cell array {A1,...,AL}
%       b   cell array {b1,...,bL}
%       c   cell array {[],c2,...,cL}
%       tol numerical tolerance
%
%   OUTPUT:
%       knots  ordered spline knots xi_k
%       alpha  corresponding spline coefficients
%       q1     linear coefficient
%       q0     constant coefficient
%
%   Thus
%
%       f(t) = q1*t + q0 + sum(alpha .* max(t-knots,0))
%
%   This implements the recursive spline conversion of Algorithm 2
%   in Plonka, Riebe & Kolomoitsev (2022).

    if nargin < 4
        tol = 1e-10;
    end

    L = numel(A);

    if numel(b) ~= L || numel(c) ~= L
        error('A, b and c must have the same number of layers.');
    end

    % ---------------------------------------------------------------
    % First hidden layer:
    %
    % F1_j(t) = A1(j)*t + b1(j)
    %
    % We need the spline representation of ReLU(F1_j).
    % ---------------------------------------------------------------

    n1 = size(A{1},1);

    previous = cell(n1,1);

    for j = 1:n1
        a = A{1}(j,1);
        bb = b{1}(j);

        previous{j} = affine_relu_spline(a, bb, tol);
    end

    % ---------------------------------------------------------------
    % Process hidden layers 2,...,L-1
    % ---------------------------------------------------------------

    for ell = 2:(L-1)

        n_current = size(A{ell},1);
        current = cell(n_current,1);

        for j = 1:n_current

            % Construct the preactivation
            %
            % g_j(t) = A{ell}(j,:)*previous(t)
            %          + c{ell}(j)*t + b{ell}(j)

            g = linear_combination_splines( ...
                previous, A{ell}(j,:), c{ell}(j), b{ell}(j), tol);

            % Apply ReLU to the spline.
            current{j} = relu_of_spline(g, tol);
        end

        previous = current;
    end

    % ---------------------------------------------------------------
    % Output layer: no ReLU after the output.
    %
    % f(t) = A{L}*previous(t) + c{L}*t + b{L}
    % ---------------------------------------------------------------

    if L == 2
        % Shallow network: output directly combines ReLU(F1).
        output = linear_combination_splines( ...
            previous, A{2}, c{2}, b{2}, tol);
    else
        output = linear_combination_splines( ...
            previous, A{L}, c{L}, b{L}, tol);
    end

    knots = output.knots;
    alpha = output.alpha;
    q1 = output.q1;
    q0 = output.q0;

end


% =====================================================================
% ReLU of an affine function
%
% h(t) = ReLU(a*t+b)
%
% represented as
%
% h(t) = q1*t + q0 + alpha*ReLU(t-x)
% =====================================================================

function s = affine_relu_spline(a, b, tol)

    if abs(a) <= tol

        % Constant function
        s.q1 = 0;
        s.q0 = max(b,0);
        s.knots = [];
        s.alpha = [];

    elseif a > 0

        % ReLU(a*t+b) = a*ReLU(t-x)
        x = -b/a;

        s.q1 = 0;
        s.q0 = 0;
        s.knots = x;
        s.alpha = a;

    else

        % For a<0:
        %
        % ReLU(a*t+b)
        % = a*t+b + |a| ReLU(t-x)

        x = -b/a;

        s.q1 = a;
        s.q0 = b;
        s.knots = x;
        s.alpha = abs(a);

    end
end


% =====================================================================
% Linear combination of spline functions
%
% g(t) = sum_j w_j*s_j(t) + c*t + b
%
% All spline functions are first put onto a common knot set.
% =====================================================================

function s = linear_combination_splines(S, w, c, b, tol)

    m = numel(S);

    % Collect all knots
    all_knots = [];

    for j = 1:m
        all_knots = [all_knots, S{j}.knots]; %#ok<AGROW>
    end

    if isempty(all_knots)

        knots = [];
        alpha = [];

    else

        all_knots = sort(all_knots);

        % Merge coinciding knots.
        knots = all_knots(1);

        for k = 2:numel(all_knots)
            scale = max([1, abs(knots(end)), abs(all_knots(k))]);

            if abs(all_knots(k)-knots(end)) > tol*scale
                knots(end+1) = all_knots(k); %#ok<AGROW>
            end
        end

        alpha = zeros(size(knots));

        % Add the coefficients from each spline.
        for j = 1:m

            for k = 1:numel(S{j}.knots)

                [~,idx] = min(abs(knots-S{j}.knots(k)));

                alpha(idx) = alpha(idx) + ...
                    w(j)*S{j}.alpha(k);

            end
        end

        % Remove numerically zero coefficients.
        keep = abs(alpha) > tol;

        knots = knots(keep);
        alpha = alpha(keep);
    end

    % Linear part
    q1 = c;
    q0 = b;

    for j = 1:m
        q1 = q1 + w(j)*S{j}.q1;
        q0 = q0 + w(j)*S{j}.q0;
    end

    s.q1 = q1;
    s.q0 = q0;
    s.knots = knots;
    s.alpha = alpha;

end


% =====================================================================
% Apply ReLU to a CPL spline
%
% Given
%
%   g(t) = q1*t + q0 + sum_k alpha(k)*ReLU(t-x(k)),
%
% calculate the spline representation of
%
%   h(t) = ReLU(g(t)).
%
% =====================================================================

function s = relu_of_spline(g, tol)

    x = g.knots(:).';
    a = g.alpha(:).';

    N = numel(x);

    % ---------------------------------------------------------------
    % Linear behavior on interval i:
    %
    % g(t) = mu_i*t + eta_i
    %
    % for t in (x_i,x_{i+1})
    % ---------------------------------------------------------------

    candidates_x = [];
    candidates_a = [];

    % ---------------------------------------------------------------
    % First determine the linear part at t -> -infinity.
    % ---------------------------------------------------------------

    if g.q1 > tol

        % g(t) -> -infinity, hence ReLU(g(t)) -> 0
        q1_new = 0;
        q0_new = 0;

    elseif g.q1 < -tol

        % g(t) -> +infinity, hence ReLU(g(t)) = g(t)
        % sufficiently far to the left.
        q1_new = g.q1;
        q0_new = g.q0;

    else

        % g is constant on the leftmost interval.
        q1_new = 0;
        q0_new = max(g.q0,0);
    end

    % ---------------------------------------------------------------
    % Roots of g inside each linearity interval.
    %
    % At such a root the derivative jumps by |mu|.
    % ---------------------------------------------------------------

    for i = 0:N

        if i == 0
            left = -Inf;
            right = Inf;

            if N > 0
                right = x(1);
            end

            mu = g.q1;
            eta = g.q0;

        elseif i == N

            left = x(N);
            right = Inf;

            mu = g.q1 + sum(a(1:N));
            eta = g.q0 - sum(a(1:N).*x(1:N));

        else

            left = x(i);
            right = x(i+1);

            mu = g.q1 + sum(a(1:i));
            eta = g.q0 - sum(a(1:i).*x(1:i));

        end

        if abs(mu) > tol

            root = -eta/mu;

            if root > left + tol*max(1,abs(root)) && ...
               root < right - tol*max(1,abs(root))

                candidates_x(end+1) = root; %#ok<AGROW>
                candidates_a(end+1) = abs(mu); %#ok<AGROW>
            end
        end
    end

    % ---------------------------------------------------------------
    % Existing knots.
    %
    % If g(x_k)>0, the derivative jump of ReLU(g) is simply
    % alpha_k.
    %
    % If g(x_k)<0, it is zero.
    %
    % If g(x_k)=0, use the left/right slopes explicitly.
    % ---------------------------------------------------------------

    for k = 1:N

        xk = x(k);

        mu_left = g.q1 + sum(a(1:k-1));
        mu_right = mu_left + a(k);

        gx = g.q1*xk + g.q0 + ...
             sum(a .* max(xk-x,0));

        if gx > tol*max(1,abs(gx))

            jump = a(k);

        elseif gx < -tol*max(1,abs(gx))

            jump = 0;

        else

            % g(x_k)=0
            jump = max(mu_right,0) - max(mu_left,0);

        end

        if abs(jump) > tol
            candidates_x(end+1) = xk; %#ok<AGROW>
            candidates_a(end+1) = jump; %#ok<AGROW>
        end
    end

    % ---------------------------------------------------------------
    % Sort and merge all candidate knots.
    % ---------------------------------------------------------------

    if isempty(candidates_x)

        s.knots = [];
        s.alpha = [];

    else

        [candidates_x,perm] = sort(candidates_x);
        candidates_a = candidates_a(perm);

        knots = candidates_x(1);
        alpha = candidates_a(1);

        for k = 2:numel(candidates_x)

            scale = max([1,abs(knots(end)),abs(candidates_x(k))]);

            if abs(candidates_x(k)-knots(end)) <= tol*scale

                alpha(end) = alpha(end) + candidates_a(k);

            else

                knots(end+1) = candidates_x(k); %#ok<AGROW>
                alpha(end+1) = candidates_a(k); %#ok<AGROW>

            end
        end

        keep = abs(alpha) > tol;

        s.knots = knots(keep);
        s.alpha = alpha(keep);
    end

    s.q1 = q1_new;
    s.q0 = q0_new;

end