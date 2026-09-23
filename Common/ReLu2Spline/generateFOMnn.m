%----------------------------------------------------------------------------
% Generates a random ReLU-network FOM and its equivalent spline/kernel representation.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function nnFOM = generateFOMnn(show)

if nargin < 1
    show = false;
end

%% ===============================================================
% Parameters
% ===============================================================

n1 = 25;
n2 = 25;
n3 = 25;

target_knots = 1000;

tol = 1e-10;

%% ===============================================================
% Layer 1
%
% Deliberately distribute the first-layer breakpoints over [-5,5].
% ================================================================

A1 = linspace(-3,3,n1).';

A1 = A1 + 0.08*randn(n1,1);

xi1 = linspace(-5,5,n1).';

b1 = -A1 .* xi1;

A{1} = A1;
b{1} = b1;
c{1} = [];

%% ===============================================================
% Base random matrices for layers 2 and 3
%
% We later scale these matrices to control the complexity.
% ================================================================

A2_base = randn(n2,n1);
A3_base = randn(n3,n2);

b2_base = randn(n2,1);
b3_base = randn(n3,1);

%% ===============================================================
% Output layer
%
% Alternating signs encourage oscillatory behavior.
% ================================================================

signs = (-1).^(0:n3-1);

A4 = signs .* ...
     (0.1 + 0.4*rand(1,n3)) / sqrt(n3);

A{4} = A4;
b{4} = 0;
c{4} = 0.0;

%% ===============================================================
% Search for a scaling producing approximately 1000 knots
% ================================================================

scale_candidates = logspace(-1,1,15);

best_error = Inf;
best_scale = NaN;
best_knots = [];
best_alpha = [];
best_q1 = [];
best_q0 = [];

fprintf('\n');
fprintf('Searching for approximately %d knots...\n\n',target_knots);

fprintf(' scale          knots\n');
fprintf('----------------------\n');

for scale = scale_candidates

    % Scaled hidden layers
    A{2} = scale/sqrt(n1) * A2_base;
    b{2} = 0.4 * b2_base;

    A{3} = scale/sqrt(n2) * A3_base;
    b{3} = 0.4 * b3_base;

    c{2} = zeros(n2,1);
    c{3} = zeros(n3,1);

    % Convert to spline
    [K,alpha_tmp,q1_tmp,q0_tmp] = ...
        relu_network_to_spline(A,b,c,tol);

    Nk = numel(K);

    fprintf('%8.4f       %6d\n',scale,Nk);

    current_error = abs(Nk-target_knots);

    if current_error < best_error

        best_error = current_error;

        best_scale = scale;

        best_knots = K;
        best_alpha = alpha_tmp;

        best_q1 = q1_tmp;
        best_q0 = q0_tmp;

        best_A2 = A{2};
        best_A3 = A{3};
        best_b2 = b{2};
        best_b3 = b{3};

    end
end

%% ===============================================================
% Use best parameters
% ================================================================

A{2} = best_A2;
b{2} = best_b2;

A{3} = best_A3;
b{3} = best_b3;

knots = best_knots;
alpha = best_alpha;

q1 = best_q1;
q0 = best_q0;

fprintf('\n');
fprintf('=============================================\n');
fprintf(' Best initialization\n');
fprintf('=============================================\n');

fprintf('Architecture: R -> R^%d -> R^%d -> R^%d -> R\n', ...
    n1,n2,n3);

fprintf('Target number of knots : %d\n',target_knots);
fprintf('Actual number of knots : %d\n',numel(knots));
fprintf('Chosen scale           : %.6f\n',best_scale);

fprintf('Theoretical maximum    : %d\n', ...
    (n1+1)*(n2+1)*(n3+1)-1);

%% ===============================================================
% Direct neural-network evaluation
% ================================================================

t = linspace(-5,5,30001);

% Layer 1
z1 = A{1}*t + b{1};
z1 = max(z1,0);

% Layer 2
z2 = A{2}*z1 + b{2};
z2 = max(z2,0);

% Layer 3
z3 = A{3}*z2 + b{3};
z3 = max(z3,0);

% Output
f_nn = A{4}*z3 + b{4} + c{4}*t;

%% ===============================================================
% Spline evaluation
% ================================================================

f_spline = q1*t + q0;

for k = 1:numel(knots)

    f_spline = f_spline + ...
        alpha(k)*max(t-knots(k),0);

end

%% ===============================================================
% Kernel representation
%
% Original spline:
%
%   f(x) = q0 + q1*x
%          + sum_k alpha_k * ReLU(x-xi_k)
%
% We want to express the same function using
%
%   K(u,v) = 1 + min(u,v)
%
% where
%
%   u = x-a
%   v = xi-a
%
% and a is chosen below every knot.
% ===============================================================

%% Choose an anchor below all knots

a = min(knots) - 1;

fprintf('\n');
fprintf('=============================================\n');
fprintf(' Kernel representation\n');
fprintf('=============================================\n');

fprintf('Minimum knot : %.12e\n',min(knots));
fprintf('Anchor a     : %.12e\n',a);

%% ---------------------------------------------------------------
% Shift coordinates
% ---------------------------------------------------------------

xi_shifted = knots - a;

%% ---------------------------------------------------------------
% Derive kernel coefficients
%
% Since x-a >= 0 and xi-a >= 0,
%
%   ReLU(x-xi)
%
% can be written as
%
%   (x-a) - min(x-a,xi-a).
%
% Since
%
%   K(u,v) = 1 + min(u,v),
%
% we have
%
%   ReLU(x-xi)
%     = u - K(u,v) + 1.
%
% Therefore
%
%   f(x)
%   = q0 + q1*x
%     + sum alpha_k [u - K(u,xi_shifted) + 1]
%
% where u=x-a.
%
% Hence
%
%   f(x) = beta0 + beta1*u
%          + sum gamma_k K(u,xi_shifted)
%
% with
%
%   gamma_k = -alpha_k
%
%   beta1 = q1 + sum(alpha)
%
%   beta0 = q0 + q1*a + a? 
%
% Careful: x = u+a.
%
% q1*x = q1*u + q1*a
%
% and each hinge contributes alpha_k*(u-K+1).
%
% Therefore
%
% beta1 = q1 + sum(alpha)
%
% beta0 = q0 + q1*a + sum(alpha)
% ================================================================

gamma = -alpha;

beta1 = q1 + sum(alpha);

beta0 = q0 + q1*a + sum(alpha);

fprintf('\n');
fprintf('Kernel representation:\n\n');

fprintf('f(x) = beta0 + beta1*(x-a) + ');
fprintf('sum_k gamma_k*K(x-a,xi_k-a)\n\n');

fprintf('beta0 = %+ .12e\n',beta0);
fprintf('beta1 = %+ .12e\n',beta1);

%% ===============================================================
% Evaluate kernel representation
% ===============================================================

u = t - a;

f_kernel = beta0 + beta1*u;

for k = 1:numel(knots)

    v = xi_shifted(k);

    % K(u,v) = 1 + min(u,v)
    K = 1 + min(u,v);

    f_kernel = f_kernel + gamma(k)*K;

end

%% ===============================================================
% Compare all three representations
% ===============================================================

err_kernel = abs(f_nn-f_kernel);

fprintf('\n');
fprintf('=============================================\n');
fprintf(' Kernel verification\n');
fprintf('=============================================\n');

fprintf('Maximum |NN - kernel| : %.6e\n', ...
    max(err_kernel));

fprintf('RMS |NN - kernel|    : %.6e\n', ...
    sqrt(mean(err_kernel.^2)));

fprintf('\n');

fprintf('Maximum |spline - kernel| : %.6e\n', ...
    max(abs(f_spline-f_kernel)));

if show
    %% ===============================================================
    % Plot all three
    % ===============================================================
    
    figure('Color','w');
    
    plot(t,f_nn,'LineWidth',1.5);
    hold on;
    
    plot(t,f_kernel,':','LineWidth',1.3);
    
    xlabel('$x$','Interpreter','latex');
    ylabel('$f(x)$','Interpreter','latex');
    
    legend('Neural network', ...
           'Kernel representation', ...
           'Location','best');
    
    title(sprintf( ...
        'NN, spline and kernel representations (%d knots)', ...
        numel(knots)));
    
    grid on;
    box on;
    
    %% ===============================================================
    % Plot the kernel coefficients
    % ===============================================================
    
    figure('Color','w');
    
    stem(knots,gamma,'.');
    
    xlabel('$\xi_k$','Interpreter','latex');
    ylabel('$\gamma_k$','Interpreter','latex');
    
    title('Coefficients in the kernel basis');
    
    grid on;
    box on;
end

%% return results
nnFOM = struct;
nnFOM.nn.A = A;
nnFOM.nn.b = b;
nnFOM.nn.c = c;
nnFOM.spline.kernel_shift = a;
nnFOM.spline.beta0 = beta0;
nnFOM.spline.beta1 = beta1;
nnFOM.spline.res = gamma;
nnFOM.spline.lambda = knots;

end