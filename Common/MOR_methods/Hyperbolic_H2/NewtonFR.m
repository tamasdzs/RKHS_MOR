%----------------------------------------------------------------------------
% Hybrid Newton method to find zeros of the Hyperbolic_H2 equilibrium function.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------
%
% NEWTONFR Hybrid Newton method to find zeros of the equilibrium function
%
%  Proposed hybrid Newton method to find zeros of the equilibrium function.

function [a_est, err, h2_hist] = NewtonFR(c, alpha, a0, afix, maxit, epsilon)

if nargin < 4
    afix = [];
    maxit = 100;
    epsilon = 1*10^(-10);
    fi = linspace(-pi, pi, 512);
    T = exp(1i*fi);
end

if nargin < 5
    maxit = 100;
    epsilon = 1*10^(-10);
    fi = linspace(-pi, pi, 512);
    T = exp(1i*fi);
end

n = length(a0);
a_est = [a0; conj(a0)];
over = 0;
currit = 0;
h2_hist = [];

while ~over
    [~, Jinv] = formJacobianVec(c, alpha, conj(a_est(n+1:end)), afix);
    F = formFVec(c, alpha, conj(a_est(n+1:end)), afix);
    
    %% R-update
    gE = Jinv*F; % Euc Gradient
    
    a_est_cand = a_est - gE;
    
    if any(abs(a_est_cand(n+1:end)) >= 1)
        gR = riem_grad_disc(conj(a_est), gE); % Riemannian gradient
        a_est_cand = expmap_disc(a_est, -gR);
        a_est_cand = proj_disc(a_est_cand, 0.05);
        disp("R");
    end
    a_est = a_est_cand;

    currit = currit + 1;
    err = norm(F, "inf");
    over = (err < epsilon) || (currit > maxit);
    
    u = conj(a_est(n+1:end));
    h2 = H2err(alpha, c, u);
    h2_hist(end+1) = h2;
    msg = ['Iteration: ', num2str(currit), '; Error: ', num2str(err), '; H2: ', num2str(h2)];
    disp(msg);
end



end

