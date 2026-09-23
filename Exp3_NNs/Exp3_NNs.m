%----------------------------------------------------------------------------
% Experiment 3: DWR-driven RKHS reduction of a ReLU-network surrogate, compared against EIM/pruning baselines.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

%% Clear and close all
clear all;
close all;

%% Seed random generator
rng(20); % 8

%% Load needed directories
addpath("../Common");
addpath("../Common/MOR_methods/Hyperbolic_H2");
addpath("../Common/ReLu2Spline");
addpath("../Common/splineFitting");
%addpath("../matlab2tikz/src/"); % For exporting tikz figures

%% Set up output directory
scriptDir = fileparts(mfilename('fullpath'));
outputDir = fullfile(scriptDir, "Output");
if ~exist(outputDir, "dir")
    mkdir(outputDir);
end

%% Load FOM
nnFOM = generateFOMnn(false); % True means show nn and spline form on a fig

%% Set up the problem

% Sobolev kernel 
delta = nnFOM.spline.kernel_shift;

xi = @(x, y) 1 + min(x-delta, y-delta);

% Load parameters of FOM
lambda = nnFOM.spline.lambda;
res = nnFOM.spline.res;
n = numel(lambda);

% Set reduced order
r = [50, 60, 70, 80, 90, 100];
test_num = length(r);

% specify r for which we want to plot the approximation
r_plot_ind = 4;

% Compression ratio
cr = (2*r+2)./(2*n);

% H2(D) kernel
xi_hat = @(z, w) 1./(1 - z.*conj(w));

% gamma
d = max(abs(lambda))+abs(delta);
gamma = @(x) x./d; % For H2(D)

% gamma^(-1)
gamma_inv = @(z) z .* d;

%% Stats & Holders
runtimes = struct;
runtimes.prop = zeros(test_num, 1);
runtimes.eim = zeros(test_num, 1);
runtimes.propeim = zeros(test_num, 1);
runtimes.prune = zeros(test_num, 1);

rkhs_err = struct;
rkhs_err.prop = zeros(test_num, 1);
rkhs_err.eim = zeros(test_num, 1);
rkhs_err.propeim = zeros(test_num, 1);

lsq_err = struct;
lsq_err.prop = zeros(test_num, 1);
lsq_err.eim = zeros(test_num, 1);
lsq_err.propeim = zeros(test_num, 1);
lsq_err.prune = zeros(test_num, 1);

improvement = struct;
improvement.prop.rkhs = zeros(test_num, 1);
improvement.prop.lsq = zeros(test_num, 1);
improvement.propeim.rkhs = zeros(test_num, 1);
improvement.propeim.lsq = zeros(test_num, 1);

% Parameters for GMT basis generation
epsi = 10^(-16);
epsi_hat = 10^(-16);

%% Loop over r
for k=1:test_num

    rr = r(k);

    % Print test ID
    disp("--------------------------------------------------");
    fprintf("Running test %d/%d; r=%d\n", k, test_num, rr);

    %% Set up and perform the MOR in H2(D) -> no direct method is possible here
    
    % Callback to H2(D) iteration
    action = @(fom_coeffs, gmt_coeffs, gmt_centers, rr) ...
        NewtonFRinH2(fom_coeffs, gmt_coeffs, gmt_centers, ...
        rr, xi, delta, lambda, res, gamma);
    
    % Callback to H2(D) iteration with EIM init
    action_eim = @(fom_coeffs, gmt_coeffs, gmt_centers, rr) ...
        NewtonFRinH2EIM(fom_coeffs, gmt_coeffs, gmt_centers, ...
        rr, xi, delta, lambda, res, gamma);

    % Heuristic initialization
    tic
    [ FOM, ~, ROM, ~ ] = runInGMTspace(xi, xi_hat, res, ...
        lambda, gamma, gamma_inv, rr, action, epsi, epsi_hat);
    runtimes.prop(k) = toc;

    % EIM initialization
    tic
    [ ~, ~, ROMeim, ~ ] = runInGMTspace(xi, xi_hat, res, ...
        lambda, gamma, gamma_inv, rr, action_eim, epsi, epsi_hat);
    runtimes.propeim(k) = toc;

    %% Evaluate current choice of r

    % Evaluation grid
    N = 1000;
    t = linspace(min(lambda), max(lambda), N);

    % Evaluate FOM and ROMs
    FOM_eval = eval_kernel_model_GMT(t, FOM.coeffs, FOM.gmt_coeffs_tight, ...
        FOM.gmt_lambda_tight, xi);
    
    pROM_eval = eval_kernel_model_GMT(t, ROM.coeffs, ROM.gmt_coeffs_tight, ...
        ROM.gmt_lambda_tight, xi);
    
    pROM_eval_eim = eval_kernel_model_GMT(t, ROMeim.coeffs, ROMeim.gmt_coeffs_tight, ...
        ROMeim.gmt_lambda_tight, xi);

    % Baseline methods
    
    % I. Free-knot splines with variable projection
    FOM_fit = @(x) eval_kernel_model(xi, FOM.res, FOM.lambda, x);
    tic
    [eim_lambda, eim_res, predict_fn] = fit_r_knots(FOM_fit, [delta max(lambda)], rr, delta);
    runtimes.eim(k) = toc;
    
    EIM = predict_fn(t);
    
    % II. Pruning
    tic
    nnPruned = prune_relu_network(nnFOM,rr/n);
    runtimes.prune(k) = toc;

    prNN_eval = evaluate_relu_network(nnPruned, t.');
    FOMnn_eval = evaluate_relu_network(nnFOM, t.');

    % Compute stats
    
    % LSQ-error on a discrete grid \approx L_2
    lsq_err.prop(k) = sum((real(FOM_eval) - real(pROM_eval)).^2)/N;
    lsq_err.propeim(k) = sum((real(FOM_eval) - real(pROM_eval_eim)).^2)/N;
    lsq_err.eim(k) = sum((real(FOM_eval) - real(EIM)).^2)/N;
    lsq_err.prune(k) = sum((real(FOMnn_eval) - real(prNN_eval)).^2)/N;

    improvement.prop.lsq(k) = lsq_err.eim(k) - lsq_err.prop(k);
    improvement.propeim.lsq(k) = lsq_err.eim(k) - lsq_err.propeim(k);
    
    % RKHS norm-error
    rel = sqrt(RKHS_inner(xi, FOM.res, FOM.lambda, FOM.res, FOM.lambda));
    
    rkhs_err.prop(k) = sqrt(RKHS_inner(xi, [FOM.res; -ROM.res], [FOM.lambda; ROM.gmt_lambda_tight{end}.'], ...
         [FOM.res; -ROM.res], [FOM.lambda; ROM.gmt_lambda_tight{end}.']))/rel;

    rkhs_err.propeim(k) = sqrt(RKHS_inner(xi, [FOM.res; -ROMeim.res], [FOM.lambda; ROMeim.gmt_lambda_tight{end}.'], ...
         [FOM.res; -ROMeim.res], [FOM.lambda; ROMeim.gmt_lambda_tight{end}.']))/rel;

    rkhs_err.eim(k) = sqrt(RKHS_inner(xi, [FOM.res; -eim_res], [FOM.lambda; eim_lambda], ...
         [FOM.res; -eim_res], [FOM.lambda; eim_lambda]))/rel;
    
    improvement.prop.rkhs(k) = rkhs_err.eim(k) - rkhs_err.prop(k);
    improvement.propeim.rkhs(k) = rkhs_err.eim(k) - rkhs_err.propeim(k);

    %% Plot
    if k==r_plot_ind
        G = abs(FOM_eval + nnFOM.spline.beta0 + nnFOM.spline.beta1.*t.');
        G_p = abs(pROM_eval + nnFOM.spline.beta0 + nnFOM.spline.beta1.*t.');
        G_pE = abs(pROM_eval_eim + nnFOM.spline.beta0 + nnFOM.spline.beta1.*t.');
        G_E = abs(EIM + nnFOM.spline.beta0 + nnFOM.spline.beta1.*t.');

        figure;
        subplot(221);
        semilogy(t, G, 'LineWidth', 3); hold on;
        semilogy(t, G_p, 'LineWidth', 2);
        legend('F', 'G_p', 'r--', 'interpreter', 'latex');
        xlabel('$\Omega = [\Delta, T]$', 'Interpreter', 'latex');
        ylabel('$log(|F(x)|)$','Interpreter', 'latex');
        grid on;
        axis tight;
        drawnow;

        subplot(222);
        semilogy(t, G, 'LineWidth', 3); hold on;
        semilogy(t, G_E, 'g--', 'LineWidth', 2);
        legend('F', 'G_E', 'interpreter', 'latex');
        xlabel('$\Omega = [\Delta, T]$', 'Interpreter', 'latex');
        ylabel('$log(|F(x)|)$','Interpreter', 'latex');
        grid on;
        axis tight;
        drawnow;

        subplot(2,2,[3, 4]);
        semilogy(t, G, 'LineWidth', 3); hold on;
        semilogy(t, G_pE, 'c--', 'LineWidth', 2);
        legend('F', 'G_pE', 'interpreter', 'latex');
        xlabel('$\Omega = [\Delta, T]$', 'Interpreter', 'latex');
        ylabel('$log(|F(x)|)$','Interpreter', 'latex');
        grid on;
        axis tight;
        drawnow;

        % Save to .csv
        % Make sure all vectors are column vectors
        t   = t(:);
        G   = G(:);
        G_p = G_p(:);
        G_pE = G_pE(:);
        G_E = G_E(:);
        
        % Create table
        data = table(t, G, G_p, G_pE, G_E);

        % Write to CSV
        writetable(data, fullfile(outputDir, 'nnfit.csv'));
    end
end

%% Save & print results
format long;

% Ensure r is a column vector
r_col = cr(:);

% Runtimes CSV
T_runtimes = table(r_col, runtimes.prop, runtimes.eim, runtimes.propeim, runtimes.prune, ...
    'VariableNames', {'cr', 'Prop', 'EIM', 'PropEIM', 'Prune'});
report_table('RUNTIMES', T_runtimes, 'runtimes.csv', outputDir);

% RKHS Errors CSV
T_rkhs = table(r_col, rkhs_err.prop, rkhs_err.eim, rkhs_err.propeim, ...
    'VariableNames', {'cr', 'Prop', 'EIM', 'PropEIM'});
report_table('RKHS ERRORS', T_rkhs, 'rkhs_errors.csv', outputDir);

% Least-Squares Errors CSV
T_lsq = table(r_col, lsq_err.prop, lsq_err.eim, lsq_err.propeim, lsq_err.prune, ...
    'VariableNames', {'cr', 'Prop', 'EIM', 'PropEIM', 'Prune'});
report_table('LSQ ERRORS', T_lsq, 'lsq_errors.csv', outputDir);

% Improvement by proposed
T_imp_lsq = table(r_col, improvement.prop.lsq, improvement.propeim.lsq, ...
    'VariableNames', {'cr', 'Prop', 'PropEIM'});
report_table('IMPROVEMENT (LSQ)', T_imp_lsq, 'improvement_lsq.csv', outputDir);

T_imp_rkhs = table(r_col, improvement.prop.rkhs, improvement.propeim.rkhs, ...
    'VariableNames', {'cr', 'Prop', 'PropEIM'});
report_table('IMPROVEMENT (RKHS)', T_imp_rkhs, 'improvement_rkhs.csv', outputDir);

%% ----- Figures ----

% Bar plot of LSQ error w.r.t. r
figure;
subplot(221);
bar(cr, [lsq_err.prune, lsq_err.prop, lsq_err.eim, lsq_err.propeim]);
legend('$F^{p}$', '$G_r^{p}$', '$G_r^{E}$', '$G_r^{pE}$', 'interpreter', 'latex');
xlabel('Compression ratio');
ylabel('$E^{MSE}$', 'interpreter', 'latex');
grid on;
axis tight;
yscale log;

% Write to CSV
lsqErrComp = table(cr(:), lsq_err.prune(:), lsq_err.prop(:), lsq_err.eim(:), lsq_err.propeim(:), ...
    'VariableNames', {'cr', 'Prune', 'Prop', 'EIM', 'PropEIM'});
writetable(lsqErrComp, fullfile(outputDir, 'lsqErrComp.csv'));

subplot(222);
bar(cr, [rkhs_err.prop, rkhs_err.eim, rkhs_err.propeim]);
legend('$G_r^{p}$', '$G_r^{E}$', '$G_r^{pE}$', 'interpreter', 'latex');
xlabel('Compression ratio');
ylabel('$E^{H}$', 'interpreter', 'latex');
grid on;
axis tight;
yscale log;

% Write to CSV
rkhsErrComp = table(cr(:), rkhs_err.prop(:), rkhs_err.eim(:), rkhs_err.propeim(:), ...
    'VariableNames', {'cr', 'Prop', 'EIM', 'PropEIM'});
writetable(rkhsErrComp, fullfile(outputDir, 'rkhsErrComp.csv'));

subplot(223);
bar(cr, [improvement.prop.lsq, improvement.propeim.lsq]);
legend('$I^{p}$', '$I^{pE}$', 'interpreter', 'latex');
xlabel('Compression ratio');
ylabel('$E^{MSE}(G^E) - E^{MSE}(G_r)$', 'interpreter', 'latex');
grid on;
axis tight;
yscale log;

% Write to CSV
lsqImprove = table(cr(:), improvement.prop.lsq(:), improvement.propeim.lsq(:), ...
    'VariableNames', {'cr', 'Prop', 'PropEIM'});
writetable(lsqImprove, fullfile(outputDir, 'lsqImprove.csv'));

subplot(224);
bar(cr, [improvement.propeim.rkhs]);
legend('$I^{pE}$', 'interpreter', 'latex');
xlabel('Compression ratio');
ylabel('$E^{H}(G^E) - E^{H}(G_r)$', 'interpreter', 'latex');
grid on;
axis tight;
yscale log;

% Write to CSV
rkhsImprove = table(cr(:), improvement.propeim.rkhs(:), 'VariableNames', {'cr', 'PropEIM'});
writetable(rkhsImprove, fullfile(outputDir, 'rkhsImprove.csv'));

%%  ----- Utility functions -----
function report_table(title, T, filename, outputDir)
%REPORT_TABLE Print a banner + table to the console and export it to CSV
    width = 72;
    banner = repmat('=', 1, width);
    padLeft = floor(max(width - strlength(title), 0) / 2);
    fprintf('\n%s\n%s%s\n%s\n', banner, blanks(padLeft), title, banner);
    disp(T);
    writetable(T, fullfile(outputDir, filename));
end
function rom_centers = NewtonFRinH2EIM(fom_coeffs, gmt_coeffs, gmt_centers, r, xi, delta, lambda_o, res_o, gamma)
    n = length(fom_coeffs);

    % Compute residuals and mirror-image poles of FOM
    
    % Mirror image poles
    lambda = gmt_centers{end}.';

    % residuals
    res = zeros(n, 1);
    for k = 1:n
        res(1:k) = res(1:k) + ...
            fom_coeffs(k).*gmt_coeffs{k}(1:k).';
    end

    % Initialize with EIM
    FOM_cb = @(t) eval_kernel_model(xi, res_o, lambda_o, t);
    [tlambda0, ~, ~] = fit_r_knots(FOM_cb, [delta max(lambda_o)], r, delta);
    tlambda0 = gamma(tlambda0);

    % hyper parameters of Newton iteration
    maxErr = 10^(-80);
    maxIt = 20;

    [rom_centers, ~, ~] = ...
        NewtonFR(res, lambda, tlambda0, [], maxIt, maxErr);
    rom_centers = conj(rom_centers(r+1:end));
end

function rom_centers = NewtonFRinH2(fom_coeffs, gmt_coeffs, gmt_centers, r, xi, delta, lambda_o, res_o, gamma)
    n = length(fom_coeffs);

    % Compute residuals and mirror-image poles of FOM
    
    % Mirror image poles
    lambda = gmt_centers{end}.';

    % residuals
    res = zeros(n, 1);
    for k = 1:n
        res(1:k) = res(1:k) + ...
            fom_coeffs(k).*gmt_coeffs{k}(1:k).';
    end

    % Initialize
    FOM_cb = @(t) eval_kernel_model(xi, res_o, lambda_o, t);
    N = 1000;
    tlambda0 = zeros(r, 1);
    tlambda0(1) = lambda(1);
    tlambda0(r) = lambda(end);
    t = linspace(min(lambda_o), max(lambda_o), N);
    F = FOM_cb(t);
    ddF = diff(diff(F));
    [~, inds] = findpeaks(abs(ddF), 'SortStr', 'descend');
    inds = inds(2:r-1);
    tlambda0(2:r-1) = gamma(t(inds)).';

    % hyper parameters of Newton iteration
    maxErr = 10^(-80);
    maxIt = 20;

    [rom_centers, ~, ~] = ...
        NewtonFR(res, lambda, tlambda0, [], maxIt, maxErr);
    rom_centers = rom_centers(r+1:end);
end