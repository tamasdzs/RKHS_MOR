%----------------------------------------------------------------------------
% Experiment 1: polynomial-RKHS norm-optimal MOR, with and without the GMT transformation.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

%% Clear & close everything
clear all;
close all;

%% Clear cache for python calls
clear classes;   % Wipes MATLAB's cache of external classes/modules
clear functions; % Wipes MATLAB's cache of functions
clear java;      % Forces a deeper flush of the JVM/external pathways

%% Add needed paths
addpath("../Common");
addpath("../Common/MOR_methods/Hyperbolic_H2");
addpath("../Common/MOR_methods/SmoothRKHS");
%addpath("../matlab2tikz/src/"); % For exporting tikz figures

%% Seed random generator
rng("default");

%% Set up MOR problem
probID = "P100_H2D_n100";
runtimes = struct;

%% 0. Retrieve problem specification

% Retrieve MOR problem specifications
[n, res_k, lambda_k, gamma, gamma_inv, xi, xi_hat, xi_args] = ...
    setUpProblem(probID);
pfull = computeAlgebraicCoeffs(res_k, lambda_k, n);

% Set ROM order
r = 5;

% Generate dataset (x_k, y_k)
x_k = lambda_k;
y_k = eval_kernel_model(xi, res_k, lambda_k, x_k);

%% 1. Non-GMT based optimization in the polynomial RKHS

% Hyperparameters of optimization
tol = 10^(-10);
max_it = 100;
middle_indices = 2 : (n - 1);
random_middle_idx = middle_indices(randperm(length(middle_indices), r - 2));
inds = [1, sort(random_middle_idx), n];
tlambda0 = lambda_k(inds);
bounds = [-0.995, 0.995]; % Define a (a subset of) Omega, for the Newton-Raphson method + Armijo

% Perform MOR in original, polynomial space
tic;
[tres, tlambda] = NewtonRKHS(res_k, lambda_k, tlambda0, xi, xi_args, bounds, max_it, tol);
runtimes.NoGMT = toc;
%% 2. GMT-based transformative method

% The method to be used in the ambient space
ambient_method = @(fom_coeffs, gmt_coeffs, gmt_centers, r) ...
    Hyperbolic_H2(fom_coeffs, gmt_coeffs, gmt_centers, r);

% Retrieve FOM & ROM
tic;
[FOMgmt, ROMgmt, FOMhat, ROMhat] = perform_MOR_GMT(xi, xi_hat, gamma, gamma_inv, ...
    res_k, lambda_k, r, ambient_method);
runtimes.GMT = toc;

% Express weak ROM with r basis functions
[c_weak, WV] = weakROM(ROMgmt, ROMhat, xi_hat);

%% 3. Best r and 2r-1 degree polynomial fits
tic;
Prc = polyfit(x_k, y_k, r-1);
Pr = polyval(Prc, x_k);
runtimes.Pr = toc;
tic;
P2rc = polyfit(x_k, y_k, 2*r-1);
P2r = polyval(P2rc, x_k);
runtimes.P2r = toc;

%% 4. Evaluate Metrics

% a) MSE on point set
GrWeak = eval_ROM_in_weak_basis(x_k, xi, c_weak, WV, ROMgmt); 
GrWeakErr = sum((GrWeak - y_k).^2)/n; % Weak model GMT

GrProj = eval_kernel_model_GMT(x_k, ROMgmt.coeffs, ...
    ROMgmt.gmt_coeffs_tight, ROMgmt.gmt_lambda_tight, xi);
GrProjErr = sum((GrProj - y_k).^2)/n; % Strong model GMT

GrPol = eval_kernel_model(xi, tres, tlambda, x_k);
GrPolErr = sum((GrPol - y_k).^2)/n; % Strong model no GMT

PrErr = sum((Pr - y_k).^2)/n; % Best r-1 degree fit

P2rErr = sum((P2r - y_k).^2)/n; % Best 2r-1 degree fit

fprintf('Error summary (MSE):\n');
fprintf('  GrPolErr  (No GMT, strong polynomial RKHS)  : %12.6e\n', GrPolErr);
fprintf('  GrWeakErr (GMT, weak basis)                 : %12.6e\n', GrWeakErr);
fprintf('  GrProjErr (GMT, strong)                     : %12.6e\n', GrProjErr);
fprintf('  PrErr     (best degree-%d fit)              : %12.6e\n', r-1, PrErr);
fprintf('  P2rErr    (best degree-%d fit)              : %12.6e\n', 2*r-1, P2rErr);

% b) RKHS norm errors
GrWeakErrRKHS = norm(FOMgmt.coeffs_full_basis - ROMgmt.coeffs_full_basis);
GrProjErrRKHS = norm(FOMgmt.coeffs_full_basis - computeCoeffsProj(ROMgmt, xi));
GrPolErrRKHS = RKHSErrKerSlice(res_k, lambda_k, tres, tlambda, xi);
PrErrRKHS = norm(pfull - [zeros(1, n-r) Prc]');
P2rErrRKHS = norm(pfull - [zeros(1, n-2*r) P2rc]');

fprintf('\nRKHS errors (norm):\n');
fprintf('  GrPolErrRKHS  (No GMT, strong polynomial RKHS)  : %12.6e\n', GrPolErrRKHS);
fprintf('  GrWeakErrRKHS (GMT, weak basis)                 : %12.6e\n', GrWeakErrRKHS);
fprintf('  GrProjErrRKHS (GMT, strong projection)          : %12.6e\n', GrProjErrRKHS);
fprintf('  PrErr     (best degree-%d fit)              : %12.6e\n', r-1, PrErrRKHS);
fprintf('  P2rErr    (best degree-%d fit)              : %12.6e\n', 2*r-1, P2rErrRKHS);

% c) Runtimes comparison
fprintf('\nRuntimes (seconds):\n');
fields = fieldnames(runtimes);
for i = 1:numel(fields)
    fname = fields{i};
    fprintf('  %s: %12.6e\n', fname, runtimes.(fname));
end

%% Plot results

figure;
plot(x_k, y_k, 'ko', 'MarkerSize', 10, 'MarkerFaceColor', 'k'); hold on;
plot(x_k, GrPol, 'rx', 'LineWidth', 3, 'MarkerFaceColor', 'r');
plot(x_k, GrProj, 'gx', 'LineWidth', 4, 'MarkerFaceColor', 'b');
plot(x_k, GrWeak, 'mx', 'LineWidth', 3, 'MarkerFaceColor', 'm');
plot(x_k, Pr, 'bx', 'LineWidth', 3, 'MarkerFaceColor', 'g');
plot(x_k, P2r, 'cx', 'LineWidth', 3, 'MarkerFaceColor', 'c');
grid on;
axis tight;
legend('Dataset', 'No GMT', 'GMT - weak', 'GMT - projection', 'Best r-1 degree fit', 'Best 2r-1 degree fit');
xlabel("$x_k$", 'Interpreter', 'latex', 'FontSize', 20);
ylabel("$y_k$", 'Interpreter', 'latex', 'FontSize', 20);

figure;
semilogy((GrPol - y_k).^2, 'r', 'LineWidth', 3); hold on;
semilogy((GrProj - y_k).^2, 'g', 'LineWidth', 3);
semilogy((GrWeak - y_k).^2, 'm', 'LineWidth', 3);
semilogy((Pr - y_k).^2, 'b', 'LineWidth', 3);
semilogy((P2r - y_k).^2, 'c', 'LineWidth', 3);
xlabel("$x_k$", 'Interpreter', 'latex', 'FontSize', 20);
ylabel("$(G_r(x_k) - y_k)^2$", 'Interpreter', 'latex', 'FontSize', 20);
grid on;
legend('No GMT', 'GMT - projection', 'GMT - weak', 'Best r-1 degree fit', 'Best 2r-1 degree fit');

%% Export results

scriptDir = fileparts(mfilename('fullpath'));
outputDir = fullfile(scriptDir, "Output");
if ~exist(outputDir, "dir")
    mkdir(outputDir);
end

% Export to pfit.csv
pfitTable = table(x_k, y_k, GrPol, GrProj, GrWeak, Pr, P2r);
pfitTable.Properties.VariableNames = {'x_k', 'y_k', 'GrPol', 'GrProj', 'GrWeak', 'Pr', 'P2r'};
writetable(pfitTable, fullfile(outputDir, 'pfit.csv'));
disp('Data successfully exported to Output/pfit.csv!');

% Export to perr.csv
perrTable = table(x_k, (GrPol - y_k).^2, (GrProj - y_k).^2, (GrWeak - y_k).^2, (Pr - y_k).^2, (P2r - y_k).^2);
perrTable.Properties.VariableNames = {'x_k', 'GrPol', 'GrProj', 'GrWeak', 'Pr', 'P2r'};
writetable(perrTable, fullfile(outputDir, 'perr.csv'));
disp('Data successfully exported to Output/perr.csv!');

%% Helper functions

% Hyperbolic_H2 method
function rom_centers = Hyperbolic_H2(fom_coeffs, gmt_coeffs, gmt_centers, r)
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

    % Initialize from actual poles for simplicity
    inds = randperm(n, r);
    tlambda0 = lambda(inds);

    % hyper parameters of Newton iteration
    maxErr= 10^(-10);
    maxIt = 100;

    [rom_centers, ~, ~] = ...
        NewtonFR(res, lambda, tlambda0, [], maxIt, maxErr);
    rom_centers = rom_centers(r+1:end);
end

% Compute full basis GMT coefficients of projected ROM
function c = computeCoeffsProj(ROM, xi)
    n = length(ROM.coeffs_full_basis);
    r = length(ROM.coeffs);
    c = zeros(n, 1);
    for k=1:n
        for j=1:r
            c(k) = c(k) + ROM.coeffs(j)*RKHS_inner(xi, ...
                ROM.gmt_coeffs_tight{j}, ROM.gmt_lambda_tight{j}, ...
                ROM.gmt_ker_coeffs_full{k}, ROM.gmt_lambda_full{k});
        end
    end
end

function c = computeAlgebraicCoeffs(res_k, lambda_k, n)
    c = zeros(n, 1);
    for j=1:n
        c(j) = sum(res_k .* lambda_k.^(j-1));
    end
end