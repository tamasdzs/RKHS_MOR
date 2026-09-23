%----------------------------------------------------------------------------
% Experiment 2: builds the SVM classifier FOM and its direct/GMT reduced-order models.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

%% Exp2_SVM.m
% SVM model-order reduction experiment.
%
% This script builds the FOM (from the trained SVM) and its ROMs, and
% stores them in one .mat file. Evaluation, tables and plots for the
% article are computed separately by SVM_ROM_Postprocess.
clear classes;   % Wipes MATLAB's cache of external classes/modules
clear functions; % Wipes MATLAB's cache of functions
clear java;      % Forces a deeper flush of the JVM/external pathways
clear all;

clearvars; close all;

cd(fileparts(mfilename('fullpath')));
addpath("../Common");
addpath("../Common/MOR_methods/Hyperbolic_H2");
addpath("../Common/MOR_methods/DirectRBF");

%% User settings
DATASET = "FCCOMO";
r_values = [30, 100, 200];          % reduced order(s); loops over each value
SAVE_ROM_MODELS = true;

MODEL_DIR = fullfile('.', 'train_svm', 'trained_model');
GS_FOM_TOL = 1e-6;                 % GS tolerance for FOM GMT representation

ONLY_PROJ = true ;     % true: projected GMT ROM only
                      % false: weak + projected GMT ROM

rng('default');

%% Load trained SVM FOM

m = load(fullfile(MODEL_DIR, 'FOM.mat'));
res_k = double(m.dual_coef);
sv_matrix = double(m.support_vectors);
intercept = double(m.intercept);
gamma_val = double(m.gamma_val);
classes_arr = double(m.classes(:));
te_samples = double(m.te_samples);
te_labels = double(m.te_labels(:));

n = size(sv_matrix, 1);
n_feat = size(sv_matrix, 2);
assert(n_feat == 2, 'Only n_feat=2 supported.');

%% Encode support vectors and test samples as complex points
xi = @(z,w) exp(-gamma_val .* abs(z - w).^2);
xi_hat = @(z,w) 1./(1 - z.*conj(w));
gamma_map = @(z) z;
gamma_inv = @(z) z;
lambda_k = sv_matrix(:,1) + 1i * sv_matrix(:,2);
z_eval = te_samples(:,1) + 1i * te_samples(:,2);

%% Compute (or reuse) the FOM's GMT representation
% Cached in the model file so it isn't recomputed on every run.
has_FOM_GMT = ...
    isfield(m, 'c_gmt') && ...
    isfield(m, 'gmt_ker_coeffs') && ...
    isfield(m, 'lambda_gmt') && ...
    isfield(m, 'GS_FOM_TOL');
same_FOM_tol = has_FOM_GMT && isequal(m.GS_FOM_TOL, GS_FOM_TOL);

if ~has_FOM_GMT || ~same_FOM_tol
    [gmt_ker_coeffs, lambda_gmt] = RKHS_GS_Chol_SVM(xi, lambda_k, GS_FOM_TOL);
    c_gmt = zeros(n, 1);
    for k=1:n
        c_gmt(k) = RKHS_inner_SVM(xi, res_k, lambda_k, gmt_ker_coeffs{k}, lambda_gmt{k});
    end
    m.c_gmt = c_gmt;
    m.gmt_ker_coeffs = gmt_ker_coeffs;
    m.lambda_gmt = lambda_gmt;
    m.GS_FOM_TOL = GS_FOM_TOL;
    save(fullfile(MODEL_DIR, 'FOM.mat'), '-struct', 'm');
else
    % Reuse previously computed FOM GMT representation
    c_gmt = m.c_gmt;
    gmt_ker_coeffs = m.gmt_ker_coeffs;
    lambda_gmt = m.lambda_gmt;

    fprintf(['[FOM GMT HIT] Reusing precomputed FOM GMT representation.\n' ...
             '    GS_FOM_TOL = %.3e\n' ...
             '    RKHS_GS_Chol_SVM skipped.\n\n'], GS_FOM_TOL);
end

fprintf('  n_SV = %d | gamma = %.4f\n', n, gamma_val);
if isfield(m, 'train_size_used')
    fprintf('SVM training samples used: %d\n', double(m.train_size_used(1)));
end
fprintf('\n');

%% Loop over reduced orders

for r = r_values

    fprintf('=== Reduced order r = %d ===\n\n', r);

    %% Store FOM and all ROMs in a common format
    savedModels = struct;

    savedModels.FOM = struct;
    savedModels.FOM.name = 'FOM';
    savedModels.FOM.representation = 'kernel_slices';
    savedModels.FOM.coeffs = res_k;
    savedModels.FOM.lambda = lambda_k;
    savedModels.FOM.support_vectors = [real(lambda_k), imag(lambda_k)];
    savedModels.FOM.intercept = intercept;
    savedModels.FOM.gamma_val = gamma_val;
    savedModels.FOM.classes = classes_arr;


    %% Loading logics:
    bundle_changed = false;
    romFile = fullfile(MODEL_DIR, sprintf('svm_roms_r%d.mat', r));

    has_DIRECT = false;
    has_GMTProj = false;
    has_GMTWeak = false;


    if isfile(romFile)

        fprintf('[ROM FILE FOUND] Loading existing bundle:\n');
        fprintf('    %s\n\n', romFile);

        bundle = load(romFile);

        if isfield(bundle, 'savedModels')
            savedModels = bundle.savedModels;
        else
            savedModels = struct;
        end

        if isfield(bundle, 'experimentData')
            experimentData = bundle.experimentData;
        end

        has_DIRECT = isfield(savedModels, 'NoTransform');

        has_GMTProj = ...
        isfield(savedModels, 'GMTProj') && ...
        isfield(savedModels.GMTProj, 'coeffs') && ...
        isfield(savedModels.GMTProj, 'gmt_coeffs_tight') && ...
        isfield(savedModels.GMTProj, 'gmt_lambda_tight');

        has_GMTWeak = ...
        isfield(savedModels, 'GMTWeak') && ...
        isfield(savedModels.GMTWeak, 'ROM') && ...
        isfield(savedModels.GMTWeak.ROM, 'coeffs_full_basis');

    else

        fprintf('[ROM FILE NOT FOUND] No stored ROM bundle for r = %d.\n', r);
        fprintf('    New file will be: %s\n\n', romFile);

    end
    if ONLY_PROJ
        run_GMT = ~has_GMTProj;
    else
        run_GMT = ~(has_GMTProj && has_GMTWeak);
    end

    fprintf('GMT status for r = %d:\n', r);

    if has_GMTProj
        fprintf('    GMT Proj : HIT\n');
    else
        fprintf('    GMT Proj : MISS\n');
    end

    if has_GMTWeak
        fprintf('    GMT Weak : HIT\n');
    else
        fprintf('    GMT Weak : MISS\n');
    end

    if run_GMT
        if ONLY_PROJ
            fprintf('    Action   : RUN projection-only GMT\n\n');
        else
            fprintf('    Action   : RUN full GMT (Weak + Proj)\n\n');
        end
    else
        fprintf('    Action   : GMT computation skipped\n\n');
    end

    %% 1. No-transform ROM
    if has_DIRECT

            fprintf(['[DIRECT ROM HIT] Reusing stored Direct ROM.\n' ...
                     '    r                = %d\n' ...
                     '    file             = %s\n' ...
                     '    original runtime = %.2f s\n' ...
                     '    Direct MOR skipped.\n\n'], ...
                     r, romFile, experimentData.runtimes.NoTransform);

    else

        fprintf(['[DIRECT ROM MISS] No stored Direct ROM found.\n' ...
                 '    r = %d\n' ...
                 '    Starting Direct MOR...\n\n'], r);

    inds = randperm(n, r);
    tlamb_init = lambda_k(inds);
    tic;
    [tlambda_dir, err] = NewtonRBF(res_k.', lambda_k, tlamb_init, gamma_val, 50, 1e-10);

    % Project G to subspace defined by tlambda_j
    [GMT_res, GMT_lamb] = RKHS_GS_Chol_SVM(xi, tlambda_dir, 10^(-10));
    cr = zeros(r, 1);
    tres_dir = zeros(r, 1);
    for j=1:r
        cr(j) = RKHS_inner_SVM(xi, res_k, lambda_k, GMT_res{j}, GMT_lamb{j});
        tres_dir(1:j) = tres_dir(1:j) + ...
            cr(j).*GMT_res{j}(1:j).';
    end
    runtimes.NoTransform = toc;

    savedModels.NoTransform = struct;
    savedModels.NoTransform.name = 'No-transform ROM';
    savedModels.NoTransform.representation = 'kernel_slices';
    savedModels.NoTransform.coeffs = tres_dir;
    savedModels.NoTransform.lambda = tlambda_dir;
    savedModels.NoTransform.support_vectors = [real(tlambda_dir), imag(tlambda_dir)];
    savedModels.NoTransform.intercept = intercept;
    savedModels.NoTransform.gamma_val = gamma_val;
    savedModels.NoTransform.classes = classes_arr;
    savedModels.NoTransform.GMT_res = GMT_res;
    savedModels.NoTransform.GMT_lamb = GMT_lamb;

    experimentData.runtimes.NoTransform = runtimes.NoTransform;

    end

    %% 2. GMT ROM

    if run_GMT

        Hyperbolic_H2_action = @(fom_coeffs, gmt_coeffs, gmt_centers, r_ord) ...
            Hyperbolic_H2_local(fom_coeffs, gmt_coeffs, gmt_centers, r_ord);

        tic;

        [FOM, FOM_hat, ROM, ROM_hat] = runInGMTspaceReuseFOM( ...
            xi, xi_hat, res_k, lambda_k, ...
            gamma_map, gamma_inv, r, Hyperbolic_H2_action, ...
            c_gmt, gmt_ker_coeffs, lambda_gmt, ONLY_PROJ);

        runtimes.GMT = toc;

        experimentData.dataset = DATASET;
        experimentData.r = r;
        experimentData.gamma_val = gamma_val;
        experimentData.intercept = intercept;
        experimentData.classes = classes_arr;
        experimentData.z_eval = z_eval;
        experimentData.te_samples = te_samples;
        experimentData.te_labels = te_labels;

        experimentData.runtimes.GMT = runtimes.GMT;
        experimentData.FOM = FOM;
        experimentData.FOM_hat = FOM_hat;
        fprintf(['[GMT ROM DONE]\n' ...
                 '    r       = %d\n' ...
                 '    runtime = %.2f s\n\n'], ...
                 r, runtimes.GMT);


        %Store projected GMT ROM
        savedModels.GMTProj = struct;
        savedModels.GMTProj.name = 'GMT ROM (projection)';
        savedModels.GMTProj.representation = 'projected_gmt_kernel_basis';
        savedModels.GMTProj.coeffs = ROM.coeffs;
        savedModels.GMTProj.gmt_coeffs_tight = ROM.gmt_coeffs_tight;
        savedModels.GMTProj.gmt_lambda_tight = ROM.gmt_lambda_tight;
        savedModels.GMTProj.intercept = intercept;
        savedModels.GMTProj.gamma_val = gamma_val;
        savedModels.GMTProj.classes = classes_arr;


        %% Store weak GMT ROM only when computed

        if ~ONLY_PROJ

            savedModels.GMTWeak = struct;
            savedModels.GMTWeak.name = 'GMT ROM (weak)';
            savedModels.GMTWeak.representation = 'weak_gmt_basis';
            savedModels.GMTWeak.ROM = ROM;
            savedModels.GMTWeak.ROM_hat = ROM_hat;
            savedModels.GMTWeak.intercept = intercept;
            savedModels.GMTWeak.gamma_val = gamma_val;
            savedModels.GMTWeak.classes = classes_arr;

        end

        bundle_changed = true;

    else

        fprintf(['[GMT ROM HIT] Requested GMT model already available.\n' ...
                 '    r = %d\n' ...
                 '    runInGMTspaceReuseFOM skipped.\n\n'], r);

    end

    %% Store information about what is actually available in this bundle

    experimentData.has_DIRECT = ...
        isfield(savedModels, 'NoTransform');

    experimentData.has_GMTWeak = ...
        isfield(savedModels, 'GMTWeak');

    experimentData.has_GMTProj = ...
        isfield(savedModels, 'GMTProj');
    if SAVE_ROM_MODELS && bundle_changed

        save(romFile, 'savedModels', 'experimentData');

        fprintf('\n[ROM SAVE] Model bundle updated.\n');
        fprintf('    file = %s\n', romFile);
        fprintf('    r    = %d\n\n', r);

    elseif SAVE_ROM_MODELS && ~bundle_changed

        fprintf(['[ROM SAVE SKIPPED] No new ROM was computed.\n' ...
                 '    Existing file already contains the requested model(s).\n' ...
                 '    file = %s\n\n'], romFile);

    end

end

%% Helper functions

function rom_centers = Hyperbolic_H2_local(fom_coeffs, gmt_coeffs, gmt_centers, r)
% Hyperbolic_H2 in ambient H2(D) space, called by runInGMTspaceReuseFOM.
n = length(fom_coeffs);
lambda = gmt_centers{end}.';
res = zeros(n, 1);
for k = 1:n
    res(1:k) = res(1:k) + fom_coeffs(k) .* gmt_coeffs{k}(1:k).';
end

inds = randperm(n, r);
tlambda0 = lambda(inds);
[rom_centers, ~, ~] = NewtonFR(res, lambda, tlambda0, [], 50, 1e-10);
rom_centers = conj(rom_centers(r+1:end));
end
