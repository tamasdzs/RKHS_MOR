%----------------------------------------------------------------------------
% Structured neuron pruning of a ReLU network by parameter budget.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function [nnPruned, history] = prune_relu_network(nn, target_param_ratio, opts)
%PRUNE_RELU_NETWORK Structured neuron pruning for ReLU network by parameter budget
%
%   [nnPruned,history] = prune_relu_network(nn, target_param_ratio, opts)

%% ---------------------------------------------------------------
% Options & Extraction
% ---------------------------------------------------------------
if nargin < 3, opts = struct; end
if ~isfield(opts, 'verbose'), opts.verbose = true; end
if ~isfield(opts, 'method'),  opts.method  = 'product'; end

A = nn.nn.A;
b = nn.nn.b;
c = nn.nn.c; % Zero matrix / scalar

% Current layer widths
current_widths = [size(A{1},1), size(A{2},1), size(A{3},1)];

% Parameter budgeting
initial_params = count_params(A, b);
target_params  = floor(initial_params * target_param_ratio);

if target_param_ratio <= 0 || target_param_ratio > 1
    error('target_param_ratio must be strictly between 0 and 1.');
end

%% ---------------------------------------------------------------
% History Initialization
% ---------------------------------------------------------------
history = struct;
history.widths = current_widths;
history.params = initial_params;
history.removed_layer = [];
history.removed_neuron = [];
history.score = [];
step = 0;

if opts.verbose
    fprintf('\n=============================================\n');
    fprintf(' Structured neuron pruning (Parameter Budget)\n');
    fprintf('=============================================\n');
    fprintf('Initial widths : [%d %d %d]\n', current_widths);
    fprintf('Initial params : %d\n', initial_params);
    fprintf('Target params  : %d (%.1f%%)\n\n', target_params, target_param_ratio * 100);
end

%% ---------------------------------------------------------------
% Main Pruning Loop
% ---------------------------------------------------------------
while count_params(A, b) > target_params
    best_score  = Inf;
    best_layer  = [];
    best_neuron = [];

    % Search across all layers with >1 neuron remaining
    for layer = 1:3
        if current_widths(layer) <= 1
            continue; % Prevent layer collapse
        end

        switch lower(opts.method)
            case 'product'
                incoming = A{layer};
                outgoing = A{layer+1};
                for j = 1:current_widths(layer)
                    score = norm(incoming(j,:), 2) * norm(outgoing(:,j), 2);
                    if score < best_score
                        best_score  = score;
                        best_layer   = layer;
                        best_neuron  = j;
                    end
                end

            case 'outgoing'
                outgoing = A{layer+1};
                for j = 1:current_widths(layer)
                    score = norm(outgoing(:,j), 2);
                    if score < best_score
                        best_score  = score;
                        best_layer   = layer;
                        best_neuron  = j;
                    end
                end

            otherwise
                error('Unknown pruning method: %s', opts.method);
        end
    end

    if isempty(best_layer)
        warning('Reached minimum width (1 neuron per layer) before reaching target parameter count.');
        break;
    end

    %% -----------------------------------------------------------
    % Remove the selected neuron
    % -----------------------------------------------------------
    %% -----------------------------------------------------------
    % Remove the selected neuron & rescale outgoing weights
    % -----------------------------------------------------------
    layer = best_layer;
    j     = best_neuron;

    % Store width before removal for scaling factor
    w_old = current_widths(layer);
    w_new = w_old - 1;
    scale_factor = w_old / w_new;

    switch layer
        case 1
            A{1}(j,:) = [];
            b{1}(j)   = [];
            A{2}(:,j) = [];
            A{2}      = A{2} * scale_factor; % Rescale outgoing weights
        case 2
            A{2}(j,:) = [];
            b{2}(j)   = [];
            A{3}(:,j) = [];
            A{3}      = A{3} * scale_factor; % Rescale outgoing weights
        case 3
            A{3}(j,:) = [];
            b{3}(j)   = [];
            if numel(A) >= 4
                A{4}(:,j) = [];
                A{4}      = A{4} * scale_factor; % Rescale outgoing weights
            end
    end

    current_widths(layer) = current_widths(layer) - 1;

    %% -----------------------------------------------------------
    % Record History
    % -----------------------------------------------------------
    step = step + 1;
    current_params = count_params(A, b);
    
    history.widths(step+1,:)    = current_widths;
    history.params(step+1)      = current_params;
    history.removed_layer(step)  = layer;
    history.removed_neuron(step) = j;
    history.score(step)          = best_score;

    if opts.verbose
        fprintf('Step %3d: removed neuron %2d from layer %d | score = %.4e | params = %d | widths = [%d %d %d]\n', ...
                 step, j, layer, best_score, current_params, current_widths);
    end
end

%% ---------------------------------------------------------------
% Return Pruned Network
% ---------------------------------------------------------------
nnPruned = nn;
nnPruned.nn.A = A;
nnPruned.nn.b = b;
nnPruned.nn.c = c; % Preserved as zero

if opts.verbose
    fprintf('\nPruning finished.\n');
    fprintf('Final widths : [%d %d %d]\n', current_widths);
    fprintf('Final params : %d (%.1f%% of original)\n', ...
        count_params(A,b), (count_params(A,b)/initial_params)*100);
end
end

%% ---------------------------------------------------------------
% Parameter Counter Helper
% ---------------------------------------------------------------
function total = count_params(A, b)
    total = sum(cellfun(@numel, A)) + sum(cellfun(@numel, b));
end