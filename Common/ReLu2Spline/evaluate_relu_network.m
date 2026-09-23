%----------------------------------------------------------------------------
% Evaluates a feed-forward ReLU network.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function f = evaluate_relu_network(nn, x)
%EVALUATE_RELU_NETWORK Evaluate a feed-forward ReLU network.
%
%   f = evaluate_relu_network(nn,x)
%
%   INPUTS
%       nn : network structure returned by generateFOMnn
%            or by prune_relu_network
%
%       x  : input points
%            Can be a vector or a matrix.
%            For the present 1D network, x should have size 1-by-N
%            or N-by-1.
%
%   OUTPUT
%       f  : network output, with the same orientation as x
%
%   The network has the form
%
%       z1 = A{1}*x + b{1}
%       h1 = ReLU(z1)
%
%       z2 = A{2}*h1 + b{2}
%       h2 = ReLU(z2)
%
%       z3 = A{3}*h2 + b{3}
%       h3 = ReLU(z3)
%
%       f  = A{4}*h3 + b{4} + c{4}*x
%
%   For your current networks c{4}=0.

    %% ---------------------------------------------------------------
    % Remember orientation of x
    % ---------------------------------------------------------------

    was_column = iscolumn(x);

    % Work internally with x as 1-by-N
    x = x(:).';

    %% ---------------------------------------------------------------
    % Extract network parameters
    % ---------------------------------------------------------------

    A = nn.nn.A;
    b = nn.nn.b;
    c = nn.nn.c;

    %% ---------------------------------------------------------------
    % Layer 1
    % ---------------------------------------------------------------

    z = A{1} * x + b{1};
    z = max(z,0);

    %% ---------------------------------------------------------------
    % Layer 2
    % ---------------------------------------------------------------

    z = A{2} * z + b{2};
    z = max(z,0);

    %% ---------------------------------------------------------------
    % Layer 3
    % ---------------------------------------------------------------

    z = A{3} * z + b{3};
    z = max(z,0);

    %% ---------------------------------------------------------------
    % Output layer
    % ---------------------------------------------------------------

    f = A{4} * z + b{4};

    % Include the optional linear skip term c{4}*x.
    if ~isempty(c{4})
        f = f + c{4} * x;
    end

    %% ---------------------------------------------------------------
    % Restore orientation
    % ---------------------------------------------------------------

    if was_column
        f = f.';
    end

end