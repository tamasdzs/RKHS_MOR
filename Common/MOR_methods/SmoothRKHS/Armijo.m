%----------------------------------------------------------------------------
% Armijo backtracking line search used by the smooth-RKHS Newton iteration.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function [tlambda_next, alpha, success] = Armijo(Objective, J_current, tlambda_current, p, bounds)
    % ARMIJO Backtracking line search for vector-valued objective function handles.
    %
    % Inputs:
    %   Objective       : Function handle returning [E, J]
    %   J_current       : Current Jacobian matrix at tlambda_current
    %   tlambda_current : Current parameter vector
    %   p               : Search direction (calculated via your pinv step)

    % --- Line Search Hyperparameters ---
    alpha = 1.0;       % Start with the full step size
    rho = 0.5;         % Contraction factor (halve alpha on failure)
    c_armijo = 1e-4;   % Sufficient decrease constant
    max_it = 20;       % Prevent infinite looping

    % 1. Calculate baseline metrics at the current point
    % We call Objective once just to grab the current error vector
    [E_current, ~] = Objective(tlambda_current);
    
    f_current = 0.5 * sum(E_current.^2); 
    
    % Directional derivative of the squared norm objective: \nabla f^T * p
    % Where \nabla f = J^T * E
    directional_derivative = (J_current' * E_current)' * p;

    success = false;
    tlambda_next = tlambda_current;

    % 2. The Backtracking Loop
    for it = 1:max_it
        % Propose the next parameter set
        tlambda_proposal = tlambda_current + alpha * p;
        
        % CHECK 1: Boundary Constraint Protection
        if any(tlambda_proposal <= bounds(1)) || any(tlambda_proposal >= bounds(2))
            % If it breaches (-1, 1), shrink alpha immediately and retry
            alpha = alpha * rho;
            continue; 
        end
        
        % CHECK 2: Call the objective function handle at the proposed location
        % We only capture the first output 'E_proposal' to skip heavy Jacobian calculations
        [E_proposal, ~] = Objective(tlambda_proposal);
        
        f_proposal = 0.5 * sum(E_proposal.^2);
        
        % Check the Armijo sufficient decrease condition
        if f_proposal <= f_current + c_armijo * alpha * directional_derivative
            success = true;
            tlambda_next = tlambda_proposal;
            return; % Valid step size found! Exit early.
        end
        
        % Backtrack: Shrink step size
        alpha = alpha * rho;
    end
    
    % 3. Fallback Mechanism (If the step direction is highly non-linear/chaotic)
    %warning('Armijo loop could not find a sufficient decrease. Applying rigid boundary safety dampening.');
    tlambda_next = tlambda_current + (alpha * p);
    % Hard-clamp parameters as an absolute safety ceiling
    tlambda_next = max(bounds(1) + 1e-4, min(bounds(2) - 1e-4, tlambda_next));
end