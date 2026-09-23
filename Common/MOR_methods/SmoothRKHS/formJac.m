%----------------------------------------------------------------------------
% Wraps the Python autodiff call that forms the smooth-RKHS equilibrium function's Jacobian.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function [E, J] = formJac(c, lamb, xistr, tlambda, xi_args)
%FORMJAC Computes the error funcitonal and Jacobian (by calling pytorch)
arguments (Input)
    c
    lamb
    xistr
    tlambda
    xi_args
end

arguments (Output)
    E
    J
end

% Call python to compute error functional and Jacobian
JE = py.RKHSNewtonFJ.formJac(c, lamb, xistr, tlambda, xi_args);

% Convert Error and Jacobian back to MATLAB format
E_tensor = JE.get('E');
J_tensor = JE.get('J');

E_numpy = E_tensor.detach().cpu().numpy();
J_numpy = J_tensor.detach().cpu().numpy();

E = double(E_numpy).';
J = double(J_numpy);

end