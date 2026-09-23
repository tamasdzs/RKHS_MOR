%----------------------------------------------------------------------------
% Evaluates a model expressed in the GMT kernel-slice basis (SVM-experiment variant).
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function F = eval_kernel_model_GMT_SVM(z, c, c_gmt, lambda_gmt, xi)
%EVAL_KERNEL_MODEL_GMT_SVM Evaluate a model expressed in the GMT kernel-slice basis
    z = z(:);
    Phi = RKHS_eval_basis_SVM(z, xi, c_gmt, lambda_gmt);
    F = Phi*c;
end
