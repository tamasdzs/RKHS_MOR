%----------------------------------------------------------------------------
% Evaluates a ROM expressed in the weak GMT basis.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function Gr = eval_ROM_in_weak_basis(z, xi, c, WV, ROM)
%EVAL_ROM_IN_WEAK_BASIS Evaluate ROM in original space using the reduced
%(non-GMT) basis
arguments (Input)
    z
    xi
    c
    WV
    ROM
end

arguments (Output)
    Gr
end

N = length(z);

% Subspace dims
r = length(ROM.coeffs);

% GMT basis parameters
GMT_cf = ROM.gmt_ker_coeffs_full;
GMT_lambda = ROM.gmt_lambda_full;

% Evaluate Gr
Gr = zeros(N, 1);
for j=1:r
    vj = eval_kernel_model_GMT(z, WV(:,j), GMT_cf, GMT_lambda, xi);
    Gr = Gr + c(j) * vj;
end

end