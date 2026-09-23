%----------------------------------------------------------------------------
% Computes classical Malmquist-Takenaka Fourier coefficients.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function c = MTcoeffs(res_k, lambda_k, tlambda_j)
%MTCOEFFS Computes (classical) MT-Fourier coefficients
arguments (Input)
    res_k % residues of f
    lambda_k % mirror image poles of f
    tlambda_j % mirror images poles defining the MT system
end

arguments (Output)
    c
end

% Make sure alles is column
res_k = res_k(:);
tlambda_j = tlambda_j(:);
lambda_k = lambda_k(:);

% Use repr. prop.
Phi = eval_MT(tlambda_j, lambda_k); % Use repr. prop.
Phi = conj(Phi);

% Compute coeffs
c = Phi * res_k;
end