%----------------------------------------------------------------------------
% Builds the Gram matrix of a kernel-slice basis.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function G = buildGramMatrix(tlambda, xi, r)
    G = zeros(r);
    for k=1:r
        for j=1:r
            G(k,j) = xi(tlambda(k), tlambda(j));
        end
    end
end