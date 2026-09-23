%----------------------------------------------------------------------------
% Projects the FOM onto a subspace to obtain reduced-order kernel-slice coefficients.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function tc = projectVr(c, lambda, tlambda, G, r, xi)
    b = zeros(r, 1);
    n = length(lambda);
    
    % Compute inner products of G and tlambda kernels
    for k=1:r
        for j=1:n
            b(k) = b(k) + c(j)*xi(tlambda(k), lambda(j));
        end
    end

    tc = G\b;
end