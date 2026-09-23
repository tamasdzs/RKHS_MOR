%----------------------------------------------------------------------------
% Evaluates a kernel-expansion model at given points.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function G = eval_kernel_model(xi, c, lambda, z)
    z = z(:);
    N = length(z);
    M = length(c);
    G = zeros(N, 1);

    for k=1:N
       for j=1:M
           G(k) = G(k) + c(j)*xi(z(k), lambda(j));
       end
    end
end