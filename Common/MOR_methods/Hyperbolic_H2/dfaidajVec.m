%----------------------------------------------------------------------------
% Vectorized derivative of the Hyperbolic_H2 equilibrium function with respect to the free ROM centers.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function J = dfaidajVec(c,E,Ball,alpha,n)

M = size(E,2);

J = zeros(M,n);

w = c(:).*conj(alpha(:)).*Ball(:);

for j=1:n

    Ej = E(:,j);

    for i=1:M

        if i~=j
            J(i,j) = -(w.'*(E(:,i).*Ej));
        end

    end
end