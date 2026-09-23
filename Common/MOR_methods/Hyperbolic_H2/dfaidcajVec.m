%----------------------------------------------------------------------------
% Vectorized derivative of the Hyperbolic_H2 equilibrium function with respect to the fixed ROM centers.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function J = dfaidcajVec(c,E,Bomit,n)

M = size(E,2);

J = zeros(M,n);

for j=1:n

    w = c(:).*Bomit(:,j);

    Ej = E(:,j);

    for i=1:M

        J(i,j)=-(w.'*(E(:,i).*Ej));

    end
end