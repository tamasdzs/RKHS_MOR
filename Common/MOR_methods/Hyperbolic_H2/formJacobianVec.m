%----------------------------------------------------------------------------
% Vectorized assembly of the Jacobian of the Hyperbolic_H2 equilibrium function.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function [J,Jinv] = formJacobianVec(c,alpha,a,afix)

if nargin<4
    afix=[];
end

A = [a(:);afix(:)];

n = length(a);
N = length(alpha);

E = 1./(1-conj(alpha(:))*A.');

Ball = conj(bprodVec(A,alpha));

Bomit = zeros(N,n);

for j=1:n

    b=A;
    b(j)=[];

    Bomit(:,j)=conj(bprodVec(b,alpha));

end

J1 = dfaidajVec(c,E,Ball,alpha,n);

J2 = dfaidcajVec(c,E,Bomit,n);

J = [J1 J2];

Jinv = pinv(J);

end