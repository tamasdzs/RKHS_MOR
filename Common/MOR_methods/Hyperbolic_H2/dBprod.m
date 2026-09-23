%----------------------------------------------------------------------------
% Computes the derivative of a Blaschke product.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------
%
%  This function computes the derivative of a Blaschke product.

function dB = dBprod(a, z)
    n = length(a);
    dB = zeros(length(z), 1);
    for k=1:n
        b = a;
        b(k) = [];
        dB = dB + ( (1 - abs(a(k))^2)./( 1 - conj(a(k)).*z ).^2 ).*bprod(b, z);
    end
end