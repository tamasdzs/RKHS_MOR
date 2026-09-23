%----------------------------------------------------------------------------
% Evaluates classical Malmquist-Takenaka basis functions.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function Phi = eval_MT(a, z)
%EVAL_MT Evaluates (classical) MT functions up to index N=length(a) at points z
arguments (Input)
    a
    z
end

arguments (Output)
    Phi
end

N = length(a);
M = length(z);
Phi = zeros(N, M);

% Force z to be a row vector for clean element-wise operations
z = z(:).'; 

% Initialize the Blaschke product term. 
% For n = 0, the product term \prod_{k=0}^{-1} is empty (equals 1).
blaschke_prod = ones(1, M);

for n = 1:N
    % Current pole (mapping 1-based MATLAB indexing to 0-based formula)
    an = a(n);
    
    % Compute the leading factor for the current n
    leading_factor = sqrt(1 - abs(an)^2) ./ (1 - conj(an) .* z);
    
    % Combine the leading factor with the accumulated Blaschke product
    Phi(n, :) = leading_factor .* blaschke_prod;
    
    % Update the Blaschke product for the next iteration (n + 1)
    blaschke_prod = blaschke_prod .* ((z - an) ./ (1 - conj(an) .* z));
end

end