%----------------------------------------------------------------------------
% Lists the available benchmark problem IDs for setUpProblem.
% (C) Tamas Dozsa, Andrea Angino, Rolf Krause, Matthias Voigt 2026.
% E-mail: dozsa.tamas@sztaki.hu
%
% Last modified: 23.09.2026
%
% Refactored with the help of Claude Sonnet
%----------------------------------------------------------------------------

function probList = fetchProblemList()
%FETCHPROBLEMLIST List of problem IDs that are currently implemented
arguments (Input)
    
end

arguments (Output)
   probList
end

probList = ["Sobolev_H2D_n10"; ...
            "Sobolev_H2D_n100"; ...
            "Sobolev_H2D_n1000"; ...
            "P100_H2D_n100"];
end