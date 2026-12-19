%%Coefficient of Variation
% Accepts a single numerical vector as an input 
% and calculates its Coefficient of Variation (CV).

function [cvVar] = CoefficientofVariation(input1, k)

if nargin < 2
    k = 1;
end

standardDevi1 = std(input1);
mean1 = mean(input1);

cvVar = (standardDevi1/mean1) * k;

end