function [A,b] = build_diamond_constraints(M)
assert(isscalar(M)&&M>=1&&M==fix(M),'M must be a positive integer');
I=speye(M); A=[I I;I -I;-I I;-I -I]; b=ones(4*M,1);
end
