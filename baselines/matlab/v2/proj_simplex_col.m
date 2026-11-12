function X_proj = proj_simplex_col(X)
% PROJ_SIMPLEX_COL  Column-wise projection onto the probability simplex.
%
%   Each column of X is projected onto { v >= 0, sum(v)=1 }.
%   Algorithm: O(N log N) sort-based closed-form (Duchi et al., 2008).
%
%   Input :  X  – N x M real matrix
%   Output:  X_proj – N x M, each column on the simplex

[N, M] = size(X);
U      = sort(X, 1, 'descend');           % sort each column
cssv   = cumsum(U, 1);                    % cumulative sums
rho    = zeros(1, M);
theta  = zeros(1, M);

for j = 1:M
    % find largest rho s.t. U(rho,j) > (cssv(rho,j)-1)/rho
    mask = U(:,j) > (cssv(:,j) - 1) ./ (1:N)';
    rho(j) = find(mask, 1, 'last');
    theta(j) = (cssv(rho(j), j) - 1) / rho(j);
end

X_proj = max(X - repmat(theta, N, 1), 0);
end
