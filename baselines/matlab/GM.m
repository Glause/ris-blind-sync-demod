clc,clear,close all;

% 参数设置
n = 100; % 节点数
density = 0.5; % 边密度

max_iter = 50; % 最大迭代次数
iter2 = 10;
tol = 1e-6; % 收敛容差
eta = 1e-5; % 固定步长

% 生成随机图 A
A = rand(n, n) < density;
A = triu(A, 1); A = A + A'; % 对称邻接矩阵

% 生成随机置换并得到 B
perm = randperm(n);
B = A(perm, perm);

% 初始猜测：X 的每一列和为1
X = rand(n, n) / n;

alpha_fista = zeros(1,iter2+1);
alpha_fista(1) = 1;
for ii = 2:length(alpha_fista)
    alpha_fista(ii) = (1 + sqrt(1 + 4*alpha_fista(ii-1)^2) )/2;
end

% 投影梯度法迭代
fv = [];
lambda = 12; % 惩罚参数
for iter = 1:max_iter
    % 计算梯度
    Z = X;
    X_bar = X;

    for ii = 1:iter2
        grad_Z = 2*(Z*A-B*Z)*A' - 2*B'*(Z*A-B*Z) + 2*lambda*(2*Z*ones(n,1)*ones(1,n) - 4*X_bar);
        temp = Z - eta * grad_Z;
        X_bar_pre = X_bar;
        for j = 1:n
            temp2 = temp(:, j); % 取出第 j 列
            X_bar(:,j) = bisection(temp2,zeros(n,1),1,10,1e-4);
        end
        Z = X_bar + ((alpha_fista(ii)-1)/alpha_fista(ii+1))*(X_bar - X_bar_pre);
        % Z = X_bar + alpha_fista(ii)*(X_bar - X_bar_pre);
        
    end
    X = X_bar;
    lambda = lambda + 15;
    fv = [fv norm(X*A-B*X,"fro")];
end






