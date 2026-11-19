clc,clear

% 测试代码
n = 5;         % 顶点数
k = 3;         % 子图大小
rho = 4.0;     % 惩罚参数
epsilon = 1e-6;% 容差

% 随机生成输入向量 v 和度向量 d
% rng(42);       % 设置随机种子以确保可重复性
v = randn(n, 1);
d = [2.0; 1.5; 1.0; 0.5; 0.1];  % 示例度向量
d=zeros(5,1);
% 调用算法
x_star = bisection(v, d, k, rho, epsilon);

% 输出结果
disp('Input v:');
disp(v');
disp('Degree d:');
disp(d');
disp('Solution x^*:');
disp(x_star');
disp(['Sum of x^* (should be k): ', num2str(sum(x_star))]);