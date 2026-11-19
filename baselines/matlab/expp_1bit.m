clc,clear,close all;


%% 发射信号设置
c = 3e8;         % 光速
PRT = 80e-6;    % 脉冲重复周期
PRF = 1/PRT;     % 脉冲重复频率
Tp = 8e-6;     % 脉宽
B = 10e6;         % lfm带宽
mu = B/Tp;       % lfm调频率
fs = 4*B;        % 采样频率
Ts = 1/fs;       % 采样时间
M = fix(Tp/Ts);       % 一个脉冲宽度内的采样点数
t0 = (0:M-1)/M*Tp; % lfm信号时间矢量
t = 0:Ts:PRT-Ts;    % 一个脉冲内的采样时间矢量
N = fix(PRT/Ts);  %
lambda = 3e-2;   % 波长
fc = c/lambda;   % 载频
R = (rand(1) + 5)*1e3;      % 目标距离
vr = 0; % 目标径向速度
SNR = 0;
delta_R = c/2/B;
f0 = linspace(-fs/2,fs/2,N);

%% 调制信号
F_modulation = 1e6;  %调制频率MHz
N_split = 2*Tp*F_modulation;  % 脉内调制段数——注意必须为整数
N_meta = M/N_split;   % 调制周期（点数）——注意必须为整数
%% 信号产生

% 构造回波信号
fd = 2*vr/lambda;
delayTime = 2*R/c;
N_delayTime = round(delayTime/Ts);
st_lfm = exp(1j*pi*mu*t0.^2);
st_pluse = zeros(1,N);
st_pluse(1:M) = st_lfm;
figure();plot(t0*1e6,real(st_lfm));xlabel('时间/us');ylabel('幅度');title('lfm信号');
sr = zeros(1,N);
sr(N_delayTime+1:N_delayTime+M) = st_lfm.*exp(1j*2*pi*fd*t0);

%% 调制信号生成
% ms = [0 pi/2 pi 1.5*pi];
ms = [0 pi];
w = 1:length(ms);
rd = kron(ones(1,M/N_meta/2),ms);
ModuleType = 1; % 0-周期；1-随机；2-复合
ind = 0;
phaseList = zeros(1,M);

for i = 1:M    
    if mod(i-1,N_meta) == 0
        ind = ind + 1;
        if ModuleType == 1
            tempPhase = ms(randsample(w,1));%随机调制
        elseif ModuleType == 0
            tempPhase = rd(ind);%
        else
            tempPhase1 = ms(randsample(w,1));%
            tempPhase2 = rd(ind);%
            tempPhase = tempPhase1+tempPhase2;
        end
    end   
    m(i) = exp(1i*tempPhase);%调制信号
    phaseList(i) = tempPhase;
   % m(i) = 1;%调制信号——等价为无调制
end
figure();plot(1:M,real(m));
%% 调制
sr(N_delayTime+1:N_delayTime+M) = sr(N_delayTime+1:N_delayTime+M).*m;


%% 加噪 PC
Gs = 10^(SNR/20);
% sr = Gs*sr;
sr = Gs*sr + (1/sqrt(2)*(normrnd(0,1,[1,N]) + 1j*normrnd(0,1,[1,N])));
%% === 接续：基于 EXPP-II 的现代优化盲同步与盲解调 ===
disp('--- 开始基于 EXPP-II 的现代优化联合求解 ---');

% 数据准备与维度转置 (转为优化框架标准的列向量)
y = sr.';        % 接收信号列向量 (N x 1)
x = st_lfm.';    % 参考信号列向量 (M x 1)
true_m = m.';    % 真实的调制序列 (用于对比)

% ---------------------------------------------------------
% 步骤 0: 基于 STCI 的智能初始化 (打破 AM 框架初始梯度为 0 的死锁)
% ---------------------------------------------------------
W_stci = fix(M / 50); 
search_len = N - M + 1;
J_energy = zeros(1, search_len);
for k = 1:search_len
    z_tmp = y(k : k+M-1) .* conj(x);
    z_stci = movsum(z_tmp, W_stci); 
    J_energy(k) = sum(abs(z_stci).^2);
end
[~, k_init] = max(J_energy);

% 初始化 W_opt 和 m_opt
W_opt = zeros(N, M);
for i = 1:M
    W_opt(k_init + i - 1, i) = 1; % 初始猜测位置
end
y_ext_init = W_opt' * y;
m_opt = sign(real(y_ext_init .* conj(x))); % 初始猜测序列

% ---------------------------------------------------------
% 构造二阶差分矩阵 (用于施加连续性 TV 惩罚)
% ---------------------------------------------------------
% W 的行差分矩阵 (惩罚 W_rowsum 不连续)
D = sparse(diag(ones(N,1)) - diag(ones(N-1,1),1));
D(end,:) = [];
DD = D' * D;

% m 的差分矩阵 (惩罚序列频繁跳变)
DM = sparse(diag(ones(M,1)) - diag(ones(M-1,1),1));
DM(end,:) = [];
DDM = DM' * DM;

% =========================================================
% 核心模块：AM 交替最小化主循环
% ==========================================
MAX_AM_ITER = 5; % AM 外层交替次数 (通常 2~3 次即可极速收敛)

for iter_am = 1:MAX_AM_ITER
    fprintf('\n>>> AM 交替优化 第 %d 轮 <<<\n', iter_am);
    
    % =====================================================
    % 子问题 1: 固定 m，使用 EXPP-II 优化目标位置矩阵 W
    % 约束: W 属于列单纯形, 目标: -|y^H W t|^2 + 惩罚项
    % =====================================================
    fprintf('  正在运行 EXPP-II 求解截取窗 W...\n');
    t = x .* m_opt; % 此时的等效参考信号
    
    W_tilde = W_opt;
    Z = W_opt;
    t_fista = 1;
    
    % EXPP-II 动态惩罚参数 (Homotopy)
    lambda_W = 1e-4 * norm(y)^2; 
    gamma_W = 1.0 * norm(y)^2; % TV 惩罚权重，强迫 W 连成块
    
    % Lipschitz 常数预估 (用于自适应步长 eta)
    L_f = 2 * norm(y)^2 * norm(t)^2;
    L_TV = 2 * gamma_W * 4 * M; 
    
    for in_iter = 1:60
        % 1. 计算各项梯度
        inner_val = y' * Z * t; 
        grad_f = -2 * real(conj(inner_val) * y * t'); % 数据保真项梯度
        
        w_rowsum = sum(Z, 2);
        grad_TV = 2 * gamma_W * (DD * w_rowsum) * ones(1, M); % 块状连续性梯度
        
        grad_EXPP = 2 * w_rowsum * ones(1, M) - 4 * W_tilde; % EXPP-II 0-1 挤压梯度
        
        grad_G = grad_f + grad_TV + lambda_W * grad_EXPP;
        
        % 2. 梯度下降与 FISTA 外推
        L_EXPP = 2 * M + 4;
        eta_W = 1 / (L_f + L_TV + lambda_W * L_EXPP); % 严谨的数学理论步长
        
        W_next = Z - eta_W * grad_G;
        W_next = proj_simplex_matrix(W_next); % O(N log N) 极速单纯形投影
        
        t_fista_next = (1 + sqrt(1 + 4 * t_fista^2)) / 2;
        alpha_l = (t_fista - 1) / t_fista_next;
        Z = W_next + alpha_l * (W_next - W_tilde);
        
        W_tilde = W_next;
        t_fista = t_fista_next;
        
        % 放大挤压惩罚
        lambda_W = min(lambda_W * 1.2, 10 * norm(y)^2);
    end
    W_opt = W_tilde;
    
    % =====================================================
    % 子问题 2: 固定 W，使用 EXPP-I 优化离散调制序列 m
    % 约束: m \in [-1, 1]^M, 目标: -|y_ext^H (x .* m)|^2 + 惩罚项
    % =====================================================
    fprintf('  正在运行 EXPP 求解调制序列 m...\n');
    y_ext = W_opt' * y; % 截取出的目标信号
    s = y_ext .* conj(x);
    
    m_tilde = m_opt;
    z_m = m_opt;
    t_fista_m = 1;
    
    lambda_m = 1e-4 * norm(s)^2;
    alpha_m_TV = 0.5 * norm(s)^2; % m 的 TV 惩罚，迫使分段常数
    
    L_fm = 2 * norm(s)^2;
    L_TVm = 2 * alpha_m_TV * 4;
    
    for in_iter_m = 1:60
        grad_f_m = -2 * real(s * (s' * z_m)); % 信号提取梯度
        grad_TV_m = 2 * alpha_m_TV * (DDM * z_m); % 平滑梯度
        grad_EXPP_m = -2 * m_tilde; % EXPP-I 离散挤压梯度 (-1, 1)
        
        grad_G_m = grad_f_m + grad_TV_m + lambda_m * grad_EXPP_m;
        
        eta_m = 1 / (L_fm + L_TVm + lambda_m * 2);
        m_next = z_m - eta_m * grad_G_m;
        
        % 投影到 Box 约束 [-1, 1]
        m_next = max(min(m_next, 1), -1);
        
        % FISTA
        t_next = (1 + sqrt(1 + 4*t_fista_m^2))/2;
        alpha_lm = (t_fista_m - 1) / t_next;
        z_m = m_next + alpha_lm * (m_next - m_tilde);
        
        m_tilde = m_next;
        t_fista_m = t_next;
        
        lambda_m = min(lambda_m * 1.2, 10 * norm(s)^2);
    end
    m_opt = m_tilde;
end

% =========================================================
% 结果评估与多假设绝对对齐 (消除反相模糊)
% =========================================================
% 提取 W 的目标位置
row_sums = sum(W_opt, 2);
[~, k_est] = max(row_sums);
fprintf('\n>>> 优化完成！<<<\n');
fprintf('真实目标延迟点数: %d\n', N_delayTime + 1);
fprintf('EXPP估算目标位置: %d\n', k_est);

% 将 m 映射回离散集并消除绝对相位模糊
m_recovered = sign(m_opt); 
% 检验原相与反相哪个准确率高 (盲解调必然存在 180 度常数模糊)
acc_pos = sum(m_recovered == true_m) / M * 100;
acc_neg = sum(-m_recovered == true_m) / M * 100;
if acc_neg > acc_pos
    m_recovered = -m_recovered;
    final_acc = acc_neg;
else
    final_acc = acc_pos;
end
fprintf('EXPP 序列盲恢复正确率: %.2f%%\n', final_acc);

% =========================================================
% 画图验证
% =========================================================
figure('Name', 'EXPP-II 优化结果', 'Position', [100, 100, 800, 600]);
subplot(2,1,1);
plot(row_sums, 'LineWidth', 1.5);
hold on;
plot(k_est, row_sums(k_est), 'r*', 'MarkerSize', 10, 'LineWidth', 2);
title('EXPP-II 优化出的截取窗 W (行求和)');
xlabel('接收信号采样点序列 N'); ylabel('投影权重');
grid on; xlim([1, N]);

subplot(2,1,2);
plot(1:M, true_m, 'b-', 'LineWidth', 2);
hold on;
plot(1:M, m_recovered, 'r--', 'LineWidth', 1.5);
title(sprintf('超表面序列恢复结果 (准确率: %.2f%%)', final_acc));
xlabel('脉内采样点序号 M'); ylabel('幅度状态 (-1 或 1)');
legend('真实调制序列', 'EXPP恢复序列');
ylim([-1.5, 1.5]); grid on;

% ==========================================
% 高效按列单纯形投影子函数
% ==========================================
function X_proj = proj_simplex_matrix(X)
    [N, M] = size(X);
    U = sort(X, 1, 'descend');
    cssv = cumsum(U, 1);
    rho = zeros(1, M);
    theta = zeros(1, M);
    for j = 1:M
        % 寻找满足单纯形 KKT 条件的阈值下标
        idx = find(U(:, j) > (cssv(:, j) - 1) ./ (1:N)', 1, 'last');
        rho(j) = idx;
        theta(j) = (cssv(idx, j) - 1) / idx;
    end
    % 软阈值截断
    X_proj = max(X - repmat(theta, N, 1), 0);
end