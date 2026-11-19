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
SNR = -3;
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
ms = [0 pi/2 pi 1.5*pi];
% ms = [0 pi];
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


%% === 经典复刻版：EXPP-II 矩阵 W 优化 + 物理截断 + 原版 LS-EXPP-I ===
disp('--- 开始联合求解 (EXPP-II 矩阵 W 定位 + LS-EXPP-I 解序列) ---');

% 数据准备
y = sr.';        
x = st_lfm.';    
true_m = m.';    

% ---------------------------------------------------------
% 步骤 1: 算子矩阵准备
% ---------------------------------------------------------
% 截取窗 W 的行 TV 差分矩阵
D_W = sparse(diag(ones(N,1)) - diag(ones(N-1,1),1)); 
D_W(end,:) = []; 
DD_W = D_W' * D_W;

% m 的算子 (严格采用你原版代码)
D1 = eye(M); D1(1,:) = []; D1(end+1,:) = 0;
D_m = -eye(M) + D1;  
DD_m = D_m' * D_m;
X_mat = diag(x);
X1_mat = X_mat' * X_mat;
alpha_TV_m = 4; % 你的原版 m 平滑参数

% ---------------------------------------------------------
% 步骤 2: 粗略初始化
% ---------------------------------------------------------
W_stci = fix(M / 50); 
search_len = N - M + 1;
J_energy = zeros(1, search_len);
for k = 1:search_len
    z_tmp = y(k : k+M-1) .* conj(x);
    J_energy(k) = sum(abs(movsum(z_tmp, W_stci)).^2);
end
[~, k_init] = max(J_energy);

W_opt = zeros(N, M);
for i = 1:M
    W_opt(k_init + i - 1, i) = 1;
end

s_init = y(k_init : k_init+M-1) .* conj(x);
phi_init = angle(sum(s_init.^4)) / 4; 
s_rot = s_init * exp(-1j * phi_init);
m_opt = sign(real(s_rot)) + 1j * sign(imag(s_rot)); 

% =========================================================
% 核心模块：全局 AM 交替最小化主循环
% =========================================================
MAX_AM_ITER = 10; 
current_k_est = k_init;
k_scalar = 0;

for iter_am = 1:MAX_AM_ITER
    fprintf('\n>>> 全局 AM 交替优化 第 %d 轮 <<<\n', iter_am);
    
    % =====================================================
    % 阶段 1: 固定 m，使用 EXPP-II 优化矩阵 W (回到你最初的思路)
    % =====================================================
    fprintf('  [1/2] 正在运行 EXPP-II 矩阵 W 优化...\n');
    t = x .* m_opt; 
    
    W_tilde = W_opt;
    Z = W_opt;
    t_fista = 1;
    
    lambda_W = 1e-4 * norm(y)^2; 
    gamma_W = 1.5 * norm(y)^2; % 强 TV 惩罚，让窗聚集成块
    L_f_W = 2 * norm(y)^2 * norm(t)^2;
    L_TV_W = 2 * gamma_W * 4 * M; 
    
    for in_iter = 1:60
        inner_val = y' * Z * t; 
        grad_f_W = -2 * real(conj(inner_val) * y * t'); 
        
        % 计算行求和的 TV 梯度
        w_rowsum = sum(Z, 2);
        grad_TV_W = 2 * gamma_W * (DD_W * w_rowsum) * ones(1, M); 
        
        % EXPP-II 单纯形矩阵的负二次型极值推力
        grad_EXPP_W = 2 * w_rowsum * ones(1, M) - 4 * Z; 
        
        grad_G_W = grad_f_W + grad_TV_W + lambda_W * grad_EXPP_W;
        eta_W = 1 / (L_f_W + L_TV_W + 1e-8); 
        
        W_next = Z - eta_W * grad_G_W;
        
        % 矩阵单纯形投影
        W_next = proj_simplex_matrix(W_next); 
        
        t_fista_next = (1 + sqrt(1 + 4 * t_fista^2)) / 2;
        alpha_l = (t_fista - 1) / t_fista_next;
        Z = W_next + alpha_l * (W_next - W_tilde);
        
        W_tilde = W_next;
        t_fista = t_fista_next;
        lambda_W = min(lambda_W * 1.5, 10 * norm(y)^2);
    end
    W_opt = W_tilde;
   
    row_sums = sum(W_opt, 2);
    [~, current_k_est] = max(row_sums);
    % 防止越界保护
    current_k_est = max(1, min(current_k_est, N - M + 1));
    
    % =====================================================
    % 阶段 2: 提取绝对物理信号，接入原版 LS + EXPP-I 序列恢复
    % =====================================================
    fprintf('  [2/2] 正在运行你的原版 LS-EXPP-I 序列恢复...\n');
    y1 = y(current_k_est : current_k_est+M-1); % 严格物理硬截取
    Xy1 = X_mat' * y1;
    
    m1 = m_opt;
    k_scalar = (m1' * Xy1) / (m1' * X1_mat * m1 + 1e-8);
    
    iter_num = 5;
    iter_num2 = 60;
    rho = linspace(-1, 5, iter_num2);
    
    for kter = 1:iter_num
        % 你的原版最大特征值计算
        L = max(eig(abs(k_scalar)^2 * X1_mat + alpha_TV_m * DD_m));
        
        for ii = 1:iter_num2
            lambda = rho(ii) * L / 2 - 1;
            beta = 1 / abs(max(eig(abs(k_scalar)^2 * X1_mat + alpha_TV_m * DD_m - lambda * eye(M))));
            
            partial_cm = (abs(k_scalar)^2 * X1_mat * m1 - conj(k_scalar) * Xy1 + alpha_TV_m * DD_m * m1 - lambda * m1);
            m1 = m1 - beta * partial_cm;
            
            % 原版菱形闭式投影 (QPSK/2-bit)
            m1 = exp(1j * pi/4) .* m1;
            m1_real = max(min(real(m1), sqrt(2)/2), -sqrt(2)/2);
            m1_imag = max(min(imag(m1), sqrt(2)/2), -sqrt(2)/2);
            m1 = exp(-1j * pi/4) .* (m1_real + 1j * m1_imag);
        end
        k_scalar = (m1' * Xy1) / (m1' * X1_mat * m1 + 1e-8);
    end
    m_opt = m1;
end

% =========================================================
% 结果评估
% =========================================================
fprintf('\n>>> EXPP-II 矩阵模型联合优化完成！<<<\n');
fprintf('真实目标延迟点数: %d\n', N_delayTime + 1);
fprintf('矩阵 W 行求和峰值位置: %d\n', current_k_est);

m_hard = zeros(M, 1);
[~, max_idx] = max([abs(real(m_opt)), abs(imag(m_opt))], [], 2);
m_hard(max_idx==1) = sign(real(m_opt(max_idx==1)));
m_hard(max_idx==2) = 1j * sign(imag(m_opt(max_idx==2)));

max_acc = 0;
best_m = m_hard;
for phase_shift = [1, 1j, -1, -1j]
    test_m = m_hard * phase_shift;
    acc = sum(abs(test_m - true_m) < 1e-3) / M * 100;
    if acc > max_acc
        max_acc = acc;
        best_m = test_m;
    end
end
fprintf('矩阵定位 + LS-EXPP-I 恢复正确率: %.2f%%\n', max_acc);

% =========================================================
% 画图验证
% =========================================================
figure('Name', '回归矩阵 W 的 EXPP-II 优化结果', 'Position', [100, 100, 800, 600]);
subplot(2,1,1);
plot(row_sums, 'LineWidth', 1.5); hold on;
plot(current_k_est, row_sums(current_k_est), 'r*', 'MarkerSize', 10, 'LineWidth', 2);
title('EXPP-II 优化出的截取窗 W (行求和宏观定位)');
xlabel('接收信号采样点序列 N'); ylabel('能量聚集度');
grid on; xlim([1, N]);

subplot(2,1,2);
true_phase = mod(angle(true_m), 2*pi);
best_phase = mod(angle(best_m), 2*pi);
plot(1:M, true_phase, 'b-', 'LineWidth', 3); hold on;
plot(1:M, best_phase, 'r--', 'LineWidth', 2);
title(sprintf('LS-EXPP-I 超表面 2-bit 序列恢复 (准确率: %.2f%%)', max_acc));
xlabel('脉内采样点序号 M'); ylabel('绝对相位 (rad)');
yticks([0, pi/2, pi, 1.5*pi]); yticklabels({'0', '\pi/2', '\pi', '3\pi/2'});
legend('真实相位序列', '恢复序列'); ylim([-0.5, 5.5]); grid on;

% ==========================================
% 子函数：单纯形矩阵极速投影
% ==========================================
function X_proj = proj_simplex_matrix(X)
    [N, M] = size(X);
    U = sort(X, 1, 'descend');
    cssv = cumsum(U, 1);
    theta = zeros(1, M);
    for j = 1:M
        idx = find(U(:, j) > (cssv(:, j) - 1) ./ (1:N)', 1, 'last');
        theta(j) = (cssv(idx, j) - 1) / idx;
    end
    X_proj = max(X - repmat(theta, N, 1), 0);
end