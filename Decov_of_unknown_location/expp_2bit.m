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
%%
disp('--- 开始联合求解 ');

% 数据准备
y = sr.';        
x = st_lfm.';    
true_m = m.';    

% ---------------------------------------------------------
% 步骤 1: 构造全部物理可能的滑动窗矩阵 Y_mat
% ---------------------------------------------------------
L_shifts = N - M + 1;
Y_mat = zeros(M, L_shifts);
for k = 1:L_shifts
    Y_mat(:, k) = y(k : k+M-1);
end

% STCI 粗定位 (提供搜索波门)
W_stci = fix(M / 50); 
J_energy = zeros(1, L_shifts);
for k = 1:L_shifts
    z_tmp = Y_mat(:, k) .* conj(x);
    J_energy(k) = sum(abs(movsum(z_tmp, W_stci)).^2);
end
[~, k_init] = max(J_energy);

% ---------------------------------------------------------
% 步骤 2: 准备共用的矩阵算子 (严格采用你原版代码的定义)
% ---------------------------------------------------------

D1 = eye(M);
D1(1,:) = [];
D1(end+1,:) = 0;
D_m = -eye(M) + D1;  
DD_m = D_m' * D_m;

X_mat = diag(x);
X1_mat = X_mat' * X_mat;

s_init = Y_mat(:, k_init) .* conj(x);
phi_init = angle(sum(s_init.^4)) / 4; 
s_rot = s_init * exp(-1j * phi_init);
m_opt = sign(real(s_rot)) + 1j * sign(imag(s_rot)); % 初始点

% =========================================================
% 核心模块：AM
% =========================================================
MAX_AM_ITER = 4; 

for iter_am = 1:MAX_AM_ITER
    fprintf('\n>>> 全局 AM 交替优化 第 %d 轮 <<<\n', iter_am);
    
    % =====================================================
    % 阶段 1: 固定 m，使用一维 EXPP 优化位置
    % =====================================================
    fprintf('  [1/2] 正在运行一维 Unit Vector EXPP 精准定位...\n');
    t = x .* m_opt; 
    v_corr = Y_mat' * t; 
    
    % 加入波门，防止被全局强噪声干扰
    gate_mask = abs((1:L_shifts)' - k_init) > M/2;
    v_corr(gate_mask) = 0; 
    
    w_tilde = zeros(L_shifts, 1); w_tilde(k_init) = 1;
    z_w = w_tilde;
    t_fista = 1;
    
    lambda_w = 1e-4 * norm(v_corr)^2; 
    L_fw = 2 * norm(v_corr)^2; 
    
    for in_iter = 1:60
        grad_f_w = -2 * real(v_corr .* (v_corr' * z_w)); 
        grad_EXPP_w = -2 * z_w; 
        grad_G_w = grad_f_w + lambda_w * grad_EXPP_w;
        eta_w = 1 / (L_fw + 2 * lambda_w + 1e-8); 
        
        w_next = z_w - eta_w * grad_G_w;
        w_next = proj_simplex_vector(w_next); 
        
        t_fista_next = (1 + sqrt(1 + 4 * t_fista^2)) / 2;
        alpha_l = (t_fista - 1) / t_fista_next;
        z_w = w_next + alpha_l * (w_next - w_tilde);
        
        w_tilde = w_next; t_fista = t_fista_next;
        lambda_w = min(lambda_w * 1.5, 10 * norm(v_corr)^2);
    end
    [~, current_k_est] = max(w_tilde); % 提取最强峰值索引
    
    % =====================================================
    % 阶段 2: 提取物理信号，接入你原版的 LS + EXPP-I 求解器！
    % =====================================================
    fprintf('  [2/2] 正在运行你的原版 LS-EXPP-I 序列恢复...\n');
    y1 = Y_mat(:, current_k_est); % 提取对齐的信号
    Xy1 = X_mat' * y1;
    
    % 严格使用你的参数配置
    alpha_TV = 5; 
    iter_num = 5;
    iter_num2 = 60;
    
    rho = linspace(-1, 5, iter_num2);
    
    % 初始化 k 和 m1
    m1 = m_opt;
    k_scalar = (m1' * Xy1) / (m1' * X1_mat * m1 + 1e-8);
    
    for kter = 1:iter_num

        L = max(eig(abs(k_scalar)^2 * X1_mat + alpha_TV * DD_m));
        
        for ii = 1:iter_num2

            lambda = rho(ii) * L / 2 - 1;
            beta = 1 / abs(max(eig(abs(k_scalar)^2 * X1_mat + alpha_TV * DD_m - lambda * eye(M))));
            
            partial_cm = (abs(k_scalar)^2 * X1_mat * m1 - conj(k_scalar) * Xy1 + alpha_TV * DD_m * m1 - lambda * m1);
            m1 = m1 - beta * partial_cm;
            

            m1 = exp(1j * pi/4) .* m1;
            m1_real = max(min(real(m1), sqrt(2)/2), -sqrt(2)/2);
            m1_imag = max(min(imag(m1), sqrt(2)/2), -sqrt(2)/2);
            m1 = exp(-1j * pi/4) .* (m1_real + 1j * m1_imag);
        end
        
        % 更新复数标量 k
        k_scalar = (m1' * Xy1) / (m1' * X1_mat * m1 + 1e-8);
    end
    m_opt = m1;
end

% =========================================================
% 结果评估与消除四象限模糊
% =========================================================
fprintf('\n>>> EXPP 联合优化完成！<<<\n');
fprintf('真实目标延迟点数: %d\n', N_delayTime + 1);
fprintf('EXPP估算目标位置: %d\n', current_k_est);

% 最终硬判决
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
fprintf('联合求解最终 2-bit 正确率: %.2f%%\n', max_acc);

% =========================================================
% 画图验证
% =========================================================
figure('Name', ' 一维EXPP & LS-EXPP-I', 'Position', [100, 100, 800, 600]);
subplot(2,1,1);
plot(w_tilde, 'LineWidth', 1.5); hold on;
plot(current_k_est, w_tilde(current_k_est), 'r*', 'MarkerSize', 10, 'LineWidth', 2);
title('一维 Unit Vector EXPP 估算位置');
xlabel('滑动窗索引'); ylabel('概率'); grid on; xlim([1, L_shifts]);

subplot(2,1,2);
true_phase = mod(angle(true_m), 2*pi);
best_phase = mod(angle(best_m), 2*pi);

plot(1:M, true_phase, 'b-', 'LineWidth', 3); hold on;
plot(1:M, best_phase, 'r--', 'LineWidth', 2);
title(sprintf('LS-EXPP-I 序列恢复结果 (准确率: %.2f%%)', max_acc));
xlabel('脉内采样点'); ylabel('绝对相位 (rad)');
yticks([0, pi/2, pi, 1.5*pi]); yticklabels({'0', '\pi/2', '\pi', '3\pi/2'});
legend('真实相位', '恢复相位'); ylim([-0.5, 5.5]); grid on;

% ==========================================
% 子函数：极速一维单纯形投影
% ==========================================
function x_proj = proj_simplex_vector(v)
    u = sort(v, 'descend');
    cssv = cumsum(u);
    rho = find(u > (cssv - 1) ./ (1:length(v))', 1, 'last');
    theta = (cssv(rho) - 1) / rho;
    x_proj = max(v - theta, 0);
end