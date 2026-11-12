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
SNR = -2;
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
%% === 纯粹最优化框架：交替最小化与 TV 正则化 (应对未知初相与非合作调制) ===
disp('--- 开始运行 AM-TV 最优化框架 ---');

% 1. 快速粗同步 (利用短时能量积分寻找目标所在区间)
search_len = N - M + 1;
J_cost_energy = zeros(1, search_len);
W_stci = max(1, fix(M / 50)); 
st_conj = conj(st_lfm);

for k = 1:search_len
    z = sr(k : k+M-1) .* st_conj;
    z_stci = movsum(z, W_stci); 
    J_cost_energy(k) = sum(abs(z_stci).^2);
end

[~, k_peak] = max(J_cost_energy);
fprintf('真实目标延迟点数: %d\n', N_delayTime);
fprintf('STCI粗估计延迟点数: %d\n', k_peak - 1);

%% 2. 核心算法：交替最小化 (Alternating Minimization) + Viterbi
% 提取目标处的 De-chirp 信号
z_opt = sr(k_peak : k_peak+M-1) .* st_conj;

% 定义离散状态字典 (假设已知是2-bit调制，但不知道初相)
% 即使敌方使用的是非正交的奇怪相位，只要修改这里的字典即可
possible_phases = [0, pi/2, pi, 1.5*pi];
states = exp(1j * possible_phases);
num_states = length(states);

% 设置 TV 正则化系数 lambda (控制对“慢跳变”先验的信任度)
% 设为信号平均能量的一个比例，以自适应不同信噪比
lambda_tv = 0.5 * mean(abs(z_opt).^2); 

% 初始化
MAX_ITER = 5; % 交替最小化通常收敛极快，3-5次即可
v_seq = ones(1, M); % 初始化调制序列 (全1)
c_est = 0;          % 初始化复幅度 (包含目标强度和未知初相)

disp('开始 AM-TV 迭代...');
for iter = 1:MAX_ITER
    % =========================================================
    % 步骤 A: 固定离散序列 v_seq，更新复幅度 c
    % 闭式解：最小二乘投影
    % =========================================================
    c_est = sum(z_opt .* conj(v_seq)) / sum(abs(v_seq).^2);
    
    % =========================================================
    % 步骤 B: 固定复幅度 c，利用 Viterbi 算法更新离散序列 v_seq
    % 目标: min |z - c*v|^2 + lambda_tv * |v(i) - v(i-1)|^2
    % =========================================================
    cost_matrix = zeros(num_states, M);
    path_matrix = zeros(num_states, M);
    
    % 初始化第一个点的代价 (纯发射代价，无状态转移)
    for s = 1:num_states
        cost_matrix(s, 1) = abs(z_opt(1) - c_est * states(s))^2;
    end
    
    % Viterbi 前向计算
    for i = 2:M
        for curr_state = 1:num_states
            % 计算发射代价 (Emission Cost)
            emission_cost = abs(z_opt(i) - c_est * states(curr_state))^2;
            
            % 计算所有可能的前序状态到当前状态的转移代价 (Transition Cost) + 前序累积代价
            temp_costs = zeros(1, num_states);
            for prev_state = 1:num_states
                transition_cost = lambda_tv * abs(states(curr_state) - states(prev_state))^2;
                temp_costs(prev_state) = cost_matrix(prev_state, i-1) + transition_cost;
            end
            
            % 寻找最小代价及对应的路径
            [min_cost, best_prev_state] = min(temp_costs);
            cost_matrix(curr_state, i) = min_cost + emission_cost;
            path_matrix(curr_state, i) = best_prev_state;
        end
    end
    
    % Viterbi 回溯寻找全局最优序列
    [~, best_last_state] = min(cost_matrix(:, M));
    optimal_state_seq = zeros(1, M);
    optimal_state_seq(M) = best_last_state;
    
    for i = M-1:-1:1
        optimal_state_seq(i) = path_matrix(optimal_state_seq(i+1), i+1);
    end
    
    % 更新 v_seq
    v_seq = states(optimal_state_seq);
    
    % 计算当前目标函数值用于监控收敛
    tv_penalty = sum(abs(diff(v_seq)).^2);
    total_cost = sum(abs(z_opt - c_est * v_seq).^2) + lambda_tv * tv_penalty;
    fprintf('  Iter %d: Cost = %.4f, 估计幅度 |c| = %.4f, 估计初相 = %.2f rad\n', ...
        iter, total_cost, abs(c_est), angle(c_est));
end

%% 3. 结果评估与对齐
% 提取恢复出的相对相位序列
m_recovered_am = angle(v_seq);

% 多假设最优对齐 (评估波形恢复的绝对准确率)
true_phase_list = mod(phaseList, 2*pi);
max_correct_rate_am = 0;
best_m_recovered_am = mod(m_recovered_am, 2*pi);

for phase_shift = [0, pi/2, pi, 1.5*pi]
    test_m = mod(m_recovered_am + phase_shift, 2*pi);
    current_rate = sum(abs(exp(1j*test_m) - exp(1j*true_phase_list)) < 1e-3) / M * 100;
    if current_rate > max_correct_rate_am
        max_correct_rate_am = current_rate;
        best_m_recovered_am = test_m;
    end
end

fprintf('\nAM-TV 最优化框架序列恢复正确率: %.2f%%\n', max_correct_rate_am);

%% 4. 可视化
figure('Name', 'AM-TV 联合最优化结果', 'Color', 'w');
plot(1:M, true_phase_list, 'b-', 'LineWidth', 2);
hold on;
plot(1:M, best_m_recovered_am, 'r--', 'LineWidth', 1.5);
title(sprintf('AM-TV 算法恢复结果 (正确率: %.2f%%)', max_correct_rate_am));
xlabel('脉内采样点序号'); ylabel('绝对相位 (rad)');
yticks(possible_phases); yticklabels({'0', '\pi/2', '\pi', '3\pi/2'});
legend('真实相位', 'AM-TV 恢复相位'); grid on; ylim([-0.5, 5]);