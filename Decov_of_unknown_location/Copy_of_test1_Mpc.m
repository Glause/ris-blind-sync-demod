clc,clear,close all;


%% 发射信号设置
c = 3e8;         % 光速
PRT = 80e-6;    % 脉冲重复周期
PRF = 1/PRT;     % 脉冲重复频率
Tp = 16e-6;     % 脉宽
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
R = (rand(1) + 5)*1e3;     % 目标距离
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

%% === 真正纯净版：高鲁棒盲同步与盲解调 (剔除错误平滑，保留多假设对齐) ===
disp('--- 开始进行纯净版盲解调 ---');

search_len = N - M + 1;
J_cost_robust = zeros(1, search_len);

% 1. 基于短时相干积累 (STCI) 的鲁棒盲同步
W_stci = max(1, fix(M / 50)); % 自适应局部相干窗口
st_conj = conj(st_lfm);

for k = 1:search_len
    z = sr(k : k+M-1) .* st_conj;
    % 仅在信号内部做局部相干压制噪声，绝不对 k 轴的代价函数做平滑！
    z_stci = movsum(z, W_stci); 
    J_cost_robust(k) = sum(abs(z_stci).^2);
end

% 2. 目标探测与精确定位 (保持峰值的尖锐性)
[~, k_peak_robust] = max(J_cost_robust);
estimated_delayTime_idx = k_peak_robust - 1;
fprintf('真实目标延迟点数: %d\n', N_delayTime);
fprintf('盲估计目标延迟点数: %d\n', estimated_delayTime_idx);

% 3. 调制序列的高精度盲恢复
z_opt = sr(k_peak_robust : k_peak_robust+M-1) .* st_conj;

% Viterbi-Viterbi 算法估计全局初始相位偏移
global_phase_offset = angle(sum(z_opt.^4)) / 4;
z_comp = z_opt * exp(-1j * global_phase_offset);

% 局部平滑降噪 (这步平滑是加在已对齐的信号上，是安全的)
z_smooth = movmean(z_comp, W_stci);

est_phase_raw = mod(angle(z_smooth), 2*pi);
possible_phases = [0, pi/2, pi, 1.5*pi];
m_recovered = zeros(1, M);
for i = 1:M
    [~, min_idx] = min(abs(exp(1j*est_phase_raw(i)) - exp(1j*possible_phases)));
    m_recovered(i) = possible_phases(min_idx);
end

% 4. 多假设全局最优对齐 (解决盲解调天生的象限模糊)
true_phase_list = mod(phaseList, 2*pi);
max_correct_rate = 0;
best_m_recovered = m_recovered;

for phase_shift = [0, pi/2, pi, 1.5*pi]
    test_m = mod(m_recovered + phase_shift, 2*pi);
    % 容差判断，避免浮点数精度问题
    current_rate = sum(abs(exp(1j*test_m) - exp(1j*true_phase_list)) < 1e-3) / M * 100;
    
    if current_rate > max_correct_rate
        max_correct_rate = current_rate;
        best_m_recovered = test_m;
    end
end

fprintf('纯净修复后序列盲恢复正确率: %.2f%%\n', max_correct_rate);

% 5. 可视化
figure('Name', '纯净版鲁棒盲解调', 'Color', 'w');
subplot(2,1,1);
plot(1:search_len, J_cost_robust, 'b', 'LineWidth', 1.5);
hold on;
plot(k_peak_robust, J_cost_robust(k_peak_robust), 'r*', 'MarkerSize', 10, 'LineWidth', 2);
title('代价函数 J(k) (未经平滑，保持尖锐)');
xlabel('延迟点数'); ylabel('积分幅度'); grid on;

subplot(2,1,2);
plot(1:M, true_phase_list, 'b-', 'LineWidth', 2);
hold on;
plot(1:M, best_m_recovered, 'r--', 'LineWidth', 1.5);
title('超表面调制序列恢复结果 (多假设最优对齐)');
xlabel('脉内采样点序号'); ylabel('绝对相位 (rad)');
yticks(possible_phases); yticklabels({'0', '\pi/2', '\pi', '3\pi/2'});
legend('真实相位', '最佳恢复相位'); grid on; ylim([-0.5, 5]);