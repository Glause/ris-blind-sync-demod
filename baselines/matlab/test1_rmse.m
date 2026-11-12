clc,clear,close all;

rng(20)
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
R = 6.2*1e3;     % 目标距离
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
figure();plot(t*1e6,real(sr));xlabel('时间/us');ylabel('幅度');title('接收信号');
figure();plot(f0/1e6,fftshift(abs(fft(sr))));xlabel('频率');ylabel('幅度');title('第一帧接收信号频谱');
% PC
Hf  = conj(fft(st_pluse,N));% 匹配滤波
sr_fft = fft(sr,N);
sr_pc = ifft(sr_fft.*Hf);
figure();plot(t*c/2/1e3,db(sr_pc(1,:)));xlabel('距离/km');ylabel('幅度/dB');title('脉压');




%% 调整窗

H0 = zeros(M,N);
I = eye(M);
% index_location = N_delayTime;% 1653

pc_result = [];
max_index = [];
for index_location = 1650:1654
% index_location = 2560;
H0(:,index_location+1:index_location+M) = I;
x = st_lfm.';
X = diag(x);
y = sr.';
y_bar = H0*y;


%% 尝试优化

D1 = eye(M);
D1(1,:) = [];
D1(end+1,:) = 0;
D = -eye(M) + D1;  % 变差矩阵
DD = D'*D;

iter_num = 6;
iter_num_H = 50;
iter_num_m = 50;

alpha = 2;  %控制总变差约束

m1 =  exp(1j*2*pi*rand(M,1));
k = 0.2;
fv_list = [];
partial_cm = zeros(M,1);
X1 = X'*X;
Xy1=X'*y_bar;
H = rand(N,M);
times = 0;
rho = linspace(-1,5,iter_num_m);

for kter = 1:iter_num


    % Xy1 = X'*H'*y; 
    % kter
    % % solve H
    % for ii = 1:iter_num_H
    % 
    % 
    % 
    % 
    % end

    % solve m
    L = max(eig(abs(k)^2*X1 + alpha*DD));
    for ii = 1:iter_num_m
        times = times+1;
        lambda = rho(ii)*L/2 - 1;
        beta = 1/abs(max(eig(abs(k)^2*X1 + alpha*DD - lambda*eye(M))));
        
        partial_cm = (k'*k*X1*m1 - conj(k)*Xy1+ alpha*DD*m1 - lambda*m1);
        
        m1_pre = m1;
        m1 = m1 - beta*partial_cm;
        temp_x = real(m1);
        m1 = compareabc(temp_x,-1,ones(N,1));
        
        
        fv = norm(y_bar - k*X*m1,2)^2 + alpha*norm(D*m1,2)^2 - lambda*norm(m1,2)^2;
        fv_list = [fv_list fv];
        % RMSE-T & Norm记录
        RMSE_1(times) = sqrt((1/M)*sum(abs((m1 - m.').^2)));
        Norm_N(times) = norm(y_bar - k*X*m1,2)^2;
        Norm_D(times) =  norm(D*real(m1))^2;
        

    
              
        
    end
    %updata k
    k = (m1'*Xy1) /(m1'*X1*m1);
   
end
fv = norm(y_bar - k*X*m1)^2;
fv_list = [fv_list fv];
% figure()
% plot(1:length(fv_list),fv_list);

% figure();plot(t*1e6,real(sr));xlabel('时间/us');ylabel('幅度');title('接收信号');
% 
% figure();
% subplot(2,1,1);
% plot(real(m),'r');hold on;
% plot(real(m1),'b');
% legend('原始信号','恢复信号')
% title('信号实部');
% ylim([-1 1]);
% 
% subplot(2,1,2);
% plot(imag(m),'r');hold on;
% plot(imag(m1),'b');
% legend('原始信号','恢复信号')
% title('信号虚部');
% ylim([-1 1]);

srr = sr;
srr(index_location+1:index_location+M) = sr(index_location+1:index_location+M).'.*exp(-1j*angle(m1));
srr_fft = fft(srr,N);
srr_pc = ifft(srr_fft.*Hf);
% figure();plot(1:N,db(srr_pc));xlabel('距离/km');ylabel('幅度/dB');title('脉压');
[max_pc,in] = max(db(srr_pc));
pc_result = [pc_result max_pc];
max_index = [max_index in];
end