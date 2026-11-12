clc,clear,close all;

% rng(20)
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
figure();plot(t*1e6,real(sr));xlabel('时间/us');ylabel('幅度');title('接收信号');
figure();plot(f0/1e6,fftshift(abs(fft(sr))));xlabel('频率');ylabel('幅度');title('第一帧接收信号频谱');
% PC
Hf  = conj(fft(st_pluse,N));% 匹配滤波
sr_fft = fft(sr,N);
sr_pc = ifft(sr_fft.*Hf);
figure();plot(1:N,db(sr_pc(1,:)));xlabel('距离/km');ylabel('幅度/dB');title('脉压');






%% 调整窗

W0 = zeros(M,N);
I = eye(M);
% index_location = N_delayTime;% true=1654 % max<2560

pc_result = [];
max_index = [];
% for index_location = 1650:1654
index_location = 1654;
W0(:,index_location:index_location+M-1) = I;
x = st_lfm.';
X = diag(x);
y = sr.';
y_bar = W0*y;

W0 = W0';
%% 尝试优化

D1 = eye(M);
D1(1,:) = [];
D1(end+1,:) = 0;
D = -eye(M) + D1;  % 变差矩阵
DD = D'*D;

D2 = eye(N);
D2(1,:) = [];
D2(end+1,:) = 0;
D2 = -eye(N) + D2;  % 变差矩阵
DD2 = D2'*D2;
norm_DD2 = norm(DD2);

iter_num = 1;
iter_num_W = 30;
iter_num_W2 = 5;
iter_num_m = 60;

alpha = 500;  %控制总变差约束
gamma = 0;

m1 =  exp(1j*2*pi*rand(M,1));

fv_list = [];
partial_cm = zeros(M,1);
X1 = X'*X;
Xy1=X'*y_bar;
W = rand(N,M);
times = 0;
rho_m = linspace(-2,10,iter_num_m);
f1 = ones(M,1)/sqrt(M);

F = zeros(M, M);
for ii = 0:M-1
    for jj = 0:M-1
        F(ii+1, jj+1) = exp(-1j*2*pi*ii*jj/M)/sqrt(M);
    end
end
alpha_fista = zeros(1,iter_num_W2+1);
alpha_fista(1) = 1;
for ii = 2:length(alpha_fista)
    alpha_fista(ii) = (1 + sqrt(1 + 4*alpha_fista(ii-1)^2) )/2;
end

one_m = ones(M,M);
fv_W = [];
for kter = 1:iter_num


    Xy1 = X'*W'*y; 
    kter
    % solve W
    B = conj(diag(F*X*m.'));
    t = (f1'*B*F)';
    L_W = norm(y,2)^2*norm(t,2)^2 + 2*gamma*norm_DD2*640;
    % eta = 1/L_W;
    lambda_W = 100;
    for ii = 1:iter_num_W
        Z = W;
        W_t = W;
        eta = 1/(L_W + 2*640*lambda_W);
        for kk = 1:iter_num_W2
            paritial_G = -(y*y')*Z*(t*t') + gamma*DD2*Z*one_m + lambda_W*(2*Z*one_m- 4*W_t);
            temp = Z - eta*paritial_G;
            W_t_pre = W_t;
            for jj = 1:M
                temp2 = bisection(real(temp(:,jj)),zeros(N,1),1,4,1e-6);
                W_t(:,jj) = temp2;
            end
            Z = W_t + ((alpha_fista(kk)-1)/alpha_fista(kk+1))*(W_t-W_t_pre);
        end
        W = W_t;        
        lambda_W = lambda_W*2;
        fv_W = [fv_W abs(y'*W*t)^2];
    end

    % % solve m
    % A = conj(diag(fft(W'*y)));
    % f1_bar = (f1'*A*F*X)';
    % F_bar = -f1_bar*f1_bar'+ alpha*DD;
    % beta = 1/abs(max(eig(F_bar - lambda*eye(M))));
    % L = norm(f1_bar,2);
    % for ii = 1:iter_num_m
    %     times = times+1;
    %     lambda = rho_m(ii)*L/2 - 1;
    % 
    % 
    %     partial_cm = ( F_bar*m1- lambda*m1);
    % 
    %     m1_pre = m1;
    %     m1 = m1 - beta*partial_cm;
    %     temp_x = real(m1);
    %     m1 = compareabc(temp_x,-1,ones(N,1));
    % 
    %     fv = abs(f1_bar'*m1)^2; % - alpha*norm(D*m1,2)^2 - lambda*norm(m1,2)^2;
    %     fv_list = [fv_list fv];
    % 
    % 
    % 
    % end

   
end
% fv_list = [fv_list fv];
% figure()
% plot(1:length(fv_list),db(fv_list));

% figure();plot(t*1e6,real(sr));xlabel('时间/us');ylabel('幅度');title('接收信号');

figure();
subplot(2,1,1);
plot(real(m),'r');hold on;
plot(real(m1),'b');
legend('原始信号','恢复信号')
title('信号实部');
ylim([-1 1]);

subplot(2,1,2);
plot(imag(m),'r');hold on;
plot(imag(m1),'b');
legend('原始信号','恢复信号')
title('信号虚部');
ylim([-1 1]);

srr = sr;
srr(index_location:index_location+M-1) = sr(index_location:index_location+M-1).'.*exp(-1j*angle(m1));
srr_fft = fft(srr,N);
srr_pc = ifft(srr_fft.*Hf);
figure();plot(1:N,db(srr_pc));xlabel('距离/km');ylabel('幅度/dB');title('脉压');
[max_pc,in] = max(db(srr_pc));
% end


srrr_pc = ifft(fft(W0'*y.*(exp(-1j*angle(m1)))).*conj(fft(x)));
figure();plot(1:M,db(srrr_pc));xlabel('距离/km');ylabel('幅度/dB');title('脉压');

