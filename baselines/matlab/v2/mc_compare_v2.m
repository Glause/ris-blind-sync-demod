% mc_compare_v2.m  -  Monte-Carlo BER/accuracy: V1 vs V2
%
% Runs N_MC independent realisations at each SNR point.
% Compares V1 (sliding energy + L2-TV) vs V2 (pyramid + IRL1 + burn-in).
%
% Usage:  cd v2;  mc_compare_v2

this_dir = fileparts(mfilename('fullpath'));
parent   = fileparts(this_dir);
addpath(this_dir);
addpath(parent);
clc; close all;

%% ---- Monte-Carlo settings ----
SNR_vec = [-6, -3, 0, 3, 6];
N_MC    = 30;
MAX_AM  = 8;
BURNIN  = 2;

%% ---- Signal parameters ----
c        = 3e8;
PRT      = 80e-6;
Tp       = 8e-6;
B        = 10e6;
mu       = B / Tp;
fs       = 4 * B;
Ts       = 1 / fs;
M        = fix(Tp / Ts);
t0       = (0:M-1) / M * Tp;
N        = fix(PRT / Ts);
vr       = 0;
F_mod    = 1e6;
N_split  = 2 * Tp * F_mod;
N_meta   = M / N_split;
ms_set   = [0, pi/2, pi, 3*pi/2];

st_lfm  = exp(1j * pi * mu * t0.^2);
x       = st_lfm.';
X_mat   = diag(x);
X1_mat  = X_mat' * X_mat;

D1   = eye(M); D1(1,:) = []; D1(end+1,:) = 0;
D_m  = -eye(M) + D1;
DD_m = D_m' * D_m;

%% ---- result arrays ----
acc_v1  = zeros(length(SNR_vec), N_MC);
acc_v2  = zeros(length(SNR_vec), N_MC);
kerr_v1 = zeros(length(SNR_vec), N_MC);
kerr_v2 = zeros(length(SNR_vec), N_MC);

fprintf('Monte-Carlo: %d SNR points x %d trials\n\n', length(SNR_vec), N_MC);

for si = 1:length(SNR_vec)
    SNR_dB = SNR_vec(si);
    Gs     = 10^(SNR_dB / 20);
    fprintf('SNR = %+d dB ... ', SNR_dB);

    for mc = 1:N_MC
        rng(si * 1000 + mc);

        % generate modulation
        ind = 0; tempPhase = 0;
        m_true = zeros(1, M);
        for i = 1:M
            if mod(i-1, N_meta) == 0
                ind       = ind + 1;
                tempPhase = ms_set(randsample(4,1));
            end
            m_true(i) = exp(1j * tempPhase);
        end

        R         = (rand(1) + 5) * 1e3;
        N_delay   = round(2*R/(3e8) / Ts);
        k_true    = N_delay + 1;

        sr = zeros(1, N);
        sr(N_delay+1 : N_delay+M) = st_lfm .* m_true;
        sr = Gs*sr + (1/sqrt(2))*(randn(1,N)+1j*randn(1,N));
        y      = sr.';
        true_m = m_true.';

        % V1 core
        [k_v1, ms_v1] = v1_core(y, x, X_mat, X1_mat, DD_m, N, M);
        [~, a_v1]     = hard_decide_qpsk(ms_v1, true_m);
        acc_v1(si,mc)  = a_v1;
        kerr_v1(si,mc) = abs(k_v1 - k_true);

        % V2 core
        [k_v2, ms_v2] = v2_core(y, x, N, M, BURNIN, MAX_AM);
        [~, a_v2]     = hard_decide_qpsk(ms_v2, true_m);
        acc_v2(si,mc)  = a_v2;
        kerr_v2(si,mc) = abs(k_v2 - k_true);
    end

    fprintf('V1=%.1f%%  V2=%.1f%%\n', ...
            mean(acc_v1(si,:))*100, mean(acc_v2(si,:))*100);
end

%% ---- summary ----
fprintf('\n%s\n', repmat('-',1,57));
fprintf('%-8s  %-12s  %-12s  %-10s  %-10s\n', ...
        'SNR(dB)','Acc_V1(%)','Acc_V2(%)','kErr_V1','kErr_V2');
fprintf('%s\n', repmat('-',1,57));
for si = 1:length(SNR_vec)
    fprintf('%-8d  %-12.1f  %-12.1f  %-10.1f  %-10.1f\n', ...
            SNR_vec(si), ...
            mean(acc_v1(si,:))*100, mean(acc_v2(si,:))*100, ...
            mean(kerr_v1(si,:)),    mean(kerr_v2(si,:)));
end
fprintf('%s\n', repmat('-',1,57));

%% ---- plots ----
figure('Name','MC Accuracy','Position',[100 100 700 460]);
plot(SNR_vec, mean(acc_v1,2)*100,'bs-','LineWidth',2,'MarkerSize',8,...
     'DisplayName','V1 baseline'); hold on;
plot(SNR_vec, mean(acc_v2,2)*100,'ro-','LineWidth',2,'MarkerSize',8,...
     'DisplayName','V2 (IRL1+Pyramid+BurnIn)');
yline(80,'k--','80% target','LabelHorizontalAlignment','left','LineWidth',1.2);
xlabel('SNR (dB)'); ylabel('Accuracy (%)');
title('V1 vs V2  Demodulation Accuracy (Monte-Carlo)');
legend('Location','southeast'); grid on; ylim([0 105]); xticks(SNR_vec);

figure('Name','MC Sync Error','Position',[820 100 700 460]);
bar(SNR_vec, [mean(kerr_v1,2), mean(kerr_v2,2)],'grouped');
xlabel('SNR (dB)'); ylabel('Mean |k_{est}-k_{true}| (samples)');
title('V1 vs V2  Synchronisation Error (Monte-Carlo)');
legend('V1','V2','Location','northeast'); grid on; xticks(SNR_vec);

%% ====================================================================
%% LOCAL: V1 core  (sliding-energy init + L2-TV EXPP-II + LS-EXPP-I)
%% ====================================================================
function [k_est, m_soft] = v1_core(y, x, X_mat, X1_mat, DD_m, N, M)
    alpha_TV = 4;
    W_stci = max(1, fix(M/50));
    J = zeros(1, N-M+1);
    for k = 1:N-M+1
        z = y(k:k+M-1) .* conj(x);
        J(k) = sum(abs(movsum(z, W_stci)).^2);
    end
    [~, k_est] = max(J);
    k_est = max(1, min(k_est, N-M+1));

    y1  = y(k_est:k_est+M-1);
    z0  = y1 .* conj(x);
    phi = angle(sum(z0.^4)) / 4;
    sr  = z0 * exp(-1j*phi);
    m1  = (sign(real(sr)) + 1j*sign(imag(sr))) / sqrt(2);

    Xy1 = X_mat' * y1;
    ks  = (m1'*Xy1) / (m1'*X1_mat*m1 + 1e-10);
    rho = linspace(-1, 5, 60);
    for kter = 1:5
        Lv = max(real(eig(abs(ks)^2*X1_mat + alpha_TV*DD_m)));
        for ii = 1:60
            lam  = rho(ii)*Lv/2 - 1;
            Heff = abs(ks)^2*X1_mat + alpha_TV*DD_m - lam*eye(M);
            bt   = 1/max(abs(real(eig(Heff))));
            m1   = m1 - bt*(Heff*m1 - conj(ks)*Xy1);
            m1   = exp(1j*pi/4).*m1;
            m1   = max(min(real(m1),1/sqrt(2)),-1/sqrt(2)) + ...
                   1j*max(min(imag(m1),1/sqrt(2)),-1/sqrt(2));
            m1   = exp(-1j*pi/4).*m1;
        end
        ks = (m1'*Xy1) / (m1'*X1_mat*m1 + 1e-10);
    end
    m_soft = m1;
end

%% ====================================================================
%% LOCAL: V2 core  (pyramid + IRL1-TV W + improved EXPP-I)
%% ====================================================================
function [k_est, m_soft] = v2_core(y, x, N, M, BURNIN, MAX_ITER)
    [k_est, ~] = solve_W_pyramid(y, x, 'Levels',3,'DecFactor',4);
    k_est = max(1, min(k_est, N-M+1));

    y0  = y(k_est:k_est+M-1);
    z0  = y0 .* conj(x);
    phi = angle(sum(z0.^4))/4;
    sr  = z0 * exp(-1j*phi);
    m1  = (sign(real(sr)) + 1j*sign(imag(sr))) / sqrt(2);

    for iter = 1:MAX_ITER
        if iter <= BURNIN
            m_w = ones(M,1);
        else
            m_w = m1;
        end
        [k_est, ~, ~] = solve_W_rwL1(y, x, m_w, k_est, ...
            'OuterIter',4,'InnerIter',80,...
            'GammaScale',1.2,'LambdaScale',5e-4,'Epsilon',0.05);
        k_est = max(1, min(k_est, N-M+1));
        y_ext = y(k_est:k_est+M-1);
        [m1, ~] = solve_m_expp(y_ext, x, m1, ...
            'OuterIter',6,'InnerIter',80,...
            'AlphaTV',4,'RhoMin',-1,'RhoMax',6);
    end
    m_soft = m1;
end
