function [m_est, k_scalar] = solve_m_expp(y_ext, x, m_init, varargin)
% SOLVE_M_EXPP  Improved LS-EXPP-I demodulator for 2-bit (QPSK) sequence.
%
% IMPROVEMENTS OVER ORIGINAL
%   1. Hessian-adaptive step size  beta = 1/lambda_max(H)  recomputed
%      per outer iteration only (not every rho step), cutting cost.
%   2. Warm-start: m_init comes from previous AM round.
%   3. Monotone GEOMETRIC rho schedule: rho grows from rho_min to rho_max,
%      applying polarisation push progressively.
%   4. Origin-collapse guard: lambda_m is lower-bounded to prevent
%      the EXPP term from dragging m to zero at low SNR.
%   5. Channel scalar k_s updated via closed-form LS after each m update.
%
% OBJECTIVE
%   min_{m in P4}  ||y_ext - k_s X m||^2
%               + alpha_m ||D_m m||^2
%               - lambda_m ||m||^2
%   P4 = {m : closed rotated box for QPSK, radius 1/sqrt(2)}
%
% INPUTS
%   y_ext   M x 1  complex extracted signal block
%   x       M x 1  complex LFM reference
%   m_init  M x 1  initial modulation estimate
%   Name-Value (all optional):
%     OuterIter    k_s / m alternation rounds          (default 6)
%     InnerIter    EXPP-I gradient steps per round     (default 80)
%     AlphaTV      TV smoothness weight                (default 4)
%     RhoMin       rho schedule minimum                (default -1)
%     RhoMax       rho schedule maximum                (default 6)
%
% OUTPUTS
%   m_est     M x 1  soft QPSK estimate (NOT hard-decided)
%   k_scalar  complex  final channel gain estimate

%% ---- parse ----
ip = inputParser;
addRequired(ip,'y_ext');  addRequired(ip,'x');  addRequired(ip,'m_init');
addParameter(ip,'OuterIter', 6,   @(v)v>=1);
addParameter(ip,'InnerIter', 80,  @(v)v>=1);
addParameter(ip,'AlphaTV',   4,   @(v)v>=0);
addParameter(ip,'RhoMin',   -1,   @isnumeric);
addParameter(ip,'RhoMax',    6,   @isnumeric);
parse(ip, y_ext, x, m_init, varargin{:});
OUT      = ip.Results.OuterIter;
IN       = ip.Results.InnerIter;
alpha_m  = ip.Results.AlphaTV;
rho_min  = ip.Results.RhoMin;
rho_max  = ip.Results.RhoMax;

y_ext  = y_ext(:);  x = x(:);  m_init = m_init(:);
M = numel(x);

%% ---- operators ----
X_mat  = diag(x);
X1_mat = X_mat' * X_mat;

D1        = eye(M); D1(1,:) = []; D1(end+1,:) = 0;
D_m       = -eye(M) + D1;
DD_m      = D_m' * D_m;

Xy1 = X_mat' * y_ext;

%% ---- initialise ----
m1       = m_init;
k_scalar = (m1' * Xy1) / (m1' * X1_mat * m1 + 1e-10);

rho = linspace(rho_min, rho_max, IN);

%% ---- outer AM loop: alternate k_scalar <-> m ----
for kter = 1:OUT
    ks2   = abs(k_scalar)^2;
    H_fix = ks2 * X1_mat + alpha_m * DD_m;

    L_H = eig_max_power(H_fix, 30);
    L_H = max(L_H, 1e-8);

    for ii = 1:IN
        rho_i    = rho(ii);
        lambda_m = rho_i * L_H / 2 - 1;
        lambda_m = min(lambda_m,  0.45 * L_H);
        lambda_m = max(lambda_m, -0.9  * L_H);

        L_eff = max(L_H - lambda_m, 1e-10);
        beta  = 1 / L_eff;

        grad = (H_fix - lambda_m * eye(M)) * m1 - conj(k_scalar) * Xy1;
        m1   = m1 - beta * grad;

        m1     = exp(1j*pi/4) .* m1;
        r_clip = 1/sqrt(2);
        re_m   = max(min(real(m1),  r_clip), -r_clip);
        im_m   = max(min(imag(m1),  r_clip), -r_clip);
        m1     = exp(-1j*pi/4) .* (re_m + 1j*im_m);
    end

    denom    = real(m1' * X1_mat * m1);
    k_scalar = (m1' * Xy1) / (max(denom, 1e-10));
end

m_est = m1;
end

%% =========================================================================
function ev = eig_max_power(A, max_iter)
M  = size(A, 1);
v  = ones(M,1) / sqrt(M);
ev = 1;
for k = 1:max_iter
    Av     = A * v;
    ev_new = norm(Av);
    if ev_new < 1e-14, break; end
    v = Av / ev_new;
    if abs(ev_new - ev) / (abs(ev) + 1e-10) < 1e-5, break; end
    ev = ev_new;
end
ev = ev_new;
end
