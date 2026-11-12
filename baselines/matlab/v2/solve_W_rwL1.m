function [k_est, row_sums, W_opt] = solve_W_rwL1(y, x, m_cur, k_init, varargin)
% SOLVE_W_RWL1  FISTA + Reweighted-L1 TV solver for delay matrix W.
%
% PURPOSE
%   Replace the L2-TV penalty in the original EXPP-II stage with a
%   REWEIGHTED-L1 (IRL1) total-variation penalty on the row-sum vector
%   w = W*1_M.  This approximates the L0 norm, enforcing a SHARP
%   rectangular profile rather than the smooth Gaussian blob of L2-TV.
%
% OBJECTIVE  (per outer IRL1 iteration)
%   min_{W in simplex-matrix}  -2 Re(y^H W t)
%                            + gamma * sum_i  r_i |[D_W (W*1)]_i|
%                            - lambda_e * ||W||_F^2
%   where  w = W*1_M,  r_i = 1/(|[D_W w]_i| + eps)  (IRL1 reweight)
%
% The proximal step for L1 on w is applied via soft-thresholding in the
% difference domain, then back-mapped to the full W before simplex
% projection (column-wise).
%
% INPUTS
%   y        N x 1  complex received signal
%   x        M x 1  complex LFM reference
%   m_cur    M x 1  current modulation estimate
%   k_init   scalar 1-based initial guess for start index
%   Name-Value parameters (all optional):
%     OuterIter    IRL1 outer reweighting rounds      (default 4)
%     InnerIter    FISTA gradient steps per round     (default 100)
%     GammaScale   L1-TV weight / ||y||^2             (default 1.0)
%     LambdaScale  EXPP polarisation weight / ||y||^2 (default 5e-4)
%     Epsilon      IRL1 denominator stabiliser        (default 0.05)
%
% OUTPUTS
%   k_est     scalar  estimated 1-based start index
%   row_sums  N x 1   row-sum profile of final W  (for diagnostics)
%   W_opt     N x M   final relaxed W matrix

%% ---- parse inputs ----
ip = inputParser;
addRequired(ip,'y');      addRequired(ip,'x');
addRequired(ip,'m_cur');  addRequired(ip,'k_init');
addParameter(ip,'OuterIter',   4,     @(v)v>=1);
addParameter(ip,'InnerIter',   100,   @(v)v>=1);
addParameter(ip,'GammaScale',  1.0,   @(v)v>0);
addParameter(ip,'LambdaScale', 5e-4,  @(v)v>0);
addParameter(ip,'Epsilon',     0.05,  @(v)v>0);
parse(ip, y, x, m_cur, k_init, varargin{:});
OUT  = ip.Results.OuterIter;
IN   = ip.Results.InnerIter;
gSc  = ip.Results.GammaScale;
lSc  = ip.Results.LambdaScale;
eps0 = ip.Results.Epsilon;

y = y(:);  x = x(:);  m_cur = m_cur(:);
N = numel(y);  M = numel(x);

%% ---- pre-compute operators ----
t_vec    = x .* m_cur;                          % M x 1  template
norm2_y  = max(norm(y)^2, 1e-10);
norm2_t  = max(norm(t_vec)^2, 1e-10);

% Lipschitz constant of data-fidelity gradient w.r.t. W:
%   f(W) = -2 Re(y^H W t)  =>  grad_W f = -2 Re(y t^H)  (real part)
%   ||grad_W f(A) - grad_W f(B)||_F <= 2||y||*||t|| * ||A-B||_F
%   => L_f = 2 * ||y|| * ||t||  (operator norm bound)
L_f = 2 * sqrt(norm2_y) * sqrt(norm2_t) + 1e-10;

gamma0   = gSc * norm2_y;       % base L1-TV coefficient
lambda0  = lSc * norm2_y;       % base EXPP polarisation

%% ---- initialise W at k_init ----
W = zeros(N, M);
for i = 1:M
    W(min(k_init+i-1, N), i) = 1;
end

%% ---- IRL1 outer loop ----
r = ones(N-1, 1);       % initial uniform reweights  (r_i = 1/(|d_i|+eps))

for outer = 1:OUT

    % Ramp up regularisation strength over IRL1 rounds
    gamma    = gamma0   * (1 + outer);         % L1-TV weight
    lambda_e = lambda0  * min(outer * 3, 20);  % EXPP push

    % Effective Lipschitz for gradient + EXPP quadratic term:
    %   EXPP term: -lambda_e ||W||_F^2  =>  grad = -2*lambda_e*W
    %   contributes L_expp = 2*lambda_e to the Lipschitz bound
    L_total = L_f + 2*lambda_e + 1e-10;
    eta     = 1 / L_total;      % FISTA step size

    % Soft-threshold for L1-TV prox:
    %   prox_{ gamma * r_i |d_i| }(d_i) = soft(d_i, gamma*r_i)
    thresh_vec = gamma * r;     % (N-1) x 1  per-difference threshold

    W_tilde = W;   Z = W;   t_fista = 1;

    for in_it = 1:IN
        %-- gradient of data fidelity  f(Z) = -2 Re(y^H Z t) --
        %   grad_Z f = -2 * Re( (y t^H) )   [treating Re/Im independently]
        %   Exact gradient:  -( y * t_vec' + conj(y * t_vec') ) = -2*real(y)*real(t)^T ... 
        %   Since W is real-valued (simplex matrix), we only need real part:
        corr_s  = y' * Z * t_vec;               % scalar
        grad_f  = -2 * real(corr_s * (y * t_vec'));  % N x M
        % Note: grad_f_{ij} = d/dW_{ij} [-2 Re(y^H W t)]
        %                   = -2 Re(y_i^* t_j)  = -2 real(conj(y_i)*t_j)
        grad_f2 = -2 * real(conj(y) * t_vec.');  % N x M  (exact, vectorised)

        %-- gradient of EXPP polarisation  -lambda_e ||W||_F^2 --
        grad_expp = -2 * lambda_e * Z;           % N x M

        %-- gradient descent step (no TV gradient: handled via prox) --
        W_grad = Z - eta * (grad_f2 + grad_expp); % N x M

        %-- proximal step: L1-TV on row-sum w = W_grad * 1_M --
        %   We apply soft-thresholding to the DIFFERENCES of w, then
        %   reconstruct w and distribute back to W.
        w_gs   = sum(W_grad, 2);             % N x 1  row-sums after gradient
        d_w    = diff(w_gs);                 % (N-1) x 1  differences
        d_soft = sign(d_w) .* max(abs(d_w) - thresh_vec, 0);  % soft-thresh
        % Reconstruct w from d_soft via least-squares (Tikhonov):
        %   min_w  ||Dw - d_soft||^2 + eps_reg * ||w - w_gs||^2
        %   => closed form: solve tridiagonal system
        w_new = reconstruct_from_diff(d_soft, w_gs);

        % Distribute w_new back to W: shift each column uniformly
        delta_w = w_new - w_gs;              % N x 1  correction
        W_prox  = W_grad + (delta_w / M) * ones(1, M);  % spread equally

        %-- column-wise simplex projection --
        W_next = proj_simplex_col(W_prox);

        %-- FISTA momentum update --
        t_next  = (1 + sqrt(1 + 4*t_fista^2)) / 2;
        alpha_m = (t_fista - 1) / t_next;
        Z       = W_next + alpha_m * (W_next - W_tilde);

        W_tilde = W_next;
        t_fista = t_next;
    end
    W = W_tilde;

    %-- update IRL1 reweights from current row-sum differences --
    w_cur = sum(W, 2);
    d_cur = abs(diff(w_cur)) + eps0;
    r     = 1 ./ d_cur;          % r_i = 1 / (|d_i| + eps)
    r     = r / max(r);          % normalise to [0,1] for stability
end

%% ---- extract peak from row-sum profile ----
row_sums = sum(W, 2);
[~, k_est] = max(row_sums);
k_est  = max(1, min(k_est, N - M + 1));
W_opt  = W;
end

%% =========================================================================
function w = reconstruct_from_diff(d, w_ref)
% Reconstruct N x 1 vector w from (N-1) x 1 difference vector d
% such that diff(w) = d, anchored to have minimum distance to w_ref.
%
%   Solution: w(k) = w(1) + cumsum(d)(k-1)  for k>=2
%   w(1) chosen to minimise ||w - w_ref||^2:
%     w(1) = mean(w_ref - [0; cumsum(d)])
N  = numel(w_ref);
csd = [0; cumsum(d)];    % N x 1  cumulative sum starting at 0
w1 = mean(w_ref - csd);
w  = w1 + csd;
end
