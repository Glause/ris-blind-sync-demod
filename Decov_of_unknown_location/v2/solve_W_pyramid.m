function [k_est, score_fine] = solve_W_pyramid(y, x, varargin)
% SOLVE_W_PYRAMID  Multi-scale coarse-to-fine delay (TOA) estimation.
%
% MOTIVATION
%   At 0 dB the correlation landscape is extremely noisy at full resolution.
%   Decimating by factor D boosts effective SNR ~sqrt(D) and shrinks the
%   search space so the global peak becomes prominent.  A pyramid of
%   L levels refines from coarse to fine, each level searching only a
%   small neighbourhood around the previous winner.
%
% ALGORITHM (per level l = L, L-1, ..., 1, 0)
%   1. Decimated signals:  y_d = decimate(y, D^l),  x_d = decimate(x, D^l)
%   2. PHASE-BLIND sliding energy correlation (same as init_W_phaseblind)
%   3. Refine: at level l search window  k_prev*D +/- 2*D  (full at l=L)
%   4. Map peak back to full-resolution index
%
% INPUTS
%   y       – N x 1 complex received signal
%   x       – M x 1 complex LFM reference
%   Name-Value:
%     'Levels'     integer >= 1 (default 3)
%     'DecFactor'  integer >= 2 (default 4)
%
% OUTPUTS
%   k_est       – 1-based full-resolution start index
%   score_fine  – full-resolution phase-blind score (for diagnostics)

ip = inputParser;
addRequired(ip,'y'); addRequired(ip,'x');
addParameter(ip,'Levels',    3, @(v)v>=1);
addParameter(ip,'DecFactor', 4, @(v)v>=2);
parse(ip, y, x, varargin{:});
L  = ip.Results.Levels;
D  = ip.Results.DecFactor;

y = y(:);  x = x(:);
N = numel(y);  M = numel(x);

% ---- full-resolution phase-blind score (always computed for output) ----
score_fine = phaseblind_score(y, x, 1, N-M+1);

% ---- coarsest level: search the entire range ----
k_lo = 1;  k_hi = N - M + 1;    % full search at coarsest
k_coarse = 1;                    % running estimate (full-res units)

for lev = L : -1 : 0
    dec = D^lev;
    % decimate (anti-alias low-pass then downsample)
    if dec == 1
        yd = y;  xd = x;
    else
        yd = decimate_safe(y, dec);
        xd = decimate_safe(x, dec);
    end
    Nd = numel(yd);  Md = numel(xd);
    search_d = Nd - Md + 1;
    if search_d < 1, continue; end

    % map full-res search window to decimated grid
    kd_lo = max(1,  floor(k_lo / dec));
    kd_hi = min(search_d, ceil(k_hi / dec));

    sc = phaseblind_score(yd, xd, kd_lo, kd_hi);
    [~, best_rel] = max(sc);
    kd_est = kd_lo + best_rel - 1;

    % map back to full-res and set refined search window
    k_coarse = (kd_est - 1) * dec + 1;
    half_w   = 2 * dec;
    k_lo     = max(1,       k_coarse - half_w);
    k_hi     = min(N-M+1,  k_coarse + half_w);
end

% final fine-resolution pick inside the last narrow window
sc_win = score_fine(k_lo : k_hi);
[~, best_rel] = max(sc_win);
k_est = k_lo + best_rel - 1;
end

% =========================================================================
function sc = phaseblind_score(y, x, k_lo, k_hi)
% Sliding inner-product of squared envelopes (FFT-based), trimmed to window.
ey = abs(y).^2;
ex = abs(x).^2;
N  = numel(y);  M = numel(x);
fft_len = 2^nextpow2(N + M - 1);
C  = real(ifft(fft(ey, fft_len) .* fft(flip(ex), fft_len)));
full_sc = C(M : M + (N-M+1) - 1);   % length N-M+1
sc = full_sc(k_lo : k_hi);
sc = sc(:);
end

% =========================================================================
function xd = decimate_safe(x, D)
% Decimate by integer factor D using Matlab built-in decimate (IIR lowpass).
% Falls back to simple downsampling if the signal is too short.
if numel(x) < 3*D
    xd = x(1:D:end);
    return;
end
% decimate operates on real; handle complex by splitting
if ~isreal(x)
    xd = decimate(real(x), D) + 1j * decimate(imag(x), D);
else
    xd = decimate(x, D);
end
xd = xd(:);
end
