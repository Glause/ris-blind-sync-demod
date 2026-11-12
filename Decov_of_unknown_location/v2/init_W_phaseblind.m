function [k_est, score] = init_W_phaseblind(y, x, varargin)
% INIT_W_PHASEBLIND  Phase-blind envelope-energy initialisation of delay index.
%
% PROBLEM
%   At 0 dB SNR the modulation m is unknown, so forming t = x.*m yields a
%   noisy template.  This function avoids using m entirely by matching on
%   instantaneous ENERGY rather than complex correlation.  Specifically:
%
%       J_env(k) = | |y(k:k+M-1)|^2  -  |x|^2 * c_hat |^2    (L2 sense)
%
%   where c_hat = sum(|y(k:k+M-1)|^2) / sum(|x|^2) is the LS scale.
%   Equivalently (after cancelling the positive scale):
%
%       k_est = argmax_k  < |y(k:k+M-1)|^2,  |x|^2 >  /  || |x|^2 ||_2
%
%   This is just a SLIDING INNER PRODUCT of squared envelopes, computed in
%   O(N log N) via FFT-based convolution.
%
%   An optional MULTI-WINDOW refinement averages scores at three window
%   lengths (W/2, W, 2W) to suppress narrowband noise spikes.
%
% INPUTS
%   y      – N x 1 complex received signal
%   x      – M x 1 complex LFM reference
%   Name-Value pairs:
%     'MultiWindow'  true/false (default true)  – average over 3 window sizes
%     'Weights'      1x3 positive weights for the three windows (default [1 2 1])
%
% OUTPUTS
%   k_est  – scalar, 1-based index of estimated start of signal block
%   score  – (N-M+1) x 1 normalised score vector

ip = inputParser;
addRequired(ip, 'y');
addRequired(ip, 'x');
addParameter(ip, 'MultiWindow',  true,    @islogical);
addParameter(ip, 'Weights',      [1 2 1], @(v) numel(v)==3 && all(v>0));
parse(ip, y, x, varargin{:});
opts = ip.Results;

y = y(:);  x = x(:);
N = numel(y);  M = numel(x);
search_len = N - M + 1;

ex  = abs(x).^2;           % M x 1 reference energy template
ey  = abs(y).^2;           % N x 1 received energy

% ---------------------------------------------------------------
% Fast sliding inner-product via FFT convolution
% conv(ey, flip(ex)) evaluated at lags M-1 .. N-1  =>  indices 1..search_len
% ---------------------------------------------------------------
fft_len = 2^nextpow2(N + M - 1);
EY  = fft(ey,  fft_len);
EX  = fft(flip(ex), fft_len);          % matched-filter kernel
C   = real(ifft(EY .* EX));            % cross-correlation
score_base = C(M : M + search_len - 1);% align to k=1..search_len

if ~opts.MultiWindow
    score = score_base / (norm(ex)^2 + 1e-12);
    [~, k_est] = max(score);
    return;
end

% ---------------------------------------------------------------
% Multi-window averaging  (W/2, W, 2W)  where W = round(M/4)
% After the FFT correlation above already covers M-sample window,
% here we additionally accumulate over shorter/longer sub-windows
% using cumulative sum (O(N) each).
% ---------------------------------------------------------------
W0     = round(M / 4);
widths = max(1, round(W0 * [0.5, 1, 2]));
wts    = opts.Weights / sum(opts.Weights);
scores = zeros(search_len, 3);

cs = cumsum([0; ey]);      % prefix sum of |y|^2

for wi = 1:3
    W   = widths(wi);
    % sliding sum of length W within the M-sample block
    % Use the cross-correlation already computed at the base M window.
    % For arbitrary W we do a separate O(N) sliding sum.
    slide = zeros(search_len, 1);
    for k = 1:search_len
        % take the W samples with the largest envelope inside the block
        % (surrogate for peak energy concentration)
        block = ey(k : k+M-1);
        slide(k) = sum(maxk(block, W));  % MATLAB R2017b+
    end
    scores(:, wi) = slide;
end

% normalise each column independently then combine
for wi = 1:3
    s = scores(:, wi);
    rng_s = max(s) - min(s);
    if rng_s > 0, scores(:, wi) = (s - min(s)) / rng_s; end
end
% also include the base correlation score
s0 = score_base;
if max(s0)-min(s0)>0, s0=(s0-min(s0))/(max(s0)-min(s0)); end

score = 0.5*s0 + wts(1)*scores(:,1) + wts(2)*scores(:,2) + wts(3)*scores(:,3);
score = score / max(score + 1e-12);
[~, k_est] = max(score);
end
