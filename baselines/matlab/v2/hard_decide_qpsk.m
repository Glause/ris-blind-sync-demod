function [m_hard, best_acc, best_phase_shift] = hard_decide_qpsk(m_soft, true_m)
% HARD_DECIDE_QPSK  QPSK hard decision + 4-fold phase ambiguity resolution.
%
%   m_soft      – M x 1 complex soft estimate
%   true_m      – M x 1 true QPSK symbols ([] to skip accuracy check)
%
%   Returns:
%     m_hard           – M x 1 hard QPSK symbols (elements in {1,j,-1,-j})
%     best_acc         – accuracy after ambiguity resolution (0-1), NaN if true_m=[]
%     best_phase_shift – the winning global phase from {1, j, -1, -j}

M = numel(m_soft);

% ----- nearest-neighbour QPSK decision -----
% Rotate by pi/4 so that decision boundaries are on the real/imag axes
z     = m_soft * exp(1j*pi/4);
z_re  = sign(real(z));
z_im  = sign(imag(z));
% handle exact zero (degenerate)
z_re(z_re == 0) = 1;
z_im(z_im == 0) = 1;
m_hard = exp(-1j*pi/4) * (z_re + 1j*z_im) / sqrt(2);
% normalise to unit-amplitude QPSK
m_hard = m_hard ./ abs(m_hard);

best_acc = NaN;
best_phase_shift = 1;

if isempty(true_m)
    return;
end

true_m = true_m(:);
m_hard = m_hard(:);

% ----- 4-fold phase ambiguity resolution -----
max_acc = -1;
for ps = [1, 1j, -1, -1j]
    test = m_hard * ps;
    acc  = sum(abs(test - true_m) < 1e-3) / M;
    if acc > max_acc
        max_acc          = acc;
        best_phase_shift = ps;
    end
end
m_hard   = m_hard * best_phase_shift;
best_acc = max_acc;
end
