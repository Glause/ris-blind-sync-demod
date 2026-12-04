#!/usr/bin/env python3
"""
Generate Figure 3 and Figure 4 for the manuscript:
- Fig 3: STCI statistic + candidate ranking (successful case at -4 dB)
- Fig 4: Pulse compression + recovered sequence comparison (Layer-1 vs Layer-2)
"""
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from ris_blind_sync.config import SimulationConfig
from ris_blind_sync.simulation import generate_synthetic_case
from ris_blind_sync.solver.core import stci_coarse, best_phase_acc, build_sliding_matrix
from ris_blind_sync.solver.candidate_search import solve_joint

# Generate a typical successful case at -4 dB
seed = 1001042
snr_db = -4.0
cfg = SimulationConfig(seed=seed, snr_db=snr_db)
case_data = generate_synthetic_case(cfg)

# Apply random phase rotation (to match locked test set conditions)
rng = np.random.default_rng(seed + 99_999_999)
phi = rng.uniform(-np.pi, np.pi)
noise = generate_synthetic_case(SimulationConfig(seed=seed, snr_db=-300))['y']
y_full = (case_data['y'] - noise) * np.exp(1j * phi) + noise

k0_true = case_data['n_delay_true_1based'] - 1
m_true = case_data['m_true']
x_ref = case_data['x']
N_full = len(y_full)
M_symbols = len(m_true)

print(f"Seed: {seed}, SNR: {snr_db} dB")
print(f"True delay: {k0_true}")
print(f"Signal length: {N_full}, Symbols: {M_symbols}")

# Build sliding matrix for STCI coarse sync
Y = build_sliding_matrix(y_full, M_symbols)
k_layer1, stci_values = stci_coarse(Y, x_ref, return_statistic=True)

# STCI operates on the sliding matrix where columns correspond to delay candidates
L = Y.shape[1]  # Number of delay candidates
k_range = np.arange(L)

print(f"\nLayer-1 STCI: k_est={k_layer1}, error={k_layer1 - k0_true}")
print(f"STCI search range: {L} candidates")

# Run full pipeline (TAES solver with default params)
result = solve_joint(y_full, x_ref, verbose=False)
k_layer2 = result['k_est']
m_layer2 = result['m_est_hard']  # Use hard-quantized symbols

acc_percent = best_phase_acc(m_layer2, m_true)[0]
print(f"Layer-2 (full pipeline): k_est={k_layer2}, error={k_layer2 - k0_true}")
print(f"Symbol accuracy: {acc_percent:.1f}%")

# Pulse compression reference
n_arr = np.arange(N_full)
fs = 4 * cfg.bandwidth  # Sampling rate (from simulation.py)
Ts = 1 / fs
mu = cfg.bandwidth / cfg.tp  # Chirp rate

pc_output = np.correlate(y_full, x_ref, mode='same')
pc_mag = np.abs(pc_output)
pc_mag_norm = pc_mag / np.max(pc_mag)

# Extract recovered sequences for comparison (align by delay error)
m_layer1_aligned = np.roll(m_true, k_layer1 - k0_true)[:M_symbols]
m_layer2_aligned = m_layer2[:M_symbols]

# =======================
# Figure 3: STCI + Ranking
# =======================
fig3, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

# Top: STCI statistic
ax = axes[0]
ax.plot(k_range, stci_values, 'o-', markersize=3, linewidth=1, color='teal', label='STCI')
ax.axvline(k0_true, color='green', linestyle='--', linewidth=1.5, label=f'True delay ({k0_true})')
ax.axvline(k_layer1, color='orange', linestyle='-.', linewidth=1.5, label=f'Layer-1 est. ({k_layer1})')
ax.set_ylabel('STCI Statistic', fontsize=11)
ax.legend(loc='upper right', fontsize=9)
ax.grid(alpha=0.3)
ax.set_title('(a) STCI Coarse Synchronization', fontsize=11, fontweight='bold')

# Bottom: Candidate ranking (top 20)
ax = axes[1]
sorted_idx = np.argsort(stci_values)[:20]
rank_k = k_range[sorted_idx]
rank_stci = stci_values[sorted_idx]
rank_colors = ['green' if k == k0_true else 'orange' if k == k_layer1 else 'gray' for k in rank_k]

ax.barh(range(len(rank_k)), rank_stci, color=rank_colors, alpha=0.7, edgecolor='black', linewidth=0.5)
ax.set_yticks(range(len(rank_k)))
ax.set_yticklabels([f'{k}' for k in rank_k], fontsize=8)
ax.set_xlabel('STCI Value', fontsize=11)
ax.set_ylabel('Delay Hypothesis', fontsize=11)
ax.invert_yaxis()
ax.grid(axis='x', alpha=0.3)
ax.set_title('(b) Top-20 Candidate Ranking', fontsize=11, fontweight='bold')

fig3.tight_layout()
fig3.savefig('results/layer2_locked/fig3_stci_ranking.pdf', dpi=300, bbox_inches='tight')
print("\n[OK] Figure 3 saved to results/layer2_locked/fig3_stci_ranking.pdf")

# =======================
# Figure 4: Pulse Compression + Sequence Comparison
# =======================
fig4, axes = plt.subplots(3, 1, figsize=(10, 8))

# Top: Pulse compression response
ax = axes[0]
ax.plot(n_arr / fs * 1e6, pc_mag_norm, linewidth=0.8, color='navy', alpha=0.8)
ax.axvline(k0_true * Ts * 1e6, color='green', linestyle='--', linewidth=1.5, label=f'True delay')
ax.axvline(k_layer1 * Ts * 1e6, color='orange', linestyle='-.', linewidth=1.5, label=f'Layer-1 est.')
ax.axvline(k_layer2 * Ts * 1e6, color='red', linestyle=':', linewidth=1.5, label=f'Layer-2 est.')
ax.set_ylabel('Normalized Amplitude', fontsize=11)
ax.set_xlim([0, N_full * Ts * 1e6])
ax.legend(loc='upper right', fontsize=9)
ax.grid(alpha=0.3)
ax.set_title(f'(a) Pulse Compression Response (SNR={snr_db} dB)', fontsize=11, fontweight='bold')

# Middle: Layer-1 recovered sequence (QPSK constellation)
ax = axes[1]
ax.scatter(m_true.real, m_true.imag, s=20, c='green', alpha=0.3, label='True symbols', marker='o')
ax.scatter(m_layer1_aligned.real, m_layer1_aligned.imag, s=15, c='orange', alpha=0.6, label='Layer-1 (delay-aligned)', marker='x')
ax.set_xlim([-1.5, 1.5])
ax.set_ylim([-1.5, 1.5])
ax.set_xlabel('In-Phase', fontsize=10)
ax.set_ylabel('Quadrature', fontsize=10)
ax.axhline(0, color='k', linewidth=0.5)
ax.axvline(0, color='k', linewidth=0.5)
ax.grid(alpha=0.3)
ax.legend(loc='upper right', fontsize=9)
ax.set_title('(b) Layer-1 Recovered Sequence (Delay-Only Synchronization)', fontsize=11, fontweight='bold')

# Bottom: Layer-2 recovered sequence (after Potts demodulation)
ax = axes[2]
ax.scatter(m_true.real, m_true.imag, s=20, c='green', alpha=0.3, label='True symbols', marker='o')
ax.scatter(m_layer2_aligned.real, m_layer2_aligned.imag, s=15, c='red', alpha=0.8, label='Layer-2 (Potts-EM)', marker='s')
ax.set_xlim([-1.5, 1.5])
ax.set_ylim([-1.5, 1.5])
ax.set_xlabel('In-Phase', fontsize=10)
ax.set_ylabel('Quadrature', fontsize=10)
ax.axhline(0, color='k', linewidth=0.5)
ax.axvline(0, color='k', linewidth=0.5)
ax.grid(alpha=0.3)
ax.legend(loc='upper right', fontsize=9)
ax.set_title(f'(c) Layer-2 Recovered Sequence (Accuracy={acc_percent:.1f}%)', fontsize=11, fontweight='bold')

fig4.tight_layout()
fig4.savefig('results/layer2_locked/fig4_pulse_compression_comparison.pdf', dpi=300, bbox_inches='tight')
print("[OK] Figure 4 saved to results/layer2_locked/fig4_pulse_compression_comparison.pdf")

print("\nAll figures generated successfully!")
