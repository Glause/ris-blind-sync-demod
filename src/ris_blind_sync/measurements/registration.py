"""Estimate the inter-acquisition offset from held-out wideband envelopes."""

import argparse
import json
from pathlib import Path
import re

import numpy as np
from scipy.signal import correlate

from .io import read_iq
from .wideband import lfm_template


def group_envelope(group):
    frames = []
    for path in sorted(group.rglob("EchoData_*.mmap")):
        power = np.abs(read_iq(path))**2
        mid_power = np.mean(power[len(power)//3:2*len(power)//3])
        noise_floor = np.mean(power[:len(power)//15])
        if mid_power > 50 * noise_floor:
            frames.append(power / mid_power)
    return np.median(np.stack(frames), axis=0)


def transition(power, center, smoothing=769):
    margin = 37500
    segment = power[max(0, center - margin):center + margin]
    cumulative = np.r_[0.0, np.cumsum(segment)]
    return np.diff((cumulative[smoothing:] - cumulative[:-smoothing]) / smoothing)


def estimate_offset(data):
    control = group_envelope(next(data.glob("WaveChoice_filewave_20251102_143329-*")))
    length = len(lfm_template())
    cumulative = np.r_[0.0, np.cumsum(control)]
    onset = int(np.argmax(cumulative[length:] - cumulative[:-length]))
    centers = (onset, onset + length)
    control_edges = [transition(control, center) for center in centers]
    rows = []
    for group in sorted(data.rglob("WaveChoice_filewave_*-Fs-1.2GHz-*")):
        bit = re.search(r"-(\d+)bit", group.name)
        if not bit or int(bit[1]) == 2 or group.parent.name.startswith("WaveChoice_filewave_"):
            continue
        power = group_envelope(group)
        shifts = []
        for center, control_edge in zip(centers, control_edges):
            corr = correlate(transition(power, center), control_edge, mode="full", method="fft")
            shifts.append(int(corr.argmax()) - len(control_edge) + 1)
        rows.append({"control_bit": int(bit[1]), "leading_samples": shifts[0], "trailing_samples": shifts[1]})
    leading = float(np.median([row["leading_samples"] for row in rows]))
    trailing = float(np.median([row["trailing_samples"] for row in rows]))
    return {"offset_samples": (leading + trailing) / 2,
            "leading_median_samples": leading, "trailing_median_samples": trailing,
            "controls": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    print(json.dumps(estimate_offset(parser.parse_args().data), indent=2))
