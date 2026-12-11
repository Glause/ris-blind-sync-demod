"""Input format and noise estimate for measured I/Q records."""

import struct

import numpy as np


def read_iq(path):
    with path.open("rb") as stream:
        size, channels = struct.unpack("<QQ", stream.read(16))
    if channels != 1 or path.stat().st_size != 16 + 8 * size:
        raise ValueError(f"Inconsistent sample count in {path.name}")
    return np.memmap(path, mode="r", offset=16, dtype="<c8").astype(np.complex128)


def noise_var(y):
    return np.median(np.abs(y) ** 2) / np.log(2)
