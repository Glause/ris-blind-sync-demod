"""Small, JSON-safe provenance records for reproducible runs."""
from datetime import datetime, timezone
import hashlib
import platform
import subprocess

import numpy as np
import torch


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def environment():
    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()
    return {
        "utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "platform": platform.platform(),
        "torch_threads": torch.get_num_threads(),
    }
