"""Separate small replication with the same settings as evidence.py."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from evidence import rerank
from pilot import synthetic


def replicate(task):
    baseline = synthetic(task)
    result = rerank(baseline)
    result['baseline'] = baseline['rows']['A2']
    result['covered'] = result['truth'] in baseline['starts']
    return result


if __name__ == '__main__':
    tasks = [(seed,snr) for seed in range(6590500,6590516) for snr in (-6,-4,-2)]
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(replicate,tasks))
    Path(__file__).with_suffix('.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in results))
