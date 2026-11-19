"""Run unchanged frozen experiment modules in a fresh sibling result directory."""
import argparse,importlib,runpy,sys
from pathlib import Path
from . import run

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('module',choices=['run','cnn_study','evaluate_cnn','lock','summarize','mean_seed_statistics','paper_data'])
    args,remaining=parser.parse_known_args()
    target=args.output.resolve()
    if target.parent != run.ROOT/'results' or target==run.OUT:
        raise ValueError('Use a new sibling under repository/results, e.g. results/taes_review_replay; never the archive directory.')
    run.OUT=target
    if args.module=='lock' and not (target/'validation_lock.json').exists():
        # The original validation run predated the optional input-archive writer;
        # its frozen lock module generates those archives itself. Preserve the
        # newer runner's snapshots before invoking that unchanged lock module.
        archives=list((target/'validation').glob('*.inputs.npz'))
        if archives:
            backup=target/'validation/prelock_input_snapshots';backup.mkdir(exist_ok=False)
            for path in archives:path.rename(backup/path.name)
    sys.argv=[sys.argv[0],*remaining]
    if args.module=='run':run.main()
    else:runpy.run_module('reports.taes_final_review.'+args.module,run_name='__main__')

if __name__=='__main__':main()
