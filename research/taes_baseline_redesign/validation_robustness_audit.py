"""Post-lock validation sensitivity ONLY. Never reselects test configurations."""
import argparse,json
from pathlib import Path
import numpy as np
from .campaign_support import verify_code,write,SNRS
from .campaign_driver import pool_map,am_validation_job
from .campaign_worker import validation_job


def main():
    p=argparse.ArgumentParser();p.add_argument('--folder',required=True);a=p.parse_args();folder=Path(a.folder)
    assert (folder/'independent_completion.json').exists(),'Run only after timed formal jobs finish'
    lock=json.loads((folder/'locked_config.json').read_text());verify_code(lock)
    plan=json.loads((folder/'validation/postlock_validation_audit_plan.json').read_text());target=folder/'validation_postlock_audit';target.mkdir(exist_ok=False)
    audit_lock=lock|{'tuning_seconds':lock['budgets']['high']}
    decisions={}
    for name,fun in [('GA',validation_job),('AM',am_validation_job)]:
        cfgs=[r['config'] for r in lock['validation_decision'][name+'_scores']]
        jobs=[(snr,s,phase,cfg) for cfg in cfgs for phase in lock['phases'] for snr in SNRS for s in plan['additional_validation_seeds']]
        rows=pool_map(fun,jobs,audit_lock,target,lock['workers_per_stage']);write(target/f'{name}_raw.json',rows)
        scored=[]
        for cfg in cfgs:
            runs=[v for r in rows if r['config']==cfg for v in r['runs']]
            scored.append(dict(config=cfg,accuracy=float(np.mean([r['accuracy'] for r in runs])),hit=float(np.mean([r['hit'] for r in runs])),n_runs=len(runs)))
        decisions[name]=dict(frozen_config=lock[name],descriptive_scores=scored,configuration_changed=False)
    write(target/'audit_summary.json',dict(scope='exploratory post-lock validation only; no test outcome used and no parameter reselection',plan=plan,results=decisions))


if __name__=='__main__':main()
