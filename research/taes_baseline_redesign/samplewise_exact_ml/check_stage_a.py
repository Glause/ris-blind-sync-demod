"""Persist the exhaustive per-instance gate; small algebra only, never test data."""
import argparse
import json
from pathlib import Path
import numpy as np
from .solver import phase_sweep,positive_gain
from .correctness import instances,exhaustive


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--pytest-log',required=True)
    a=p.parse_args();log=Path(a.pytest_log).read_text()
    assert '277 passed' in log and 'failed' not in log, 'Stage A test suite must pass first'
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    inputs={};rows=[]
    for name,m,c in instances():
        key=f'M{m}_{name}';inputs[key]=c
        for model in ['complex','positive']:
            r=phase_sweep(c,m,trace=True) if model=='complex' else positive_gain(c,m)
            oracle=exhaustive(c,m,model)
            member=bool(np.any(np.all(oracle['optimal_sequences']==r.indices,axis=1)))
            relative_error=abs(r.explained_energy-oracle['best_score'])/oracle['best_score'] if oracle['best_score'] else 0.
            assert member and relative_error<=3e-12
            rows.append(dict(input_key=key,M=m,gain_model=model,enumerated=oracle['evaluated'],
                score=r.explained_energy,exhaustive_best=oracle['best_score'],relative_error=relative_error,
                returned_indices=r.indices.tolist(),exhaustive_lex_representative=oracle['indices'].tolist(),
                in_exhaustive_optimal_set=member,exhaustive_numerical_tie_count=len(oracle['optimal_sequences']),
                matches_exhaustive_lex_representative=bool(np.array_equal(r.indices,oracle['indices'])),
                gain=[complex(r.gain).real,complex(r.gain).imag],trace=r.trace))
    with (out/'inputs.npz').open('xb') as f:np.savez_compressed(f,**inputs)
    with (out/'per_instance.jsonl').open('x') as f:
        for row in rows:f.write(json.dumps(row,allow_nan=False)+'\n')
    summary=dict(status='PASS',pytest='277 passed',instances=len(inputs),gain_model_instances=len(rows),
        M_values=list(range(1,9)),all_exhaustive_sequence_memberships_passed=True,
        enumerated_sequences=sum(r['enumerated'] for r in rows),
        max_score_relative_error=max(r['relative_error'] for r in rows),
        lex_representative_matches=sum(r['matches_exhaustive_lex_representative'] for r in rows),
        numerical_tie_membership_note='Compare against all exhaustive optima within stated float tolerance; deterministic representative separately checked.',
        additional_tests='277 suite also checks dense insertion/gain/RSS/all-delay ranking for M1..8, rotation, zero ties, invalid inputs, O(M^2) interval reference including M160/320.',
        formal_data_access=False,production_solver_changes=False)
    with (out/'gate.json').open('x') as f:json.dump(summary,f,indent=2,allow_nan=False)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
