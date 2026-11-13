"""Prespecified matched-penalty and search-factor contrasts, without selection."""
import json
from .common import OUT,write_json
from .statistics import summarize


def canonical(c):
    return dict(kind=c['kind'],lambda_end=c.get('lambda_end',.1),K=c.get('K',8),H=c.get('H',8),
                initial_u=c.get('initial_u','coarse_vertex'),steps=c.get('steps',60),
                schedule=c.get('schedule','linear'),shared_bound=c.get('shared_bound',False))


def main():
    summary=json.loads((OUT/'blind_test/summary.json').read_text());configs=summary['configs']
    records={n:[json.loads(x) for x in (OUT/f'blind_test/{n}.jsonl').read_text().splitlines()] for n in configs}
    lookup={json.dumps(canonical(c),sort_keys=True):n for n,c in reversed(list(configs.items()))}
    references={}
    for name,c in configs.items():
        ref=canonical(c);ref['kind']='one_d'
        references[name]=lookup.get(json.dumps(ref,sort_keys=True),name)
    compared=summarize(records,references)
    compared['scope']='Matched available one-dimensional penalty control at the same lambda, step budget, initialization, step bound, schedule and search settings. Self-reference means no matched 1D control is available; no independent contrast is claimed.'
    write_json(OUT/'matched_penalty_comparisons.json',compared)
    primary=[f'{kind}_K{k}' if kind=='direct' else f'{kind}_selected_K{k}' for kind in ['direct','one_d','structured'] for k in [1,8]]
    refs={n:n.replace('K8','K1') for n in primary}
    search=summarize({n:records[n] for n in primary},refs)
    search['scope']='K=8 versus K=1 within each window generator; explicitly unequal demodulation budget, not a penalty effect.'
    write_json(OUT/'search_budget_comparisons.json',search)
    print('matched penalty and search contrasts saved')


if __name__=='__main__':main()
