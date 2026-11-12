"""Factor training-centre supervision from test-time inference centre."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from time import perf_counter
from ..learning.inference import load_correction_model, correct_window
from ..provenance import environment, sha256
from . import taes_extension as base

_MODELS = _BASELINE = None


def initialize():
    global _MODELS, _BASELINE
    base.initialize()
    _MODELS={mode:load_correction_model(base.ROOT/f'checkpoints/centre_ablation_{mode}/best.pth',device='cpu') for mode in ('raw','mathematical','mixture')}
    _BASELINE=json.loads((base.OUT/'baselines.json').read_text())['records']


def worker(index):
    previous=base._OLD[index]
    y,x,truth=(base._DATA[key][index] for key in ('y','x','truth'))
    row={key:previous[key] for key in ('snr','seed','k_true','sample_sha256')}
    row['methods']={'v3':base.result(previous['k_math'],base._DATA['m_math'][index],truth)}
    for mode,model in _MODELS.items():
        for centre in ('mathematical','raw'):
            k_center=previous['k_math'] if centre=='mathematical' else _BASELINE[index]['k_raw_training_centre']
            k,delta=correct_window(*model,y,x,k_center)
            item=base.result(k,base.demodulate(y,x,k),truth)
            item.update(centre=int(k_center),delta=int(delta))
            row['methods'][f'{mode}_to_{centre}']=item
            if mode=='mixture' and centre=='mathematical':
                assert k==previous['k_cnn'] and item['accuracy_percent']==previous['acc_cnn']
    return row


def main():
    initialize(); records=[]; symbols=[]; started=perf_counter(); provenance=environment()
    with (base.OUT/'cnn_centres.records.jsonl').open('w') as stream:
        with ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context('spawn'),initializer=initialize) as pool:
            for i,row in enumerate(pool.map(worker,range(1200),chunksize=4)):
                symbols.append({k:v.pop('states') for k,v in row['methods'].items()})
                records.append(row); stream.write(json.dumps(row)+'\n'); stream.flush()
                if (i+1)%100==0:
                    print('cnn_centres',i+1,'/1200',flush=True)
    summary=base.write_summary(records,'cnn_centres',started,provenance,symbols)
    summary['checkpoints']={mode:{'sha256':sha256(base.ROOT/f'checkpoints/centre_ablation_{mode}/best.pth'),
        'summary_sha256':sha256(base.ROOT/f'checkpoints/centre_ablation_{mode}/summary.json')} for mode in _MODELS}
    summary['baseline_sha256']=sha256(base.OUT/'baselines.json')
    (base.OUT/'cnn_centres.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
