"""All training seeds/phase families; checkpoint selection never sees final tests."""
import argparse,json
import numpy as np
import torch
from ris_blind_sync.learning.cnn import CNN1D
from ris_blind_sync.learning.features import build_iq_context
from .run import OUT,P,case,write,point,sha
from .engine import demod,accuracy

def main():
    ap=argparse.ArgumentParser();ap.add_argument('split',choices=['validation','test']);args=ap.parse_args()
    assert (OUT/args.split/'summary.json').exists()
    if args.split=='test':assert (OUT/'validation_lock.json').exists()
    folder=OUT/('cnn_'+args.split);folder.mkdir(exist_ok=False);torch.set_num_threads(1)
    device=torch.device('cuda:1' if torch.cuda.is_available() and torch.cuda.device_count()>1 else 'cpu')
    selected=json.loads((OUT/'validation_selection.json').read_text())['selected'];lo,hi=P[args.split+'_seeds'];summary={}
    models={family+f'_init{s}':OUT/f'cnn_training/{family}_init{s}/checkpoint.pth' for family in P['phase_conditions'] for s in [0,1,2]}
    models['historical_on_selected']=OUT.parents[1]/'checkpoints/cnn_record_split_seed0.pth'
    models['historical_on_native']=models['historical_on_selected']
    for phase in P['phase_conditions']:
        raw=[json.loads(s) for s in (OUT/args.split/f'{phase}.records.jsonl').read_text().splitlines()]
        mathematical={name:[r for r in raw if r['method']==name] for name in [selected,'samplewise__native_expp__raw']}
        cases=[case(s,seed,phase) for s in P['snrs'] for seed in range(lo,hi+1)];groups={}
        for name,path in models.items():
            model=CNN1D().to(device);model.load_state_dict(torch.load(path,map_location=device,weights_only=True));model.eval()
            base='samplewise__native_expp__raw' if name=='historical_on_native' else selected
            rows=mathematical[base];features=np.stack([build_iq_context(c['y'],c['x'],r['k_est']) for c,r in zip(cases,rows)])
            preds=[]
            with torch.inference_mode():
                for i in range(0,len(features),128):preds.extend((model(torch.from_numpy(features[i:i+128]).to(device)).argmax(1).cpu().numpy()-8).tolist())
            records=[];mods=[]
            for c,r,d in zip(cases,rows,preds):
                k=int(np.clip(r['k_est']+d,0,len(c['y'])-len(c['x'])));m,g=demod(c['y'][k:k+len(c['x'])],c['x']);mods.append(m)
                records.append({key:c[key] for key in ['snr','seed','phase','phi','sample_sha256','k_true']}|dict(k_est=k,accuracy=accuracy(m,c['truth']),k_math=r['k_est'],acc_math=r['accuracy'],delta=d,checkpoint_sha256=sha(path)))
            with (folder/f'{phase}__{name}.jsonl').open('x') as f:
                for r in records:f.write(json.dumps(r)+'\n')
            with (folder/f'{phase}__{name}.npz').open('xb') as f:np.savez_compressed(f,m_cont=np.stack(mods))
            # No receiver timing claim is made from batched evaluation.
            points=[r|dict(runtime=0.) for r in records]
            groups[name]=dict(pooled=point(points),per_snr={str(s):point([r for r in points if r['snr']==s]) for s in P['snrs']},checkpoint_sha256=sha(path))
            groups[name]['pooled'].pop('runtime')
            for values in groups[name]['per_snr'].values():values.pop('runtime')
            print('CNN evaluation',args.split,phase,name,groups[name]['pooled']['accuracy'],flush=True)
        summary[phase]=groups
    write(folder/'summary.json',summary)
    if args.split=='validation':
        phase='uniform_phase';means={family:float(np.mean([summary[phase][family+f'_init{s}']['pooled']['accuracy'] for s in [0,1,2]])) for family in P['phase_conditions']}
        write(OUT/'cnn_validation_selection.json',dict(random_phase_family=max(means,key=lambda k:(means[k],k=='positive_real')),means=means,positive_real_family='positive_real',all_initializations_reported=[0,1,2]))

if __name__=='__main__':main()
