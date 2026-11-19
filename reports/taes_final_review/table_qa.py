"""Check the factorial and recall tables against stored full-record outputs."""
import csv,json,re
import numpy as np
from .run import ROOT,OUT,write

def main():
    tex=(ROOT/'manuscript/IEEE_TAES_regular_template_latex/sections/07_experiments.tex').read_text();cn=(ROOT/'manuscript/中文论文.md').read_text()
    data=json.loads((OUT/'uncertainty.json').read_text())['positive_real'];count=0
    for label,name in [('Sample/raw','samplewise__direct_argmax__raw'),('Sample/reg','samplewise__direct_argmax__regularized'),('Block/raw','blockwise__direct_argmax__raw'),('Block/reg','blockwise__direct_argmax__regularized')]:
        p=data[name]['pooled']['candidate'];expected=np.array([p['delay_mae'],p['hit_rate_percent'],p['modulation_accuracy_percent']])
        line=next(s for s in tex.splitlines() if s.startswith(label+' '));values=np.array([float(x) for x in re.findall(r'\d+\.\d+',line)])
        assert len(values)==3 and np.all(abs(values-expected)<=np.array([.000501,.00501,.00501]))
        c=next(s for s in cn.splitlines() if s.startswith('| '+label+' '));np.testing.assert_array_equal([float(x) for x in re.findall(r'\d+\.\d+',c)],values);count+=3
    rows=list(csv.DictReader((OUT/'candidate_recall.csv').open()))
    keys=['raw_delay_hit_percent','true_in_local_percent','recall_top1_percent','recall_top4_percent','recall_top8_percent','selected_hit_percent']
    for prefix,chinese,method in [('Reference','参考','samplewise__native_expp__raw'),('Confirmed','确认','samplewise__direct_argmax__regularized')]:
        for outer in range(3):
            r=next(r for r in rows if r['phase']=='positive_real' and r['snr']=='pooled' and r['method']==method and int(r['outer'])==outer)
            line=next(s for s in tex.splitlines() if s.startswith(prefix+'/'+str(outer+1)+'&'));values=np.array([float(x) for x in re.findall(r'\d+\.\d+',line)])
            np.testing.assert_allclose(values,[float(r[k]) for k in keys],atol=.00501)
            cline=next(s for s in cn.splitlines() if s.startswith('| '+chinese+str(outer+1)+' '));np.testing.assert_array_equal([float(x) for x in re.findall(r'\d+\.\d+',cline)],values);count+=6
    write(OUT/'table_qa.json',dict(passed=True,additional_factorial_and_recall_cells_checked=count,rounding_tolerance_disclosed=True,no_experiment_outputs_changed=True))
    print('factorial and recall bilingual table cells checked:',count)

if __name__=='__main__':main()
