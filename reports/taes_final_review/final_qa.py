"""Final manuscript, bilingual numbers, references and immutable-history checks."""
import ast,csv,hashlib,json,re,subprocess,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from PIL import Image
from ris_blind_sync.solver.core import hard_quantize,best_phase_acc
from .run import ROOT,HERE,OUT,P,case,write,sha

def main():
    tex=ROOT/'manuscript/IEEE_TAES_regular_template_latex';qa=HERE/'qa';qa.mkdir(exist_ok=True)
    frozen=json.loads((HERE/'FROZEN_REFERENCE.json').read_text())
    for ref,digest in frozen['protected_refs'].items():assert subprocess.check_output(['git','rev-parse',ref],cwd=ROOT,text=True).strip()==digest
    protected=0
    for path,digest in frozen['files'].items():
        if path.startswith(('results/','checkpoints/')) or path.endswith(('IEEEtaes.cls','IEEEtaes.bst','IEEE_TAES_regular_template_latex.tex')):
            assert sha(ROOT/path)==digest,path;protected+=1
    log=(tex/'pc_drlu_draft.log').read_text(errors='replace')
    assert not re.search(r'Overfull|Underfull|undefined|Missing character|Invalid UTF',log,re.I)
    info=subprocess.check_output(['pdfinfo',str(tex/'pc_drlu_draft.pdf')],text=True)
    pages=int(re.search(r'Pages:\s+(\d+)',info).group(1));assert 12<=pages<=13
    pdftext=subprocess.check_output(['pdftotext','-layout',str(tex/'pc_drlu_draft.pdf'),'-'],text=True)
    (qa/'final_rendered_text.txt').write_text(pdftext)
    assert '\ufffd' not in pdftext
    assert 'Algorithm 1' in pdftext and 'Algorithm 2' in pdftext and 'Proof:' in pdftext
    assert not re.search(r'\bW[-– ]EXPP\b',pdftext,re.I)
    cn=(ROOT/'manuscript/中文论文.md').read_text()
    for value in ['87.26','82.51','91.44','0.21','88.17','74.05','90.16','94.15','91.86','83.08','75.50','89.25','91.25','90.83','3.55','5.94','3.17','5.88','90.44','90.42','88.50','84.10']:
        assert value in cn,value
        assert value in pdftext,value
    assert 'I_E L\\log L' not in (tex/'sections/06_convergence_complexity.tex').read_text().split('The complexity expression')[0]
    # Audit active sources, not intentionally retained historical fragments.
    active=[]
    def visit(path):
        if path in active:return
        active.append(path);s=path.read_text()
        for item in re.findall(r'\\input\{([^}]+)\}',s):visit(tex/(item if item.endswith('.tex') else item+'.tex'))
    visit(tex/'pc_drlu_draft.tex');body='\n'.join(p.read_text() for p in active)
    citations={k.strip() for v in re.findall(r'\\cite\{([^}]+)\}',body) for k in v.split(',')}
    bibkeys=set(re.findall(r'@\w+\{([^,]+),',(tex/'references.bib').read_text()))
    renderedkeys=set(re.findall(r'\\bibitem\{([^}]+)\}',(tex/'pc_drlu_draft.bbl').read_text()))
    assert citations==bibkeys==renderedkeys and len(citations)==6,(citations,bibkeys,renderedkeys)
    assert not re.search(r'\.py\b|checkpoint\.pth|src/ris_blind',pdftext)
    for name in ['final_confirmation_metrics','final_candidate_recall','final_structure_phase_controls']:
        for ext in ['pdf','eps','png']:assert sha(OUT/f'figures/{name}.{ext}')==sha(tex/f'figures/{name}.{ext}')
    figure_manifest=json.loads((OUT/'figures/manifest.json').read_text())
    for name,formats in figure_manifest.items():
        for ext,digest in formats.items():assert sha(OUT/f'figures/{name}.{ext}')==digest
        subprocess.run(['gs','-q','-dBATCH','-dNOPAUSE','-sDEVICE=nullpage',str(OUT/f'figures/{name}.eps')],check=True,capture_output=True)
        with Image.open(OUT/f'figures/{name}.png') as im:assert min(im.info['dpi'])>299
    # Oracle arrays are separate from the full blind replay; validate all of them.
    oracle_count=0
    for phase in P['phase_conditions']:
        rs=[json.loads(s) for s in (OUT/f'test/{phase}.oracle.jsonl').read_text().splitlines()]
        cases=[case(s,seed,phase) for s in P['snrs'] for seed in range(130000,130200)]
        with np.load(OUT/f'test/{phase}.inputs.npz') as z:
            np.testing.assert_array_equal(z['y'],np.stack([c['y'] for c in cases]));np.testing.assert_array_equal(z['truth'],np.stack([c['truth'] for c in cases]))
        for structure in P['modulations']:
            name='oracle_'+structure;rows=[r for r in rs if r['method']==name]
            with np.load(OUT/f'test/{phase}__{name}.npz') as z:ms=z['m_cont']
            for c,r,m in zip(cases,rows,ms):
                assert r['k_est']==c['k_true'];assert r['accuracy']==best_phase_acc(hard_quantize(m),c['truth'])[0];oracle_count+=1
    assert oracle_count==4800
    # Check the actual source and LaTeX table cells, including all training SDs.
    data=json.loads((OUT/'paper_data.json').read_text());table=(tex/'sections/generated_confirmation_tables.tex').read_text()
    for snr in P['snrs']:
        p=data['mathematical']['positive_real']['samplewise__direct_argmax__regularized']['per_snr'][str(snr)]['candidate'];q=data['cnn_mean']['positive_real']['positive_real'][str(snr)]
        for v in [f"{p['delay_mae']:.3f}",f"{p['hit_rate_percent']:.2f}",f"{p['modulation_accuracy_percent']:.2f}",f"{q['modulation_accuracy_percent']['mean']:.2f}",f"{q['modulation_accuracy_percent']['training_seed_std']:.2f}"]:
            assert v in table and v in cn,v
    write(OUT/'final_qa.json',dict(passed=True,pages=pages,all_active_citations_resolve=6,
        no_undefined_overfull_underfull_missing_glyphs=True,bilingual_headlines_and_all_table_cells_match=True,
        official_class_style_and_example_unchanged=True,historical_protected_files_checked=protected,
        protected_main_and_W_refs_unchanged=True,oracle_estimates_checked=oracle_count,
        additional_symbol_estimates_checked=json.loads((OUT/'verification.json').read_text())['final_symbol_estimates_checked'],
        fresh_vector_figure_groups_checked=3,active_source_files=[str(p.relative_to(ROOT)) for p in active],
        pdf_sha256=sha(tex/'pc_drlu_draft.pdf'),expected_template_warning='Provided IEEEtaes.cls identifies itself as IEEEphot; preserved exactly, not edited.',
        remaining_administrative_placeholders=['affiliation','correspondence email','funding','journal production dates/volume/DOI']))
    print('final QA passed:',pages,'pages;6 references;all protected refs/history intact;4800 Oracle estimates checked')

if __name__=='__main__':main()
