"""Validate report/figure integrity and seal the complete new artifact snapshot."""
import json
import shutil
import subprocess
from pathlib import Path
import fitz
from PIL import Image
from .common import ROOT,HERE,OUT,sha,write_json


def main():
    assert json.loads((OUT/'verification.json').read_text())['passed']
    report=json.loads((OUT/'report_manifest.json').read_text())
    assert sha(OUT/'REPORT.md')==report['report_sha256']
    for name,digest in report['inputs'].items():assert sha(OUT/name)==digest
    current=json.loads((OUT/'matched_penalty_comparisons.json').read_text())
    assert current['pooled']['direct_K8']['reference']=='direct_K8'
    prior=OUT/'derived_attempt0/matched_penalty_comparisons.json'
    if prior.exists():
        previous=json.loads(prior.read_text())
        for scope in ['pooled',*current['per_snr']]:
            old=previous['pooled'] if scope=='pooled' else previous['per_snr'][scope]
            new=current['pooled'] if scope=='pooled' else current['per_snr'][scope]
            for name in new:
                a,b=dict(old[name]),dict(new[name]);a.pop('reference');b.pop('reference')
                assert a==b,'Derived reference correction changed numerical results'
    figures=json.loads((OUT/'figures/manifest.json').read_text())['figures']
    for name,formats in figures.items():
        for extension,info in formats.items():assert sha(OUT/f'figures/{name}.{extension}')==info['sha256']
        doc=fitz.open(OUT/f'figures/{name}.pdf');assert len(doc)==1
        page=doc[0];assert page.get_text().strip()
        for word in page.get_text('words'):
            assert word[0]>=-1 and word[1]>=-1 and word[2]<=page.rect.width+1 and word[3]<=page.rect.height+1,(name,word)
        doc.close()
        with Image.open(OUT/f'figures/{name}.png') as im:
            assert im.width>600 and im.height>400
            assert min(im.info['dpi'])>299
    gs=shutil.which('gs')
    if gs:
        for name in figures:
            subprocess.run([gs,'-q','-dBATCH','-dNOPAUSE','-sDEVICE=nullpage',str(OUT/f'figures/{name}.eps')],check=True,capture_output=True)
    changes=subprocess.check_output(['git','diff','--name-only','e70b3c3','--'],cwd=ROOT,text=True).splitlines()
    assert all(p.startswith(('research/w_expp_v2/','results/w_expp_v2/')) for p in changes)
    result=dict(passed=True,figure_groups=len(figures),all_pdf_text_inside_page=True,png_dpi_minimum=299,
        eps_ghostscript_parse_passed=bool(gs),report_input_and_figure_hashes_intact=True,
        source_sha256={str(p.relative_to(HERE)):sha(p) for p in sorted(HERE.iterdir()) if p.is_file()},
        git_scope_only_requested_directories=True)
    write_json(OUT/'final_integrity_checks.json',result)
    target=OUT/'artifact_inventory.json'
    files=[p for p in sorted(OUT.rglob('*')) if p.is_file() and p!=target]
    inventory={str(p.relative_to(OUT)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in files}
    write_json(target,dict(scope='Snapshot of all files in this result root except inventory itself',base_commit='e70b3c3',
        pretest_lock_commit='513863d',code_commit_before_inventory=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        file_count=len(files),total_bytes=sum(v['bytes'] for v in inventory.values()),files=inventory))
    print('final integrity and inventory passed:',len(figures),'figure groups;',len(files),'artifacts')


if __name__=='__main__':main()
