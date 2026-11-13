"""Final page/font bounds, unchanged primitive audit and artifact inventory."""
import ast,hashlib,json,re,subprocess,xml.etree.ElementTree as ET
from pathlib import Path
from .run import ROOT,HERE,OUT,sha,write

def main():
    tex=ROOT/'manuscript/IEEE_TAES_regular_template_latex';qa=json.loads((OUT/'final_qa.json').read_text());assert qa['passed']
    assert json.loads((OUT/'table_qa.json').read_text())['passed']
    frozen=json.loads((HERE/'FROZEN_REFERENCE.json').read_text())
    for ref,digest in frozen['protected_refs'].items():assert subprocess.check_output(['git','rev-parse',ref],cwd=ROOT,text=True).strip()==digest
    unchanged=['src/ris_blind_sync/simulation.py','src/ris_blind_sync/config.py','src/ris_blind_sync/learning/features.py','src/ris_blind_sync/learning/cnn.py','src/ris_blind_sync/learning/inference.py','src/ris_blind_sync/learning/train.py']
    for name in unchanged:assert sha(ROOT/name)==frozen['files'][name],name
    path='src/ris_blind_sync/solver/core.py';old=subprocess.check_output(['git','show','856170c:'+path],cwd=ROOT,text=True);current=(ROOT/path).read_text()
    def functions(s):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)}
    a,b=functions(old),functions(current)
    assert all(a[name]==b[name] for name in a),'A frozen numerical primitive changed'
    xml=subprocess.check_output(['pdftotext','-bbox',str(tex/'pc_drlu_draft.pdf'),'-']).decode('utf8')
    # Legacy math-font character codes are not legal XML1.0 characters. Filter
    # only the XML transport text; keep every word's position and the PDF intact.
    controls=[c for c in xml if ord(c)<32 and c not in '\n\r\t']
    xml=''.join(c for c in xml if ord(c)>=32 or c in '\n\r\t')
    doc=ET.fromstring(xml);pages=[p for p in doc.iter() if p.tag.rsplit('}',1)[-1]=='page'];assert len(pages)==13
    for page in pages:
        width,height=float(page.attrib['width']),float(page.attrib['height'])
        for w in page.iter():
            if w.tag.rsplit('}',1)[-1]=='word':
                x=w.attrib;assert float(x['xMin'])>=-1 and float(x['yMin'])>=-1 and float(x['xMax'])<=width+1 and float(x['yMax'])<=height+1,x
    fonts=subprocess.check_output(['pdffonts',str(tex/'pc_drlu_draft.pdf')],text=True)
    with (HERE/'qa/final_fonts.txt').open('x') as f:f.write(fonts)
    images=subprocess.check_output(['pdfimages','-list',str(tex/'pc_drlu_draft.pdf')],text=True)
    with (HERE/'qa/final_image_inventory.txt').open('x') as f:f.write(images)
    assert len(images.strip().splitlines())==2,'Unexpected raster figure in final PDF'
    for name in ['overall_framework_standalone','qpsk_convex_hull_standalone']:
        subprocess.run(['gs','-q','-dBATCH','-dNOPAUSE','-sDEVICE=nullpage',str(tex/f'figures/{name}.eps')],check=True,capture_output=True)
    write(OUT/'final_integrity_checks.json',dict(passed=True,final_pages=13,all_page_text_bounds_valid=True,bbox_transport_math_control_codes_filtered=len(controls),
        final_figures_vector=True,unchanged_simulation_config_learning_files=unchanged,
        all_original_core_primitive_ASTs_identical=True,pdf_sha256=sha(tex/'pc_drlu_draft.pdf'),
        code_commit_before_seal=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        main_and_independent_W_refs=frozen['protected_refs'],main_and_independent_W_refs_verified_in_final_qa=True))
    target=OUT/'artifact_inventory.json';files=[]
    for folder in [HERE,OUT]:
        files.extend(p for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p!=target)
    # Final manuscript, used styles and figures are included in the same digest catalogue.
    active=[ROOT/p for p in qa['active_source_files']]
    active += [tex/'pc_drlu_draft.pdf',tex/'pc_drlu_draft.bbl',tex/'references.bib',tex/'IEEEtaes.cls',tex/'IEEEtaes.bst',ROOT/'manuscript/中文论文.md']
    for name in ['final_confirmation_metrics','final_candidate_recall','final_structure_phase_controls','overall_framework_standalone','qpsk_convex_hull_standalone']:
        active.extend(tex/f'figures/{name}.{ext}' for ext in ['pdf','eps'])
    files=sorted(set(files+active));values={str(p.relative_to(ROOT)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in files}
    write(target,dict(scope='Final review source/report/results and active manuscript; excludes caches and this inventory itself',file_count=len(values),bytes=sum(v['bytes'] for v in values.values()),files=values))
    print('sealed',len(values),'artifacts;13 pages;all original core primitives unchanged')

if __name__=='__main__':main()
