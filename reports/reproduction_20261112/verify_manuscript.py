"""Check the compiled manuscript against actual results and retained sources."""
from pathlib import Path
import hashlib
import json
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / 'manuscript/IEEE_TAES_regular_template_latex'
REPORT = Path(__file__).resolve().parent


def main():
    log = (PAPER / 'pc_drlu_draft.log').read_text()
    assert not re.search(r'Overfull|Underfull|undefined|Some font shapes|^!', log, re.M)
    assert 'Done.' in (PAPER / 'pc_drlu_draft.blg').read_text()
    for name in ['IEEEtaes.cls', 'IEEEtaes.bst']:
        assert (PAPER / name).read_bytes() == subprocess.check_output([
            'git', 'show', f'93d4aee:manuscript/IEEE_TAES_regular_template_latex/{name}'], cwd=ROOT)
    for name in ['solver/core.py', 'solver/candidate_search.py', 'simulation.py',
                 'config.py', 'learning/features.py', 'learning/cnn.py']:
        path = f'src/ris_blind_sync/{name}'
        assert (ROOT / path).read_bytes() == subprocess.check_output(['git', 'show', f'93d4aee:{path}'], cwd=ROOT)
    data = json.loads((ROOT / 'results/reproduction_20261112/evaluation.json').read_text())
    text = subprocess.check_output(['pdftotext', '-layout', str(PAPER / 'pc_drlu_draft.pdf'), '-'], text=True)
    assert not re.search(r'\.py\b|\.pth\b|\.json\b|src/|V1|V2|\?\?', text)
    lines = [line.split() for line in text.splitlines()]
    for snr in data['snrs']:
        expected = [str(snr)]
        for method in ('math', 'cnn'):
            m = data['per_snr'][str(snr)][method]
            expected += [f"{m['delay_mae']:.3f}", f"{m['hit_rate_percent']:.1f}",
                         f"{m['modulation_accuracy_percent']:.2f}", f"{m['conditional_accuracy_percent']:.2f}"]
        assert expected in lines, expected
    # Two equations have no cross-reference label, so .aux alone is insufficient.
    source = '\n'.join(p.read_text() for p in (PAPER / 'sections').glob('*.tex'))
    assert source.count(r'\begin{equation}') == 14
    assert all(f'({i})' in text for i in range(1, 15))
    fonts = subprocess.check_output(['pdffonts', str(PAPER / 'pc_drlu_draft.pdf')], text=True)
    assert 'NimbusRom' in fonts and 'Type 3' not in fonts
    info = subprocess.check_output(['pdfinfo', str(PAPER / 'pc_drlu_draft.pdf')], text=True)
    pages = int(re.search(r'Pages:\s+(\d+)', info).group(1))
    assert pages == 6
    report = {
        'passed': True, 'pages': pages, 'equation_numbers': list(range(1, 15)),
        'test_snr_table_rows_checked_against_evaluation': 6,
        'unresolved_references': 0, 'overfull_boxes': 0, 'underfull_boxes': 0,
        'font_substitutions': 0, 'original_class_and_bibliography_style_unchanged': True,
        'scientific_solver_simulation_features_and_network_unchanged': True,
        'remaining_warnings': ['Supplied IEEEtaes.cls declares itself as IEEEphot; retained unchanged.'],
        'pdf_sha256': hashlib.sha256((PAPER / 'pc_drlu_draft.pdf').read_bytes()).hexdigest(),
        'remaining_submission_metadata': ['affiliation', 'city', 'corresponding email', 'funding', 'journal production metadata']}
    (REPORT / 'latex_validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
