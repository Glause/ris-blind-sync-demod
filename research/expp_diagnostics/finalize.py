"""Check report provenance and inventory outputs without rerunning experiments."""
import csv
import hashlib
import json
import subprocess
from .runner import ROOT, OUT


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    snapshot = json.loads((OUT/'default_snapshot.json').read_text())
    for path, sha in snapshot['files'].items():
        assert digest(ROOT/path) == sha, path
    for name in ('verification.json', 'delay_and_resource_verification.json'):
        assert json.loads((OUT/name).read_text())['passed']
    manifest = json.loads((OUT/'report_manifest.json').read_text())
    for path, sha in manifest['input_sha256'].items():
        assert digest(OUT/path) == sha, path
    assert digest(OUT/'REPORT.md') == manifest['report_sha256']
    csv_counts = {}
    for path in sorted(OUT.glob('*.csv')):
        with path.open(newline='') as f:
            rows = list(csv.DictReader(f))
        assert rows and all(None not in r for r in rows), path
        csv_counts[path.name] = len(rows)
    assert len(csv_counts) == 6
    checked = {'passed': True, 'protected_files': len(snapshot['files']),
               'both_full_verifications_passed': True,
               'report_and_inputs_sha256_intact': True, 'csv_rows': csv_counts}
    with (OUT/'final_integrity_checks.json').open('x') as f:
        json.dump(checked, f, indent=2)
    target = OUT/'artifact_inventory.json'
    files = [p for p in sorted(OUT.rglob('*')) if p.is_file() and p != target]
    inventory = {str(p.relative_to(OUT)): {'bytes': p.stat().st_size, 'sha256': digest(p)}
                 for p in files}
    result = {'scope': 'All files in this result directory except this inventory itself',
              'code_commit_before_inventory': subprocess.check_output(
                  ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
              'file_count': len(files), 'bytes': sum(p.stat().st_size for p in files),
              'files': inventory}
    with target.open('x') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(checked, indent=2))
    print('SHA-256 inventory entries:', len(files))


if __name__ == '__main__':
    main()
