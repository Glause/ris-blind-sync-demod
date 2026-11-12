"""Write the final-test lock only after all validation and replay gates pass."""
import json
from pathlib import Path
from ris_blind_sync.provenance import sha256,environment
from .runner import ROOT,OUT,PROTOCOL


def main():
    oracle=OUT/'oracle_validation/selection.json'; delay=OUT/'delay_validation/summary.json'; window=OUT/'window_validation/summary.json'
    for path in [oracle,delay,window,OUT/'sanity_report.json']: assert path.exists(),path
    audit=OUT/'window_validation/matrix_replay_audit.jsonl'
    assert len(audit.read_text().splitlines())==840,'Every validation W must be retained/replayed'
    snapshot=ROOT/'results/expp_diagnostics_20261113/default_snapshot.json'
    original=json.loads(snapshot.read_text())
    for name,digest in original['files'].items(): assert sha256(ROOT/name)==digest,f'Protected artifact changed: {name}'
    document={'provenance':environment(),'protocol_sha256':sha256(PROTOCOL),
      'oracle':json.loads(oracle.read_text()),'delay':json.loads(delay.read_text()),
      'window':json.loads(window.read_text()),
      'validation_sha256':{str(path.relative_to(ROOT)):sha256(path) for path in [oracle,delay,window,audit]},
      'protected_snapshot_sha256':sha256(snapshot),'test_seeds':[9999,10198],
      'no_new_method_test_evaluation_before_this_lock':True,
      'selection_uses_validation_only':True,
      'replay_note':'Validation matrix export is a deterministic replay of the same configurations; all decisions and accuracies were checked unchanged. Original validation outputs were not replaced.',
      'scope_note':'Frozen benchmark was previously observed for V3; it is not claimed globally untouched. No new-method final-test outcomes determine parameters.'}
    with (OUT/'validation_lock.json').open('x') as stream: json.dump(document,stream,indent=2)
    print('Ready to commit pre-test lock',OUT/'validation_lock.json')


if __name__=='__main__': main()
