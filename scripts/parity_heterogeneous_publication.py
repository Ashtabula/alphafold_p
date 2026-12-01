"""Private Cycle 4 source snapshot, readback and real remote-source regression."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
ROOT=Path(__file__).resolve().parents[1];RT=ROOT/'.loop/runtime'
BRANCH='experiment/ane-gpu-parity-c4-heterogeneous-20261201'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2))
def passed(r):return r['status']=='PASS' and all(r['gates'].values())
def receipt(kind):return next((p,read(p)) for p in (RT/kind).glob('*/result.json') if read(p).get('branch')==BRANCH)

def main():
  p=argparse.ArgumentParser();p.add_argument('phase',choices=['source','push','remote','finish']);a=p.parse_args()
  if a.phase=='source':
    if not passed(read(RT/'parity-c4-local-gate.json')):raise RuntimeError('Local regression failed')
    names=list(read(RT/'parity-c3-source-request.json')['files'])+[
      'alphafold/model/macos_coreml_heterogeneous.py','alphafold/model/macos_coreml_heterogeneous_test.py',
      'alphafold/model/macos_coreml_chunks_test.py','scripts/probe_hwc_heterogeneous.py',
      'scripts/probe_column_subops.py','scripts/probe_chunk_scheduling.py','scripts/prepare_extra_oracle.py',
      'scripts/parity_heterogeneous_summary.py','scripts/parity_heterogeneous_publication.py',
      'docs/ANE_GPU_PARITY_CYCLE4.md']
    save(RT/'parity-c4-source-request.json',dict(version=1,branch=BRANCH,
        message='Measure opt-in HWC-boundary heterogeneous ANE GPU stages and full-row chunk scheduling',
        files={n:sha(ROOT/n) for n in names}))
  elif a.phase=='push':
    sp,s=receipt('git-source')
    gates=dict(local_regression=passed(read(RT/'parity-c4-local-gate.json')),
        source_commit_present=bool(s.get('commit_sha')),
        selected_source_matches=all(sha(ROOT/f)==h for f,h in s['selected_files'].items()))
    save(RT/'parity-c4-push-admission.json',dict(status='PASS' if all(gates.values()) else 'FAIL',gates=gates,
        scope='Source-only experimental checkpoint, no inference adoption',source_receipt=str(sp)))
    if not all(gates.values()):raise RuntimeError('Push prerequisites failed')
    save(RT/'parity-c4-push-request.json',dict(version=1,branch=BRANCH,expected_commit_sha=s['commit_sha'],verify_fresh_clone=True))
  elif a.phase=='remote':
    sp,s=receipt('git-source');pp,push=receipt('git-push');fresh=push.get('remote_fresh_clone',{})
    if 'clone_path' not in fresh:
      save(RT/'parity-c4-remote-admission.json',dict(status='BLOCKED',gates=dict(remote_source=False),remote_regression='NOT_RUN',push_receipt=str(pp)))
      raise RuntimeError('Remote fresh clone BLOCKED/NOT_RUN')
    clone=Path(fresh['clone_path'])
    gates=dict(private_push=push['state']=='PUSHED_VERIFIED' and push['repository']=='Ashtabula/alphafold_p',
        exact_remote_sha=s['commit_sha']==push['remote_readback_sha']==fresh['head_sha'],
        remote_fresh_clone=fresh['state']=='REMOTE_FRESH_CLONE_VERIFIED',
        selected_source_matches=all(sha(clone/f)==h for f,h in s['selected_files'].items()))
    if all(gates.values()):
      chemical=ROOT/'alphafold/common/stereo_chemical_props.txt';target=clone/'alphafold/common/stereo_chemical_props.txt'
      if not target.exists():shutil.copyfile(chemical,target)
      gates['retained_chemical_input_matches']=sha(target)==sha(chemical)
    report=dict(status='PASS' if all(gates.values()) else 'FAIL',gates=gates,clone_path=str(clone),commit=s['commit_sha'],
        source_receipt=str(sp),push_receipt=str(pp),dependency_contract='Fresh remote project source with retained read-only dependencies and hash-verified chemical table; not a dependency reinstall')
    save(RT/'parity-c4-remote-admission.json',report);print(json.dumps(report,indent=2))
    if not all(gates.values()):raise RuntimeError('Remote source admission failed')
  else:
    summary=read(RT/'parity-c4-observations.json');remote=read(RT/'parity-c4-remote-admission.json')
    local=read(RT/'parity-c4-local-gate.json');clone=Path(remote['clone_path'])
    regression=read(clone/'.loop/runtime/parity-c4-remote-gate.json')
    report=dict(status='NOT_ACHIEVED',cycle=4,goal_id='chatgpt-alphafold-ane-gpu-parity-20261130-2050',
        run_id='run-2205e7e200e3358d513e8ddad1104425155cf653eb0518bfbccbaa503bf0a89e',
        executor='codex',source_client='chatgpt',engineering_acceptance='NOT_ACHIEVED',production_adopted=False,
        work_order_evidence=summary,publication=remote,local_regression=local,remote_source_regression=regression,
        current_observation_integrity=dict(local=passed(local),remote=passed(regression),remote_source=passed(remote)),
        original_budget_unchanged=True,recommended_decision='CONTINUE',
        remaining_acceptance=['ANE warm r3 matching fastest matched GPU','Accepted numerical and structural quality with crystal-reference coverage',
          'Meaningful ANE contribution on accepted path','Accepted path full CLI and relaxation','Independent Technical and Strategic acceptance'])
    save(RT/'cycle-4-engineering-report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('work_order_evidence','publication','local_regression','remote_source_regression')},indent=2))

if __name__=='__main__':main()
