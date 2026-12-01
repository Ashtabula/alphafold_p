"""Cycle 5 private source-only publication and remote-source provenance."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
ROOT=Path(__file__).resolve().parents[1];RT=ROOT/'.loop/runtime'
BRANCH='experiment/ane-gpu-parity-c5-surgical-mlp-20261201'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2))
def passed(r):return r['status']=='PASS' and all(r['gates'].values())
def receipt(kind):return next((p,read(p)) for p in (RT/kind).glob('*/result.json') if read(p).get('branch')==BRANCH)


def main():
  p=argparse.ArgumentParser();p.add_argument('phase',choices=['source','push','remote','finish']);a=p.parse_args()
  if a.phase=='source':
    if not passed(read(RT/'parity-c5-local-gate.json')):raise RuntimeError('Local regression failed')
    names=list(read(RT/'parity-c4-source-request.json')['files'])+[
        'alphafold/model/macos_coreml_surgical.py','alphafold/model/macos_coreml_surgical_test.py',
        'scripts/probe_surgical_mlp.py','scripts/prepare_fp16_bridge.py','scripts/build_fp16_bridge.py',
        'scripts/fp16_bridge.py','scripts/check_surgical_residency.py','scripts/admit_surgical_r0.py',
        'scripts/summarize_surgical_r0.py',
        'scripts/parity_surgical_summary.py','scripts/parity_surgical_publication.py',
        'docs/ANE_GPU_PARITY_CYCLE5.md']
    save(RT/'parity-c5-source-request.json',dict(version=1,branch=BRANCH,
        message='Measure opt-in surgical MLP ANE offload, native fp16 boundaries and full-row Extra pipeline',
        files={n:sha(ROOT/n) for n in dict.fromkeys(names)}))
  elif a.phase=='push':
    sp,s=receipt('git-source')
    gates=dict(local_regression=passed(read(RT/'parity-c5-local-gate.json')),
        source_commit_present=bool(s.get('commit_sha')),
        selected_source_matches=all(sha(ROOT/f)==h for f,h in s['selected_files'].items()))
    save(RT/'parity-c5-push-admission.json',dict(status='PASS' if all(gates.values()) else 'FAIL',gates=gates,
        scope='Private source-only experimental checkpoint; no main merge or engineering acceptance',source_receipt=str(sp)))
    if not all(gates.values()):raise RuntimeError('Push prerequisites failed')
    save(RT/'parity-c5-push-request.json',dict(version=1,branch=BRANCH,expected_commit_sha=s['commit_sha'],verify_fresh_clone=True))
  elif a.phase=='remote':
    sp,s=receipt('git-source');pp,push=receipt('git-push');fresh=push.get('remote_fresh_clone',{})
    if 'clone_path' not in fresh:
      save(RT/'parity-c5-remote-admission.json',dict(status='BLOCKED',gates=dict(remote_source=False),remote_regression='NOT_RUN',push_receipt=str(pp)))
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
        source_receipt=str(sp),push_receipt=str(pp),dependency_contract='Fresh remote project source; retained read-only dependencies and verified chemical table, not a dependency reinstall')
    save(RT/'parity-c5-remote-admission.json',report);print(json.dumps(report,indent=2))
    if not all(gates.values()):raise RuntimeError('Remote source admission failed')
  else:
    summary=read(RT/'parity-c5-observations.json');remote=read(RT/'parity-c5-remote-admission.json')
    local=read(RT/'parity-c5-local-gate.json');clone=Path(remote['clone_path'])
    regression=read(clone/'.loop/runtime/parity-c5-remote-gate.json')
    report=dict(status='NOT_ACHIEVED',cycle=5,goal_id='chatgpt-alphafold-ane-gpu-parity-20261130-2050',
        run_id='run-2205e7e200e3358d513e8ddad1104425155cf653eb0518bfbccbaa503bf0a89e',
        executor='codex',source_client='chatgpt',engineering_acceptance='NOT_ACHIEVED',production_adopted=False,
        work_order_evidence=summary,r0=read(RT/'parity-c5-r0-observations.json'),publication=remote,local_regression=local,remote_source_regression=regression,
        current_observation_integrity=dict(local=passed(local),remote=passed(regression),remote_source=passed(remote)),
        original_budget_unchanged=True,
        remaining_acceptance=['ANE warm r3 matching fastest matched GPU','Final numerical and structural quality with crystal-reference coverage',
            'Meaningful ANE contribution on accepted path','Accepted-path full CLI and relaxation','Independent Technical and Strategic acceptance'])
    save(RT/'cycle-5-engineering-report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('work_order_evidence','publication','local_regression','remote_source_regression')},indent=2))

if __name__=='__main__':main()
