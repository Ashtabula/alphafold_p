"""Source-only checkpoint and actual private remote-source regression evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]
RT=ROOT/'.loop/runtime'
BRANCH='experiment/ane-gpu-parity-c2-resident-20261201'
LOCAL='parity-c2-local-v2'
def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,value):path.write_text(json.dumps(value,indent=2))
def passed(report):return report['status']=='PASS' and all(report['gates'].values())
def receipt(kind):
  return next((p,read(p)) for p in (RT/kind).glob('*/result.json') if read(p).get('branch')==BRANCH)

def main():
  parser=argparse.ArgumentParser()
  parser.add_argument('phase',choices=['source','push','remote','finish'])
  args=parser.parse_args()
  if args.phase=='source':
    if not passed(read(RT/(LOCAL+'-gate.json'))):raise RuntimeError('Local regression failed')
    previous=read(RT/'parity-source-request.json')['files']
    names=list(previous)+['alphafold/model/macos_coreml_resident.py',
        'alphafold/model/macos_coreml_resident_test.py','scripts/probe_resident_evoformer.py',
        'scripts/probe_resident_precision.py','scripts/parity_resident_summary.py',
        'scripts/parity_resident_publication.py','scripts/verify_resident_export.py','docs/ANE_GPU_PARITY_CYCLE2.md']
    save(RT/'parity-c2-source-request.json',dict(version=1,branch=BRANCH,
        message='Measure opt-in 4D OPM lowering and complete two-layer resident Evoformer',
        files={name:sha(ROOT/name) for name in names}))
  elif args.phase=='push':
    sp,s=receipt('git-source')
    gates=dict(local_regression=passed(read(RT/(LOCAL+'-gate.json'))),
        source_commit_present=bool(s.get('commit_sha')),
        selected_source_matches=all(sha(ROOT/f)==h for f,h in s['selected_files'].items()))
    save(RT/'parity-c2-push-admission.json',dict(status='PASS' if all(gates.values()) else 'FAIL',
        gates=gates,scope='Source-only checkpoint of an unsuccessful experimental route; no inference adoption',
        source_receipt=str(sp)))
    if not all(gates.values()):raise RuntimeError('Source publication prerequisite failed')
    save(RT/'parity-c2-push-request.json',dict(version=1,branch=BRANCH,
        expected_commit_sha=s['commit_sha'],verify_fresh_clone=True))
  elif args.phase=='remote':
    sp,s=receipt('git-source');pp,push=receipt('git-push')
    fresh=push.get('remote_fresh_clone',{})
    if 'clone_path' not in fresh:
      save(RT/'parity-c2-remote-admission.json',dict(status='BLOCKED',
          gates=dict(remote_source=False),remote_regression='NOT_RUN',push_receipt=str(pp)))
      raise RuntimeError('Remote fresh-clone BLOCKED/NOT_RUN')
    clone=Path(fresh['clone_path'])
    gates=dict(private_push=push['state']=='PUSHED_VERIFIED' and push['repository']=='Ashtabula/alphafold_p',
        exact_remote_sha=s['commit_sha']==push['remote_readback_sha']==fresh['head_sha'],
        remote_fresh_clone=fresh['state']=='REMOTE_FRESH_CLONE_VERIFIED',
        selected_source_matches=all(sha(clone/f)==h for f,h in s['selected_files'].items()))
    if all(gates.values()):
      chemical=ROOT/'alphafold/common/stereo_chemical_props.txt'
      target=clone/'alphafold/common/stereo_chemical_props.txt'
      if not target.exists():shutil.copyfile(chemical,target)
      gates['retained_chemical_input_matches']=sha(target)==sha(chemical)
    report=dict(status='PASS' if all(gates.values()) else 'FAIL',gates=gates,
        clone_path=str(clone),commit=s['commit_sha'],source_receipt=str(sp),push_receipt=str(pp),
        dependency_contract='Fresh remote project source; retained read-only scientific dependencies and verified chemical table, not a dependency reinstall')
    save(RT/'parity-c2-remote-admission.json',report)
    print(json.dumps(report,indent=2))
    if not all(gates.values()):raise RuntimeError('Remote source admission failed')
  else:
    summary=read(RT/'parity-c2-observations.json')
    admission=read(RT/'parity-c2-remote-admission.json');clone=Path(admission['clone_path'])
    local=read(RT/(LOCAL+'-gate.json'))
    remote=read(clone/'.loop/runtime/parity-c2-remote-gate.json')
    report=dict(status='NOT_ACHIEVED',cycle=2,
        goal_id='chatgpt-alphafold-ane-gpu-parity-20261130-2050',
        run_id='run-2205e7e200e3358d513e8ddad1104425155cf653eb0518bfbccbaa503bf0a89e',
        source_client='chatgpt',executor='codex',engineering_acceptance='NOT_ACHIEVED',
        recommended_decision='CONTINUE',production_adopted=False,
        work_order_evidence=summary,publication=admission,
        local_regression=local,remote_source_regression=remote,
        current_observation_integrity=dict(local=passed(local),remote=passed(remote),
            remote_source=passed(admission),observations=all(summary['observation_integrity'].values())),
        original_budget_unchanged=True,
        remaining_acceptance=['ANE candidate matching GPU warm r3 performance',
          'Biologically justified numerical tolerance and final structure/pLDDT/pTM quality',
          'Meaningful runtime ANE contribution evidence on an accepted path',
          'Accepted-path crystal reference coverage, full CLI and relaxation',
          'Independent Technical and Strategic acceptance'])
    save(RT/'cycle-2-engineering-report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('work_order_evidence','publication','local_regression','remote_source_regression')},indent=2))

if __name__=='__main__':main()
