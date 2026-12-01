"""Prepare explicit source-only private checkpoint requests after validation."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.prepare_native_main import digest
RT=ROOT/'.loop/runtime';BRANCH='experiment/ane-further-c1-native-20261201'
def main():
  p=argparse.ArgumentParser();p.add_argument('phase',choices=['source','push','remote']);a=p.parse_args()
  read=lambda path:json.loads(path.read_text())
  if a.phase=='source':
    tests=read(RT/'further-c1-native-final-gate.json')
    if tests['status']!='PASS' or not all(tests['gates'].values()):raise ValueError('Final targeted regression failed')
    files=['alphafold/model/macos_coreml_heterogeneous.py','alphafold/model/macos_coreml_surgical.py','alphafold/model/macos_coreml_native_stack_test.py',
      'scripts/fp16_bridge.py','scripts/benchmark_real_gfp.py','scripts/native_main_stack.inc','scripts/prepare_native_main.py','scripts/build_native_main.py',
      'scripts/probe_native_main.py','scripts/campaign_native_main.py','scripts/refresh_native_main.py','scripts/read_native_main.py','scripts/read_native_r0.py',
      'scripts/native_main_integration.py','scripts/admit_native_main.py','scripts/admit_native_ring.py','scripts/validate_native_ring.py',
      'scripts/summarize_native_main.py','scripts/checkpoint_native_main.py','docs/ANE_FURTHER_CYCLE1.md']
    request=dict(version=1,branch=BRANCH,message='Measure opt-in native Core ML handoff and bounded IOSurface reuse on GFP',files={n:digest(ROOT/n) for n in files})
    (RT/'further-c1-source-request.json').write_text(json.dumps(request,indent=2));print(RT/'further-c1-source-request.json')
  elif a.phase=='push':
    receipt=next(read(p) for p in (RT/'git-source').glob('*/result.json') if read(p).get('branch')==BRANCH)
    if not all(digest(ROOT/n)==h for n,h in receipt['selected_files'].items()):raise ValueError('Selected source changed')
    request=dict(version=1,branch=BRANCH,expected_commit_sha=receipt['commit_sha'],verify_fresh_clone=True)
    (RT/'further-c1-push-request.json').write_text(json.dumps(request,indent=2));print(json.dumps(request,indent=2))
  else:
    receipt=next(read(p) for p in (RT/'git-push').glob('*/result.json') if read(p).get('branch')==BRANCH)
    source=next(read(p) for p in (RT/'git-source').glob('*/result.json') if read(p).get('branch')==BRANCH)
    fresh=receipt['remote_fresh_clone'];clone=Path(fresh['clone_path'])
    gates=dict(private_push=receipt['state']=='PUSHED_VERIFIED' and receipt['repository']=='Ashtabula/alphafold_p',
      remote_exact=fresh['head_sha']==receipt['remote_readback_sha']==source['commit_sha'],fresh_clone=fresh['state']=='REMOTE_FRESH_CLONE_VERIFIED',
      source_hashes=all(digest(clone/n)==h for n,h in source['selected_files'].items()))
    report=dict(status='PASS' if all(gates.values()) else 'FAIL',gates=gates,clone_path=str(clone),source_sha=source['commit_sha'])
    (RT/'further-c1-remote-admission.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
