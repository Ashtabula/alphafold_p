"""Source-only Cycle 2 checkpoint; never integrates the rejected Extra route."""
import argparse
import ast
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.prepare_native_main import digest
RT=ROOT/'.loop/runtime';BRANCH='experiment/ane-further-c2-r3-extra-20261201'
NEW=['scripts/validate_native_r3.py','scripts/inspect_native_r3.py','scripts/prepare_native_extra.py',
  'scripts/build_native_extra.py','scripts/extra_native_models.py','scripts/prepare_extra_models.py',
  'scripts/probe_native_extra.py','scripts/repair_native_extra.py','scripts/summarize_native_extra.py',
  'scripts/checkpoint_native_r3.py','scripts/native_extra_chunks.inc','docs/ANE_FURTHER_CYCLE2.md']
def read(p):return json.loads(Path(p).read_text())
def main():
  p=argparse.ArgumentParser();p.add_argument('phase',choices=('source','push','remote'));a=p.parse_args()
  if a.phase=='source':
    tests=read(RT/'further-c2-targeted-gate.json');r3=read(RT/'further-c2-r3-observations.json');extra=read(RT/'further-c2-extra-observations.json');c1=read(RT/'cycle-1-engineering-report.json')
    for n in NEW:
      if n.endswith('.py'):ast.parse((ROOT/n).read_text(),filename=n)
    gates=dict(targeted_source_regression=tests['status']=='PASS' and all(tests['gates'].values()),
      rank1_r3_gates=r3['status']=='PASS' and all(r3['gates'].values()),
      extra_component_integrity=all(extra['integrity_gates'].values()),
      scientific_implementation_unchanged=all(digest(ROOT/n)==h for n,h in c1['source_selected_hashes'].items() if n!='scripts/benchmark_real_gfp.py'),
      failed_extra_history_retained=Path(extra['failed_history']['report']).exists() and digest(extra['failed_history']['report'])==extra['failed_history']['sha256'],
      no_extra_integration=extra['recommendation']=='CLOSE_EXTRA_ANE_OFFLOAD_AND_PROCEED_TO_RANK1_CLI_CLOSEOUT',new_python_syntax=True)
    gate=dict(status='PASS' if all(gates.values()) else 'FAIL',gates=gates,
      scope='Source-only measurement checkpoint and negative Extra experiment report; not Extra integration, CLI closeout, remote regression or overall acceptance',
      extra_promotion_gate='FAIL retained separately at further-c2-extra-decision-gate.json; this checkpoint does not consume it as a PASS',
      evidence_sha256={str(RT/n):digest(RT/n) for n in ('further-c2-targeted-gate.json','further-c2-r3-observations.json','further-c2-extra-observations.json','further-c2-extra-decision-gate.json')})
    (RT/'further-c2-publication-gate.json').write_text(json.dumps(gate,indent=2))
    if not all(gates.values()):raise ValueError('Source checkpoint validation failed')
    doc=ROOT/'docs/ANE_FURTHER_CYCLE2.md';doc.write_text(doc.read_text()+f"\nTargeted local source regression: {tests['tests']} tests, {tests['skipped']} skipped, all gates PASS. This is not final full local/remote regression. New Python harness source parsed successfully; isolated native source compiled and ten component processes verified native lifetime, error recovery and overlap equivalence.\n\nStage 1 pooled native Main medians: NE 27.779138 s / GPU 30.748290 s. MSA stage medians: NE 2.575720 s / GPU 5.423687 s. Residual non-Main medians: NE 15.575448 s / GPU 16.133576 s. These support Main MSA attribution, while non-Main variation means the full 3.708612 s pooled difference is not a pure device-kernel measurement.\n")
    files=list(c1['source_selected_hashes'])+NEW
    request=dict(version=1,branch=BRANCH,message='Validate balanced GFP r3 native Main candidate and bound Extra ANE overlap feasibility',files={n:digest(ROOT/n) for n in files})
    (RT/'further-c2-source-request.json').write_text(json.dumps(request,indent=2));print(RT/'further-c2-publication-gate.json')
  elif a.phase=='push':
    receipt=next(read(p) for p in (RT/'git-source').glob('*/result.json') if read(p).get('branch')==BRANCH)
    if not all(digest(ROOT/n)==h for n,h in receipt['selected_files'].items()):raise ValueError('Selected source changed')
    request=dict(version=1,branch=BRANCH,expected_commit_sha=receipt['commit_sha'],verify_fresh_clone=True)
    (RT/'further-c2-push-request.json').write_text(json.dumps(request,indent=2));print(json.dumps(request,indent=2))
  else:
    receipt=next(read(p) for p in (RT/'git-push').glob('*/result.json') if read(p).get('branch')==BRANCH)
    source=next(read(p) for p in (RT/'git-source').glob('*/result.json') if read(p).get('branch')==BRANCH);fresh=receipt['remote_fresh_clone'];clone=Path(fresh['clone_path'])
    gates=dict(private_push=receipt['state']=='PUSHED_VERIFIED' and receipt['repository']=='Ashtabula/alphafold_p',
      remote_exact=fresh['head_sha']==receipt['remote_readback_sha']==source['commit_sha'],fresh_clone=fresh['state']=='REMOTE_FRESH_CLONE_VERIFIED',
      selected_source_hashes=all(digest(clone/n)==h for n,h in source['selected_files'].items()))
    report=dict(status='PASS' if all(gates.values()) else 'FAIL',gates=gates,clone_path=str(clone),source_commit=source['commit_sha'],
      scope='Remote source identity only; full remote-source regression NOT_RUN, deferred to Cycle 3')
    (RT/'further-c2-remote-source-gate.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
