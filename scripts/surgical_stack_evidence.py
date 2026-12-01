"""Cycle 6 measurement summaries; gates never imply overall acceptance."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure
BUILD,_=configure()

def main():
  p=argparse.ArgumentParser();p.add_argument('phase',choices=['micro','source','push','remote','progress','roles','promote','crystals','mixed']);a=p.parse_args()
  rt=ROOT/'.loop/runtime'
  read=lambda p:json.loads(p.read_text())
  sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
  save=lambda p,v:p.write_text(json.dumps(v,indent=2))
  if a.phase=='mixed':
    from collections import Counter
    reports={n:read(BUILD/f'parity-c6-mixed-main3-2-{n}/report.json') for n in ('ne','gpu')}
    gates={};observations={}
    for n,r in reports.items():
      observations[n]={k:r.get(k) for k in ('status','warm_s','native_warm_s','pack_s','unpack_s','parity','ANECCompile_FAILED_count','observed_output_dtypes','peak_rss_bytes')}
      gates[n+'_clean']=r['status']=='OBSERVED_NOT_ACCEPTED' and r['ANECCompile_FAILED_count']==0 and r['rss_within_16gib']
      gates[n+'_haiku']=all(v['rel_l2_err']<.001 for v in r['parity'].values())
      if n=='ne':
        m=next(m for m in r['models'] if m['stage']=='msa');counts=Counter(op['preferred'] for op in m['compute_plan'] if op['op'] not in ('const','identity'))
        gates['msa_ne_assignment']=set(counts)=={'MLNeuralEngineComputeDevice'} and m['max_mil_rank']<=3
        observations[n]['msa_typed_device_counts']=dict(counts)
    result=dict(status='PASS' if all(gates.values()) else 'FAIL',gates=gates,observations=observations,scope='Two-layer mixed-I/O diagnostic only, not a full-stack route or engineering acceptance')
    save(rt/'parity-c6-mixed-observations.json',result);print(json.dumps(result,indent=2));return
  if a.phase=='crystals':
    result=read(BUILD/'structure-analysis/parity-c6-r3-crystals.json')
    for name,v in result['predictions'].items():
      print(Path(name).parent.name,{k:{n:r[n] for n in ('ca_rmsd_angstrom','tm_normalized_prediction','aligned_residues','prediction_alignment_coverage','reference_alignment_coverage')} for k,r in v['comparisons'].items()})
    return
  if a.phase=='promote':
    matrix=read(rt/'parity-c6-r0-observations.json');micro=read(rt/'parity-c6-micro-v3-gate.json');tests=read(rt/'parity-c6-stack-final-gate.json')
    passed=lambda r:r['status']=='PASS' and all(r['gates'].values())
    gates=dict(r0_measurement_and_quality=passed(matrix),compiler_clean_and_ne_assignment=passed(micro),current_stack_tests=passed(tests),**matrix['promotion']['f16-ne'])
    report=dict(status='PASS' if all(gates.values()) else 'FAIL',gates=gates,selected_variant='f16-ne',
        declined_variant=matrix['promotion']['f32-ne'],scope='One genuine serial r3 campaign for fp16 NE, exact GPU ablation and fresh production GPU',
        evidence_sha256={str(p):sha(p) for p in [rt/'parity-c6-r0-observations.json',rt/'parity-c6-micro-v3-gate.json',rt/'parity-c6-stack-final-gate.json']},engineering_acceptance='NOT_VERIFIED')
    save(rt/'parity-c6-r3-promotion-gate.json',report);print(json.dumps(report,indent=2));return
  if a.phase=='roles':
    roles=[]
    for p in (ROOT/'.loop').glob('.*cycle-5-review-*-raw-*.json'):
      r=read(p);roles.append(dict(path=str(p),sha256=sha(p),**{k:r.get(k) for k in ('executor','review_role','use_g1_credits','exit_code','cycle','run_id')}))
    worker=[]
    for p in (ROOT/'.loop/.loop_codex_home').glob('*/runner-6/sessions/*/*/*/*.jsonl'):
      with p.open() as stream:
        for line in stream:
          r=json.loads(line)
          if r.get('type')=='turn_context':
            worker.append(dict(path=str(p),model=r.get('payload',{}).get('model'),timestamp=r.get('timestamp')));break
    report=dict(current_worker=worker,historical_reviewers=roles,current_cycle_reviews='NOT_YET_RUN; Controller-owned independent read-only roles',actual_agy_spend='UNMEASURED',paid_openai_api_used=False)
    save(rt/'parity-c6-role-evidence.json',report);print(json.dumps(report,indent=2));return
  if a.phase=='progress':
    for p in BUILD.glob('parity-c6-*/report.json'):
      r=read(p);samples=r.get('warm_samples',[])
      print(p.parent.name,{k:r.get(k) for k in ('status','error','cold_predict_s','warm_mean_plddt','warm_ptm')},'warm',[round(v['predict_s'],4) for v in samples],r.get('surgical_main',{}))
    return
  if a.phase=='micro':
    reports={p.parent.name:read(p) for p in BUILD.glob('parity-c6-*/report.json')}
    for n,r in reports.items():
      print(n,json.dumps({k:r.get(k) for k in ('status','warm_s','native_warm_s','pack_s','unpack_s','parity','ANECCompile_FAILED_count','error')}))
      print('models',json.dumps([{k:m.get(k) for k in ('stage','max_mil_rank','static_device_op_counts')} for m in r.get('models',[])]))
    gates={}
    for n,r in reports.items():
      if 'dynamic-main3' not in n:continue
      msa=next(m for m in r['models'] if m['stage']=='msa')
      gates[n+'_clean']=r['status']=='OBSERVED_NOT_ACCEPTED' and r['ANECCompile_FAILED_count']==0 and r['rss_within_16gib']
      gates[n+'_parity']=all(v['rel_l2_err']<.001 for v in r.get('parity',{}).values())
      if not r['arguments']['gpu']:
        from collections import Counter
        counts=dict(Counter(op['preferred'] for op in msa['compute_plan'] if op['op'] not in ('const','identity')))
        gates[n+'_ne']=counts.get('MLNeuralEngineComputeDevice',0)>0 and set(counts)=={'MLNeuralEngineComputeDevice'} and msa['max_mil_rank']<=3
    save(rt/'parity-c6-micro-v3-gate.json',dict(status='PASS' if gates and all(gates.values()) else 'FAIL',gates=gates,
        reports={str(BUILD/n/'report.json'):sha(BUILD/n/'report.json') for n in reports},engineering_acceptance='NOT_VERIFIED'))
    return
  branch='experiment/ane-gpu-parity-c6-main-stack-20261201'
  if a.phase=='source':
    gate=read(rt/'parity-c6-local-gate.json')
    if gate['status']!='PASS' or not all(gate['gates'].values()):raise RuntimeError('Local regression failed')
    names=list(read(rt/'parity-c5-source-request.json')['files'])+[
        'alphafold/model/modules.py','alphafold/model/macos_coreml_surgical_stack_test.py',
        'scripts/surgical_stack_evidence.py','scripts/probe_stack_cast.py','scripts/summarize_stack_runs.py',
        'scripts/prepare_stack_accuracy.py','scripts/analyze_stack_structures.py','scripts/finalize_stack_cycle.py','docs/ANE_GPU_PARITY_CYCLE6.md']
    save(rt/'parity-c6-source-request.json',dict(version=1,branch=branch,message='Measure opt-in single-callback Main Evoformer stack with exact GPU ablations',files={n:sha(ROOT/n) for n in dict.fromkeys(names)}))
  elif a.phase=='push':
    receipt=next(read(p) for p in (rt/'git-source').glob('*/result.json') if read(p).get('branch')==branch)
    if not all(sha(ROOT/n)==s for n,s in receipt['selected_files'].items()):raise RuntimeError('Source changed')
    local=read(rt/'parity-c6-local-gate.json')
    gates=dict(local_regression=local['status']=='PASS' and all(local['gates'].values()),source_present=bool(receipt['commit_sha']),selected_source_matches=True)
    save(rt/'parity-c6-push-admission.json',dict(status='PASS' if all(gates.values()) else 'FAIL',gates=gates,source_commit=receipt['commit_sha'],engineering_acceptance='NOT_VERIFIED'))
    save(rt/'parity-c6-push-request.json',dict(version=1,branch=branch,expected_commit_sha=receipt['commit_sha'],verify_fresh_clone=True))
  else:
    import shutil
    receipt=next(read(p) for p in (rt/'git-push').glob('*/result.json') if read(p).get('branch')==branch)
    fresh=receipt.get('remote_fresh_clone',{});clone=Path(fresh['clone_path'])
    source=next(read(p) for p in (rt/'git-source').glob('*/result.json') if read(p).get('branch')==branch)
    gates=dict(private_push=receipt['state']=='PUSHED_VERIFIED' and receipt['repository']=='Ashtabula/alphafold_p',
        exact_remote_sha=receipt['remote_readback_sha']==fresh['head_sha']==source['commit_sha'],fresh_clone=fresh['state']=='REMOTE_FRESH_CLONE_VERIFIED',
        selected_source_matches=all(sha(clone/n)==s for n,s in source['selected_files'].items()))
    if not all(gates.values()):raise RuntimeError('Remote source validation blocked')
    table='alphafold/common/stereo_chemical_props.txt'
    if not (clone/table).exists():shutil.copyfile(ROOT/table,clone/table)
    gates['chemical_table_matches']=sha(ROOT/table)==sha(clone/table)
    save(rt/'parity-c6-remote-admission.json',dict(status='PASS' if all(gates.values()) else 'FAIL',gates=gates,clone_path=str(clone),receipt=receipt))
    print(clone)

if __name__=='__main__':main()
