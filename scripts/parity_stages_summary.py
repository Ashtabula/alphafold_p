"""Admission and concise measured-stage tables; no fabricated acceptance."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]
RT=ROOT/'.loop/runtime'
BUILD=Path(os.environ['LOOP_BUILD_ROOT'])
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2))
def array_hashes(p):
  with zipfile.ZipFile(p) as archive:
    hashes={}
    for name in ('msa_out.npy','pair_out.npy'):
      h=hashlib.sha256()
      with archive.open(name) as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
      hashes[name]=h.hexdigest()
    return hashes

def main():
  p=argparse.ArgumentParser();p.add_argument('phase',choices=['admission','table','summary'])
  args=p.parse_args()
  if args.phase=='admission':
    prep=BUILD/'parity-c3-prepare/report.json';r=read(prep)
    oracle=BUILD/'parity-c3-oracle';manifest=read(oracle/'manifest.json')
    gates=dict(capture_invariants=all(r['input_gates'].values()),
        preparation_complete=r['status']=='OBSERVED_NOT_ACCEPTED',
        oracle_manifest_matches=sha(oracle/'manifest.json')==r['oracle_manifest_sha256'],
        oracle_arrays_match=all(sha(oracle/f)==h for f,h in manifest.items()),
        source_admitted=read(ROOT/'.loop/checkout-source.json')['commit']=='6b37c3f5f5d293e37548d114e62a53b0356376c8')
    result=dict(status='PASS' if all(gates.values()) else 'FAIL',gates=gates,
        scope='Authentic stage-input admission only',preparation_report=str(prep),preparation_sha256=sha(prep))
    save(RT/'parity-c3-input-admission.json',result);print(json.dumps(result));return
  rows=[]
  for path in sorted(BUILD.glob('parity-c3-*/report.json')):
    r=read(path)
    if r['arguments'].get('mode')=='prepare':continue
    row={k:r.get(k) for k in ['status','arguments','native_warm_s','warm_s','pack_s','unpack_s',
      'parity','peak_rss_bytes','rss_within_16gib','ANECCompile_FAILED_count','thermal_start','thermal_end',
      'resident_layout_warm_s','error','storage_before','storage_after','source_sha256',
      'cold_s','native_cold_s','compiled_path','compilation_s','model_loading_s',
      'initial_builder_conversion_compile_load_s','residual_conversion_s','static_device_op_counts',
      'predict_call_overlap','overlap_contract']}
    if 'opm_reference_range' in r:row['opm_reference_range']=r['opm_reference_range']
    row.update(path=str(path),sha256=sha(path),models=[{k:m.get(k) for k in
      ['name','units','conversion_s','compilation_s','model_loading_s','compute_plan_load_s',
       'max_mil_rank','mil_op_counts','static_device_op_counts','compiled_path','compute_plan_error']} for m in r.get('models',[])])
    rows.append(row)
    if args.phase=='table':
      print(path.parent.name,r['status'],
        'native',round(r.get('native_warm_s',{}).get('median',0),6),
        'total',round(r.get('warm_s',{}).get('median',0),6),
        'errors',r.get('parity',{}),r.get('error',''))
  if args.phase=='summary':
    roles=[];worker=[]
    for path in sorted((ROOT/'.loop').glob('*cycle-2-review-*-raw-*.json')):
      role=read(path)
      roles.append(dict(path=str(path),sha256=sha(path),historical_cycle=2,
          **{k:role.get(k) for k in ('executor','role','use_g1_credits','timestamp','exit_code')}))
    for path in (ROOT/'.loop/.loop_codex_home').glob('*/runner-3/sessions/**/*.jsonl'):
      with path.open() as stream:
        for line in stream:
          event=json.loads(line)
          if event.get('type')=='turn_context':
            worker.append(dict(path=str(path),model=event['payload'].get('model'),timestamp=event.get('timestamp')))
            break
    integrity=dict(all_attempts_terminal=all(r['status']!='RUNNING' for r in rows),
      five_warm_samples=all(len(r['warm_s']['samples'])==5 for r in rows if r['status']=='OBSERVED_NOT_ACCEPTED'),
      rss_within_16gib=all(r['rss_within_16gib'] for r in rows),
      no_required_attempt_failure=all(r['status']=='OBSERVED_NOT_ACCEPTED' for r in rows),
      finite_reported_errors=all(math.isfinite(v) for r in rows for metrics in (r['parity'] or {}).values() for v in metrics.values()),
      retained_final_report_unchanged=sha(ROOT/'docs/ALPHAFOLD2_MACOS_FINAL_REPORT.md')=='74f7fb1a8b3d5d2f008a6aa70e7d83df43e5c15fbc341878c964719709abbbb9')
    result=dict(status='OBSERVED_NOT_ACCEPTED',cycle=3,observations=rows,observation_integrity=integrity,
      production_adopted=False,engineering_acceptance='NOT_ACHIEVED',
      actual_ane_utilization='UNMEASURED',native_fallback_count='UNMEASURED',energy='UNMEASURED',
      role_evidence=dict(current_worker=worker,historical_independent_reviews=roles,
          current_cycle_reviews='NOT_YET_AVAILABLE',authorized_agy_credits=True,actual_spend='UNMEASURED'),
      strategic_guidance=dict(GOAL_ALIGNMENT='Architecture-preserving opt-in lowerings and actual authentic co-execution serve unchanged ANE parity Goal.',
      PROGRESS_TO_ACCEPTANCE='Isolated Haiku stage errors and warm samples identify local precision/latency cost; complete-layer tests evaluate benefit.',
      GOAL_DRIFT_CHECK='No default adoption, synthetic speed claim or replacement acceptance; full-model r3 remains required.',
      CRITICAL_PATH='Candidate must beat matched GPU and validate accumulated quality with credible ANE contribution.',
      COURSE_CORRECTION='Use measured hotspot results to bound lowering and concurrent shard evaluation; preserve unsuccessful variants.'),
      historical_baseline=dict(warm_s=48.910722,scope='Historical r3 GPU, not this cycle'),
      fresh_cycle1_baseline=dict(median_s=51.202227040950675,scope='Prior cycle fresh r3 GPU'))
    lookup={Path(row['path']).parent.name:row for row in rows}
    required=[f'parity-c3-stage-{unit}-{stage}' for unit in ('ne','gpu')
        for stage in ('row','col','msa','opm','tri_mul','tri_attn','pt')]
    required += [f'parity-c3-reference-{n}' for n in (1,2)]
    required += [f'parity-c3-resident-{unit}-{n}' for unit in ('ne','gpu') for n in (1,2)]
    required += [f'parity-c3-co-{kind}-{n}' for kind in ('ne-gpu','gpu-ablation') for n in (1,2)]
    required += [f'parity-c3-co-msa-{kind}' for kind in ('ne-gpu','gpu-ablation')]
    required += [f'parity-c3-existing-gpu-{stage}' for stage in ('row','msa','pt')]
    required += [f'parity-c3-improved-ne-{stage}-{attention}' for stage in ('row','col')
        for attention in ('explicit_batched','explicit_prescale')]
    required += ['parity-c3-improved-ne-tri_attn-explicit_prescale']
    required += [f'parity-c3-improved-ne-opm-{tile}' for tile in (16,32)]
    required += [f'parity-c3-improved-gpu-{stage}-explicit_prescale' for stage in ('row','col','tri_attn')]
    required += ['parity-c3-improved-gpu-opm-32']
    required += [f'parity-c3-opm-layer1-ne-{kind}' for kind in ('loop','tile','scaled')]
    required += ['parity-c3-resident-ne-2-scaled','parity-c3-resident-gpu-2-scaled',
        'parity-c3-resident-ne-4-scaled','parity-c3-resident-ne-4-chain2-scaled',
        'parity-c3-co-traced-ne-gpu-1','parity-c3-co-traced-gpu-ablation-1']
    integrity['required_reports_complete']=all(name in lookup and lookup[name]['status']=='OBSERVED_NOT_ACCEPTED' for name in required)
    result['required_reports']=required
    ref=lookup['parity-c3-reference-2']['warm_s']['median']
    ne=lookup['parity-c3-resident-ne-2-scaled']['warm_s']['median']
    result['candidate_adoption_gate']=dict(status='FAIL',gates=dict(
        two_layer_ne_matches_matched_gpu=ne<=ref,
        full_r3_quality_and_structure_accepted=False,
        meaningful_runtime_ane_contribution_on_accepted_path=False),
        reason='Bounded candidate measurements do not establish full r3 ANE acceptance',
        two_layer_ne_to_gpu_ratio=ne/ref)
    result['failure_history']=[dict(path=str(BUILD/name/'report.json'),sha256=sha(BUILD/name/'report.json'),
        reason='Unscaled blocked OPM introduces a large native numerical failure; original arrays and source snapshots retained')
        for name in ('parity-c3-resident-ne-2','parity-c3-opm-layer1-ne-tile')]
    result['resource_contract']='Python process peak RSS only; aggregate Apple service/compiler RSS and internal cache paths are UNMEASURED'
    result['observed_min_free_bytes']={volume:min(r['storage_after'][volume]['free'] for r in rows)
        for volume in rows[0]['storage_after']}
    result['blocked_or_not_run']=['Default adoption blocked by performance and accumulated precision evidence',
        'Full candidate r3, final structure/pLDDT/pTM, crystal-reference and relaxation acceptance NOT_RUN',
        'Runtime ANE utilization, native fallback counts and energy UNMEASURED']
    a=array_hashes(BUILD/'parity-c3-resident-ne-4-scaled/candidate-final.npz')
    b=array_hashes(BUILD/'parity-c3-resident-ne-4-chain2-scaled/candidate-final.npz')
    result['four_layer_boundary_comparison']=dict(final_arrays_byte_identical=a==b,single_group=a,two_groups=b)
    result['max_process_peak_rss_bytes']=max(row['peak_rss_bytes'] for row in rows)
    result['total_ANECCompile_FAILED_occurrences']=sum(row['ANECCompile_FAILED_count'] for row in rows)
    save(RT/'parity-c3-observations.json',result)
    lines=['| Experiment | Native median s | Host median s | Host min–max s | Host stdev s | Relative L2 error(s) |',
           '|---|---:|---:|---|---:|---|']
    for row in rows:
      if not row['warm_s']:continue
      w=row['warm_s'];n=row['native_warm_s']
      error=', '.join(f'{k}: {v["rel_l2_err"]:.6g}' for k,v in row['parity'].items())
      lines.append(f'| {Path(row["path"]).parent.name.removeprefix("parity-c3-")} | {n["median"]:.6f}'
        f' | {w["median"]:.6f} | {w["min"]:.6f}–{w["max"]:.6f} | {w["stdev"]:.6f} | {error} |' if n else
        f'| {Path(row["path"]).parent.name.removeprefix("parity-c3-")} | included | {w["median"]:.6f}'
        f' | {w["min"]:.6f}–{w["max"]:.6f} | {w["stdev"]:.6f} | {error} |')
    save(RT/'parity-c3-observations.json',result)
    (RT/'parity-c3-measured-table.md').write_text('\n'.join(lines)+'\n')
    print(RT/'parity-c3-observations.json')

if __name__=='__main__':main()
