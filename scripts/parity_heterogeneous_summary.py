"""Measured Cycle 4 table and retained failures, never adoption by exit status."""
import json
import os
from pathlib import Path
import hashlib
import math
import sys
ROOT=Path(__file__).resolve().parents[1]
BUILD=Path(os.environ['LOOP_BUILD_ROOT'])

def main():
  rows=[]
  for path in sorted(BUILD.glob('parity-c4-*/report.json')):
    r=json.loads(path.read_text())
    row={k:r.get(k) for k in ['status','arguments','warm_s','native_warm_s','pack_s','unpack_s','parity',
      'error','peak_rss_bytes','rss_within_16gib','ANECCompile_FAILED_count','thermal_start','thermal_end',
      'cold_s','native_cold_s','source_sha256','storage_before','storage_after','model_loading_s',
      'static_device_op_counts','compilation_s','compiled_path','conversion_s']}
    for key in ('local_error_conditioned_on_native_inputs','residual_vs_full_haiku_stage',
        'api_overlap_seconds_by_repeat','timing_contract','compute_plan_contract','overlap_contract',
        'apple_managed_internal_writes','temp_environment','rows','masked_rows','compaction'):
      if key in r:row[key]=r[key]
    row.update(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),models=r.get('models',[]))
    rows.append(row)
    w=r.get('warm_s',{});errors={k:round(v['rel_l2_err'],7) for k,v in r.get('parity',{}).items()}
    if '--quiet' not in sys.argv:print(path.parent.name,r['status'],'host_ms',round(1000*w.get('median',0),3),'rel_l2',errors,r.get('error',''))
  result=dict(status='OBSERVED_NOT_ACCEPTED',cycle=4,observations=rows,engineering_acceptance='NOT_ACHIEVED',
      production_adopted=False,actual_ane_utilization='UNMEASURED',native_fallback_count='UNMEASURED',energy='UNMEASURED')
  lookup={Path(row['path']).parent.name:row for row in rows}
  experiments=[row for row in rows if row['warm_s']]
  result['measurement_integrity']=dict(all_attempts_terminal=all(row['status']!='RUNNING' for row in rows),
      five_warm_samples=all(len(row['warm_s']['samples'])==5 for row in experiments),
      process_rss_within_16gib=all(row['rss_within_16gib'] for row in experiments),
      finite_parity=all(math.isfinite(v) for row in experiments for metrics in (row['parity'] or {}).values() for v in metrics.values()),
      final_report_unchanged=hashlib.sha256((ROOT/'docs/ALPHAFOLD2_MACOS_FINAL_REPORT.md').read_bytes()).hexdigest()=='74f7fb1a8b3d5d2f008a6aa70e7d83df43e5c15fbc341878c964719709abbbb9')
  if all(f'parity-c4-{name}-{i}' in lookup for name in ('main-hybrid','reference') for i in (1,2)):
    result['candidate_adoption_gate']=dict(status='FAIL',gates=dict(
      one_layer_matches_fused_gpu=lookup['parity-c4-main-hybrid-1']['warm_s']['median']<=lookup['parity-c4-reference-1']['warm_s']['median'],
      two_layers_match_fused_gpu=lookup['parity-c4-main-hybrid-2']['warm_s']['median']<=lookup['parity-c4-reference-2']['warm_s']['median'],
      full_r3_quality_and_structures_accepted=False,
      meaningful_ane_contribution_on_accepted_path=False),
      scope='Candidate adoption only; does not block independent diagnostics or preservation regressions')
  result['native_compiler_failures']=[dict(path=row['path'],sha256=row['sha256'],count=row['ANECCompile_FAILED_count'])
      for row in experiments if row['ANECCompile_FAILED_count']]
  result['total_ANECCompile_FAILED_occurrences']=sum(row['ANECCompile_FAILED_count'] or 0 for row in rows)
  for backend in ('ne','gpu'):
    name=f'parity-c4-column-subops-v4-cpu_and_{backend}'
    if name in lookup:
      row=lookup[name]
      result.setdefault('column_precision_localization',{})[backend]=dict(
          path=row['path'],sha256=row['sha256'],compiler_failures=row['ANECCompile_FAILED_count'],
          static_device_op_counts=row['static_device_op_counts'],
          local_sigmoid=row['local_error_conditioned_on_native_inputs']['sigmoid_only'],
          residual_vs_full_haiku_stage=row['residual_vs_full_haiku_stage'],
          limitation='Exported 16-residue diagnostic, all 342 keys; static assignment is not utilization. Failure history remains separate.')
  result['max_process_peak_rss_bytes']=max(row['peak_rss_bytes'] for row in experiments)
  result['minimum_observed_free_bytes']={volume:min(row['storage_after'][volume]['free'] for row in experiments)
      for volume in experiments[0]['storage_after']}
  result['failure_history']=[dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),report=json.loads(path.read_text()))
      for path in [ROOT/'.loop/runtime/parity-c4-hwc-initial-gate.json']]
  result['historical_baselines']=dict(original_gpu_r3_warm_s=48.910722,fresh_cycle1_gpu_r3_median_s=51.202227040950675,
      scope='Historical observations, not new Cycle 4 end-to-end measurements')
  result['strategic_guidance']=dict(GOAL_ALIGNMENT='Opt-in architecture-preserving authentic tensor benchmarks serve unchanged ANE parity goal.',
      PROGRESS_TO_ACCEPTANCE='Complete one/two-layer output contracts and controlled GPU ablations test whether stage gains survive end-to-end boundaries.',
      GOAL_DRIFT_CHECK='No adoption, compaction of Extra rows, model change or inference-quality reduction; negative split and tiling results retained.',
      CRITICAL_PATH='Main hybrid still slower than fused GPU; Extra alternatives carry latency or accuracy failures; runtime weights trigger native failures/CPU assignment.',
      COURSE_CORRECTION='Preserve bounded failed routes and source regressions; require evidence of a distinct faster accurate route before full r3 adoption testing.')
  result['resource_contract']='Process peak RSS excludes aggregate Apple services/compiler memory. Cold means first prediction, not cleared system compiler caches. No cleanup performed.'
  result['blocked_or_not_run']=['Candidate adoption blocked by performance and accumulated intermediate error evidence',
      'Candidate full r3, final pLDDT/pTM, aligned structures and crystal-reference acceptance NOT_RUN',
      'Runtime ANE utilization, native fallback counts, energy UNMEASURED',
      'Independent current-cycle reviews not yet available; no overall acceptance claimed']
  roles=[];worker=[]
  for path in sorted((ROOT/'.loop').glob('*cycle-3-review-*-raw-*.json')):
    r=json.loads(path.read_text());roles.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),historical_cycle=3,
        **{k:r.get(k) for k in ('executor','role','use_g1_credits','timestamp','exit_code')}))
  for path in (ROOT/'.loop/.loop_codex_home').glob('*/runner-4/sessions/**/*.jsonl'):
    with path.open() as stream:
      for line in stream:
        event=json.loads(line)
        if event.get('type')=='turn_context':
          worker.append(dict(path=str(path),model=event['payload'].get('model'),timestamp=event.get('timestamp')));break
  result['role_evidence']=dict(current_worker=worker,historical_independent_reviews=roles,current_cycle_reviews='NOT_YET_AVAILABLE',
      authorized_agy_credits=True,actual_agy_spend='UNMEASURED')
  lines=['| Experiment | Warm median ms | Min–max ms | Stdev ms | Haiku relative L2 |',
      '|---|---:|---:|---:|---|']
  for row in experiments:
    w=row['warm_s'];error=', '.join(f'{k}: {v["rel_l2_err"]:.6g}' for k,v in row['parity'].items())
    lines.append(f'| {Path(row["path"]).parent.name.removeprefix("parity-c4-")} | {w["median"]*1000:.3f} | {w["min"]*1000:.3f}–{w["max"]*1000:.3f} | {w["stdev"]*1000:.3f} | {error} |')
  (ROOT/'.loop/runtime/parity-c4-measured-table.md').write_text('\n'.join(lines)+'\n')
  target=ROOT/'.loop/runtime/parity-c4-observations.json';target.write_text(json.dumps(result,indent=2))
  if '--quiet' in sys.argv:print(json.dumps({k:result[k] for k in ('measurement_integrity','candidate_adoption_gate',
      'total_ANECCompile_FAILED_occurrences','max_process_peak_rss_bytes','minimum_observed_free_bytes','role_evidence')},indent=2))

if __name__=='__main__':main()
