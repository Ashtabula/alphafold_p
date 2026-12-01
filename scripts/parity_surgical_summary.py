"""Read retained Cycle 5 measurements without converting observations to acceptance."""
import hashlib
import json
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];RT=ROOT/'.loop/runtime'


def main():
  build=Path(os.environ['LOOP_BUILD_ROOT']);rows=[];reports={}
  sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
  for p in sorted(build.glob('parity-c5-*/report.json')):
    r=json.loads(p.read_text());reports[p.parent.name]=r
    if 'warm_s' not in r:
      print(p.parent.name,r.get('status'),r.get('error'));continue
    row=dict(label=p.parent.name,report=str(p),sha256=sha(p),status=r['status'],
        cold_s=r.get('cold_s'),warm_s=r['warm_s'],parity=r.get('parity'),
        compiler_failures=r['ANECCompile_FAILED_count'],rss=r['peak_rss_bytes'],
        thermal_start=r['thermal_start'],thermal_end=r['thermal_end'])
    if r.get('warm_per_layer_s') and r['arguments']['mode']=='residency':
      import statistics
      n=r['arguments']['layers'];samples=r['warm_per_layer_s']
      row['warm_by_layer']=[dict(layer=i,median=statistics.median(samples[i::n]),min=min(samples[i::n]),
          max=max(samples[i::n]),stdev=statistics.stdev(samples[i::n])) for i in range(n)]
    if r.get('predict_calls') and r['arguments'].get('mode')=='pipeline':
      trace=r['predict_calls'];row['total_api_overlap_s']=sum(max(0,min(x['end'],y['end'])-max(x['start'],y['start']))
          for x in trace if x['stage']=='msa' for y in trace if y['stage']=='opm_partial')
      row['overlap_contract']='API interval overlap only; device utilization UNMEASURED'
    rows.append(row)
    errors={k:round(v['rel_l2_err'],7) for k,v in (r.get('parity') or {}).items()}
    print(f"{p.parent.name}: {r['warm_s']['median']*1000:.3f} ms, errors={errors}, compiler_fail={r['ANECCompile_FAILED_count']}, RSS={r['peak_rss_bytes']/1e9:.3f}GB")
  table=['| Probe | Cold ms | Warm median / min / max / stdev ms | Haiku relative L2 | Compiler failures | RSS GB |',
         '|---|---:|---|---|---:|---:|']
  for row in rows:
    w=row['warm_s'];table.append(f"| {row['label']} | {row['cold_s']*1000:.3f} | "+
        ' / '.join(f'{w[k]*1000:.3f}' for k in ('median','min','max','stdev'))+
        f" | {row['parity']} | {row['compiler_failures']} | {row['rss']/1e9:.3f} |")
  (RT/'parity-c5-measured-table.md').write_text('\n'.join(table)+'\n')
  comparisons=[]
  for layers in (1,2):
    reference=reports.get(f'parity-c5-reference-{layers}')
    for mode in ('main3','main4'):
      for dtype in ('f32','f16'):
        stem=f'parity-c5-{mode}-{layers}-{dtype}'
        hybrid=reports.get(stem+'-hybrid');gpu=reports.get(stem+'-gpu')
        if not all(x and 'warm_s' in x for x in (hybrid,gpu,reference)):continue
        comparisons.append(dict(label=stem,hybrid_s=hybrid['warm_s']['median'],
            gpu_ablation_s=gpu['warm_s']['median'],fused_reference_s=reference['warm_s']['median'],
            beats_fused=hybrid['warm_s']['median']<reference['warm_s']['median'],
            beats_ablation=hybrid['warm_s']['median']<gpu['warm_s']['median']))
    dynamic=reports.get(f'parity-c5-dynamic-main3-{layers}')
    ablation=reports.get(f'parity-c5-main3-{layers}-f32-gpu')
    if dynamic and reference and ablation:
      comparisons.append(dict(label=f'parity-c5-dynamic-main3-{layers}',hybrid_s=dynamic['warm_s']['median'],
          gpu_ablation_s=ablation['warm_s']['median'],fused_reference_s=reference['warm_s']['median'],
          beats_fused=dynamic['warm_s']['median']<reference['warm_s']['median'],
          beats_ablation=dynamic['warm_s']['median']<ablation['warm_s']['median']))
  report=dict(status='OBSERVED_NOT_ACCEPTED',rows=rows,comparisons=comparisons,
      strategic_guidance=dict(
          GOAL_ALIGNMENT='Architecture-preserving MLP offloads only; production GPU, authentic rows, recycles and final report preserved',
          PROGRESS_TO_ACCEPTANCE='Matched fused and split GPU timing, clean compiler/device assignment, 48-weight scaling and real full-model gate remain distinct',
          GOAL_DRIFT_CHECK='Bounded requested experiments; no attention/sigmoid ANE repetition or losing r3 campaign',
          CRITICAL_PATH='Native boundary cost and sustained 48-layer scaling, then full-model accuracy and end-to-end speed',
          COURSE_CORRECTION='Repair measured bridge dtype and diagnostic retention problems without changing model or acceptance'),
      all_raw_reports={str(p):sha(p) for p in sorted(build.glob('parity-c5-*/report.json'))},
      final_report_unchanged=sha(ROOT/'docs/ALPHAFOLD2_MACOS_FINAL_REPORT.md')=='74f7fb1a8b3d5d2f008a6aa70e7d83df43e5c15fbc341878c964719709abbbb9',
      failure_history=[str(p) for p in sorted(RT.glob('parity-c5-*-gate.json')) if json.loads(p.read_text()).get('status')=='FAIL'],
      interrupted_attempt= json.loads((RT/'parity-c5-residency-interrupt.json').read_text()) if (RT/'parity-c5-residency-interrupt.json').exists() else None,
      actual_ane_utilization='UNMEASURED',native_fallback_count='UNMEASURED',energy='UNMEASURED',
      engineering_acceptance='NOT_VERIFIED',production_adopted=False)
  request_path=ROOT/'.loop/request.json'
  if request_path.exists():
    request=json.loads(request_path.read_text());report['requested_role_executors']=request.get('role_executors')
    report['authorized_agy_credits']=request.get('agy_credits')
  report['worker_invocation']=[]
  for p in (ROOT/'.loop/.loop_codex_home').glob('*/runner-5/sessions/*/*/*/*.jsonl'):
    for line in p.open():
      record=json.loads(line)
      if record.get('type')=='turn_context':
        report['worker_invocation'].append(dict(path=str(p),model=record['payload'].get('model'),timestamp=record.get('timestamp')));break
  report['historical_reviewer_invocations']=[]
  for p in (ROOT/'.loop').glob('.*cycle-4-review-*-raw-*.json'):
    record=json.loads(p.read_text())
    report['historical_reviewer_invocations'].append(dict(path=str(p),sha256=sha(p),
        fields={k:v for k,v in record.items() if any(s in k for s in ('executor','model','credit','backend','role')) and len(str(v))<2000}))
  report['current_cycle_review']='NOT_YET_AVAILABLE; independent Controller reviewers remain read-only. Actual AGY spend UNMEASURED.'
  (RT/'parity-c5-observations.json').write_text(json.dumps(report,indent=2))
  print(json.dumps(comparisons,indent=2))

if __name__=='__main__':main()
