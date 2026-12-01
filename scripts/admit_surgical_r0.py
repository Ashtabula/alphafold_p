"""Admit one bounded r0 experiment, never final biological acceptance."""
import hashlib
import json
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];RT=ROOT/'.loop/runtime'


def main():
  build=Path(os.environ['LOOP_BUILD_ROOT']);read=lambda p:json.loads(p.read_text())
  passed=lambda r:r['status']=='PASS' and all(r['gates'].values())
  residency=read(RT/'parity-c5-residency-48-dynamic-gate.json')
  tests=read(RT/'parity-c5-surgical-native-v3-gate.json');gates=dict(
      native_haiku_tests=passed(tests),shared_48_weight_residency=passed(residency))
  reports={}
  for layers in (1,2):
    candidate=read(build/f'parity-c5-dynamic-main3-{layers}/report.json')
    fused=read(build/f'parity-c5-reference-{layers}/report.json')
    ablation=read(build/f'parity-c5-main3-{layers}-f32-gpu/report.json')
    reports[str(layers)]=dict(candidate=candidate['warm_s'],fused=fused['warm_s'],ablation=ablation['warm_s'],parity=candidate['parity'])
    gates.update({f'layer{layers}_completed':candidate['status']=='OBSERVED_NOT_ACCEPTED' and candidate['completed_predictions']==6,
      f'layer{layers}_beats_fused':candidate['warm_s']['median']<fused['warm_s']['median'],
      f'layer{layers}_beats_exact_gpu_ablation':candidate['warm_s']['median']<ablation['warm_s']['median'],
      f'layer{layers}_native_clean':candidate['ANECCompile_FAILED_count']==0,
      f'layer{layers}_rss_below_16gib':candidate['rss_within_16gib'],
      f'layer{layers}_stage_regression_tolerance':all(v['rel_l2_err']<.001 for v in candidate['parity'].values()),
      f'layer{layers}_ne_compute_assignment':all(op['preferred']=='MLNeuralEngineComputeDevice' or op['op'] in ('const','identity')
        for model in candidate['models'] if model['stage']=='msa' for op in model['compute_plan']),
      f'layer{layers}_no_ane_sigmoid':all('sigmoid' not in op['op'] for model in candidate['models'] if model['stage']=='msa' for op in model['compute_plan'])})
  extra=[read(build/f'parity-c5-{mode}-{dtype}-{unit}/report.json') for mode in ('extra','pipeline') for dtype in ('f16','f32') for unit in ('ne','gpu')]
  gates['requested_extra_boundary_experiments_completed']=all(r['status']=='OBSERVED_NOT_ACCEPTED' and r['completed_predictions']==6 and r['rows']==5120 and not r['compaction'] for r in extra)
  source_reports=[build/f'parity-c5-dynamic-main3-{i}/report.json' for i in (1,2)]+[Path(residency['source_report'])]
  report=dict(status='PASS' if all(gates.values()) else 'FAIL',gates=gates,comparisons=reports,
      scope='One opt-in serial r0 Main-MLP-only experiment vs matched GPU; Extra stays production GPU; no r3 or default adoption authorized by this gate',
      numerical_contract='Unchanged existing 1e-3 subgraph regression tolerance only. Full-model biological numerical tolerance and final engineering acceptance remain pending',
      source_report_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_reports},
      engineering_acceptance='NOT_VERIFIED')
  out=RT/'parity-c5-r0-admission.json';out.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
  return 0 if all(gates.values()) else 1

if __name__=='__main__':raise SystemExit(main())
