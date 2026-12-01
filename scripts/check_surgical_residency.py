"""Bounded residency admission only; never full-model numerical acceptance."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
  p=argparse.ArgumentParser();p.add_argument('--layers',type=int,choices=[8,48],required=True)
  p.add_argument('--revision',default='');p.add_argument('--label');p.add_argument('--dynamic',action='store_true');a=p.parse_args()
  build=Path(os.environ['LOOP_BUILD_ROOT']);path=build/(a.label or f'parity-c5-residency-{a.layers}')/'report.json'
  r=json.loads(path.read_text());models=r.get('models',[])
  gates=dict(completed=r['status']=='OBSERVED_NOT_ACCEPTED' and r.get('completed_predictions')==6,
      requested_model_residency=len(models)==(1 if a.dynamic else a.layers) and len({m['compiled_path'] for m in models})==(1 if a.dynamic else a.layers),
      native_compiler_clean=r['ANECCompile_FAILED_count']==0,rss_below_16gib=r['rss_within_16gib'],
      rank_at_most_four=all(m['max_mil_rank']<=4 for m in models),
      all_compute_ops_static_ne=all(op['preferred']=='MLNeuralEngineComputeDevice' or op['op'] in ('const','identity')
          for m in models for op in m.get('compute_plan',[])) and all(m.get('compute_plan') for m in models),
      every_layer_haiku_observed=len(r.get('residency_parity',[]))==a.layers,
      stage_regression_tolerance=all(x['rel_l2_err']<.001 for x in r.get('residency_parity',[])))
  result=dict(status='PASS' if all(gates.values()) else 'FAIL',gates=gates,
      scope='Distinct authentic MLP weight residency admission only; same stage input, not 48 consecutive Evoformer blocks or biological accuracy acceptance',
      dynamic_runtime_weights=a.dynamic,
      numerical_contract='Existing 1e-3 stage regression tolerance; final candidate tolerance remains unestablished',
      noncompute_contract='Untyped const and identity are constant/output aliases without preferred device; every typed ios18 compute operation must be NE assigned',
      source_report=str(path),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
      engineering_acceptance='NOT_VERIFIED')
  out=Path(__file__).resolve().parents[1]/f'.loop/runtime/parity-c5-residency-{a.layers}{a.revision}-gate.json'
  if out.exists():raise ValueError('Do not overwrite historical gate; use a new revision')
  out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
  print('per-layer warm ms range',min(r['warm_per_layer_s'])*1000,max(r['warm_per_layer_s'])*1000)
  print('total conversion/compile/load',*[sum(m[k] for m in models) for k in ('conversion_s','compilation_s','model_loading_s')])
  return 0 if all(gates.values()) else 1

if __name__=='__main__':raise SystemExit(main())
