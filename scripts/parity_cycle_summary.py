"""Summarize measured baseline evidence without claiming ANE acceptance."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys

from parity_environment import configure, ROOT, PRIOR, PRIOR_BUILD

def sha(path):
  with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def save(path,value):
  path.write_text(json.dumps(value,indent=2))

def main():
  build,site=configure()
  import numpy as np
  p=argparse.ArgumentParser()
  p.add_argument('--source-request',action='store_true')
  args=p.parse_args()
  files=['scripts/benchmark_real_gfp.py','scripts/run_macos_validation.py',
         'scripts/parity_environment.py','scripts/parity_inventory.py',
         'scripts/parity_runtime_profile.py','scripts/parity_cycle_summary.py',
         'scripts/parity_validate.py','docs/ANE_GPU_PARITY_CYCLE1.md']
  if args.source_request:
    save(ROOT/'.loop/runtime/parity-source-request.json',dict(version=1,
      branch='experiment/ane-gpu-parity-c1-profile-20261201',
      message='Measure matched GFP GPU baseline and native dispatch boundaries',
      files={f:sha(ROOT/f) for f in files}))
    return 0
  directory=build/'parity-c1-gpu-compact-r3-v2'
  current=json.loads((directory/'report.json').read_text())
  historical=json.loads((PRIOR_BUILD/'cycle4-compact-r3/report.json').read_text())
  a=np.load(PRIOR_BUILD/'cycle4-compact-r3/prediction.npz')
  b=np.load(directory/'prediction.npz')
  ca_a,ca_b=[x['positions'][:,1].astype(float) for x in (a,b)]
  x,y=ca_a-ca_a.mean(0),ca_b-ca_b.mean(0)
  u,_,vt=np.linalg.svd(x.T@y)
  rot=u@np.diag([1,1,np.linalg.det(u@vt)])@vt
  comparison=dict(same_settings={key:historical[key]==current[key] for key in
    ('sequence','seed','model','recycles','template_free','msa_sha256','settings')},
    arrays_exactly_equal={key:bool(np.array_equal(a[key],b[key])) for key in a.files},
    max_abs_difference={key:float(np.max(np.abs(a[key]-b[key]))) for key in a.files},
    aligned_ca_rmsd_angstrom=float(np.sqrt(np.mean(np.sum((x@rot-y)**2,axis=-1)))),
    historical_warm_s=historical['warm_predict_s'],
    historical_baseline_only=True)
  samples=[x['predict_s'] for x in current['warm_samples']]
  api=current['separate_runtime_profile']['api_by_model']
  for label,item in api.items():
    calls=[x for x in current['separate_runtime_profile']['api_calls'] if x['model']==label]
    native=[x['native_predict_ns'] for x in calls]
    item['native_predict_s']=sum(native)/1e9 if all(v is not None for v in native) else None
    item['python_binding_overhead_s']=(item['seconds']-item['native_predict_s']) if item['native_predict_s'] is not None else None
  gates=dict(completed_observation=current['status']=='OBSERVED_NOT_ACCEPTED',
      matched_reference_settings=all(comparison['same_settings'].values()),
      authentic_rows=current['msa_raw_rows']==353 and current['msa_unique_rows']==341,
      three_completed_warm_samples=len(samples)==3,
      output_finite=all(bool(np.isfinite(b[k]).all()) for k in b.files),
      zero_python_fallback=not current['fallback_counts'],
      no_observed_native_compile_failure_strings=current['native_ane_compile_failed_occurrences']==0,
      rss_within_owner_16gib=current['peak_rss_bytes']<=16*1024**3,
      profiler_did_not_change_outputs=all(v==0 for v in current['profile_prediction_max_abs_delta'].values()))
  result=dict(status='PASS' if all(gates.values()) else 'FAIL',gates=gates,
    engineering_acceptance='NOT_VERIFIED',scope='GPU reference measurement integrity only; ANE candidate NOT_RUN',
    comparison=comparison,warm_s=dict(samples=samples,median=statistics.median(samples),
      minimum=min(samples),maximum=max(samples),mean=statistics.mean(samples),stdev=statistics.stdev(samples)),
    profile=api,blocks=current['separate_runtime_profile']['blocks'],
    coreml_prepare_s=current['coreml_prepare_s'],jax_compile_s=current['jax_compile_s'],
    cold_predict_s=current['cold_predict_s'],peak_rss_bytes=current['peak_rss_bytes'],
    thermal_start=current['thermal_state_start'],thermal_end=current['thermal_state_end'],
    fallback_counts=current['fallback_counts'],native_fallback_count='UNMEASURED',
    native_compile_failure_strings=current['native_ane_compile_failed_occurrences'],
    runtime_ane_utilization='UNMEASURED; Instruments/xctrace command family not granted in current Host routing',
    sources=dict(apple_timing_api='https://apple.github.io/coremltools/source/coremltools.models.html',
      apple_instruments='https://developer.apple.com/documentation/coreai/analyzing-model-runtime-performance-with-instruments'),
    bindings=[dict(path=str(path),sha256=sha(path)) for path in site.glob('coremltools/libcoremlpython*.so')],
    retained_final_report=dict(path=str(ROOT/'docs/ALPHAFOLD2_MACOS_FINAL_REPORT.md'),
      sha256=sha(ROOT/'docs/ALPHAFOLD2_MACOS_FINAL_REPORT.md')),
    benchmark_report=dict(path=str(directory/'report.json'),sha256=sha(directory/'report.json')),
    remaining_acceptance=['Meaningful ANE execution evidence and matching r3 performance/quality',
      'Independent Technical and Strategic acceptance','Final accepted-path crystal comparison and CLI relaxation',
      'Remote exact source readback and fresh source regression'],
    failure_history=[dict(stage='initial_admission',exit=1,path=str(ROOT/'.loop/runtime/parity-input-admission.json')),
      dict(stage='first_benchmark_import',exit=1,error="ModuleNotFoundError: No module named 'distutils'",
           dispatch=str(ROOT/'.loop/runtime/gate-evidence/7cf7ffb4e1971ae0/1/dispatch-e6a3a500992079d04dccc25dd6ad9b895c0d67cbf2b27a9e1f7b129d0b71daaa.json'),
           repair='Process retained setuptools site metadata; fresh import admission v2 passed')])
  result['chemical_table_sha256']=sha(ROOT/'alphafold/common/stereo_chemical_props.txt')
  result['invocation_evidence']=[]
  for session in (ROOT/'.loop/.loop_codex_home').glob('*/runner-1/sessions/*/*/*/*.jsonl'):
    for line in session.open():
      row=json.loads(line)
      if row.get('type')=='turn_context':
        payload=row['payload']
        result['invocation_evidence'].append(dict(path=str(session),
          model=payload.get('model'),timestamp=row.get('timestamp')))
        break
  request=json.loads((ROOT/'.loop/request.json').read_text())
  result['requested_role_executors']=request['role_executors']
  result['authorized_agy_credits']=request['agy_credits']
  result['reviewer_invocation_evidence']='NOT_YET_AVAILABLE; configuration is not proof of review launch or spend'
  save(ROOT/'.loop/runtime/parity-c1-baseline-measurement.json',result)
  print(json.dumps(result,indent=2))
  return 0 if all(gates.values()) else 1

if __name__=='__main__': raise SystemExit(main())
