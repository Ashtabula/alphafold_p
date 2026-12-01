"""Full-model coverage, matched timing and numerical observations; no tolerance fitting."""
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure,PRIOR_BUILD
from scripts.probe_resident_evoformer import stats


def main():
  build,_=configure()
  import numpy as np
  dirs=[build/f'parity-c5-r0-{name}-v2' for name in ('gpu','surgical')]
  r,c=[json.loads((p/'report.json').read_text()) for p in dirs]
  a,b=[np.load(p/'prediction.npz') for p in dirs]
  same={k:r[k]==c[k] for k in ('sequence','seed','model','recycles','template_free','msa_sha256','settings','source_sha256')}
  ca_mask=(a['atom_mask'][:,1]>0)&(b['atom_mask'][:,1]>0)
  x,y=[np.asarray(v['positions'][ca_mask,1],np.float64) for v in (a,b)]
  xc,yc=x-x.mean(0),y-y.mean(0);u,_,vt=np.linalg.svd(xc.T@yc)
  rotation=u@np.diag([1,1,np.linalg.det(u@vt)])@vt
  aligned=np.sqrt(np.mean(np.sum((xc@rotation-yc)**2,axis=1)))
  cold_warm=[]
  for path,arr in zip(dirs,(a,b)):
    cold=np.load(path/'cold-prediction.npz')
    cold_warm.append({k:float(np.max(np.abs(cold[k]-arr[k]))) for k in arr.files})
  observations=dict(matched_settings=same,gpu_warm_s=stats([v['predict_s'] for v in r['warm_samples']]),
      candidate_warm_s=stats([v['predict_s'] for v in c['warm_samples']]),
      gpu_plddt=r['warm_mean_plddt'],candidate_plddt=c['warm_mean_plddt'],gpu_ptm=r['warm_ptm'],candidate_ptm=c['warm_ptm'],
      plddt_max_abs_delta=float(np.max(np.abs(a['plddt']-b['plddt']))),
      ca_rmsd_aligned_angstrom=float(aligned),ca_coverage=dict(aligned=int(ca_mask.sum()),total=len(ca_mask)),
      cold_warm_max_abs_deltas=cold_warm,surgical=c['surgical_main'],
      peak_rss_bytes=dict(gpu=r['peak_rss_bytes'],candidate=c['peak_rss_bytes']),
      cold_s=dict(gpu=r['cold_predict_s'],candidate=c['cold_predict_s']),
      coreml_prepare_s=dict(gpu=r['coreml_prepare_s'],candidate=c['coreml_prepare_s']),
      jax_compile_s=dict(gpu=r['jax_compile_s'],candidate=c['jax_compile_s']),
      thermal=dict(gpu=[r['thermal_state_start'],r['thermal_state_end']],candidate=[c['thermal_state_start'],c['thermal_state_end']]),
      actual_ane_utilization='UNMEASURED',native_fallback_count='UNMEASURED',energy='UNMEASURED')
  initial=json.loads((build/'parity-c5-r0-gpu/report.json').read_text())
  observations['earlier_cycle5_gpu_warm_s']=stats([v['predict_s'] for v in initial['warm_samples']])
  observations['performance_interpretation']='Small paired median gain; earlier-cycle GPU median is faster than candidate. Not a robust r0 speed acceptance or r3 result.'
  try:
    sys.path.insert(0,str(PRIOR_BUILD/'structure-analysis/python'))
    from tmtools import tm_align
    seq=''.join(s for s,keep in zip(r['sequence'],ca_mask) if keep)
    tm=tm_align(x,y,seq,seq)
    observations['tm_score_vs_matched_gpu']=dict(gpu_normalized=tm.tm_norm_chain1,candidate_normalized=tm.tm_norm_chain2)
  except ImportError as exc:observations['tm_score_error']=repr(exc)
  gates=dict(completed=all(v['status']=='OBSERVED_NOT_ACCEPTED' for v in (r,c)),
      matched_settings=all(same.values()),all_288_blocks_surgical=c['surgical_main']['calls']==288,
      zero_python_fallback=not c['surgical_main']['fallbacks'] and not c['fallback_counts'],
      native_compiler_clean=all(v['native_ane_compile_failed_occurrences']==0 for v in (r,c)),
      rss_below_16gib=all(v['peak_rss_bytes']<16*1024**3 for v in (r,c)),
      all_outputs_finite=all(np.isfinite(v[k]).all() for v in (a,b) for k in v.files))
  gates={k:bool(v) for k,v in gates.items()}
  result=dict(status='PASS' if all(gates.values()) else 'FAIL',gates=gates,observations=observations,
      scope='Matched r0 execution and measurement integrity only; no full-model numerical tolerance or r3 acceptance inferred',
      numerical_acceptance='NOT_ESTABLISHED; no threshold selected from candidate result',engineering_acceptance='NOT_VERIFIED',
      reports={str(p/'report.json'):hashlib.sha256((p/'report.json').read_bytes()).hexdigest() for p in dirs})
  (ROOT/'.loop/runtime/parity-c5-r0-observations.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
  return 0 if all(gates.values()) else 1

if __name__=='__main__':raise SystemExit(main())
