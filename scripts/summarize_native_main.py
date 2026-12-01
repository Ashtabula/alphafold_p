"""Retain every Rank-1 observation and compare r0 only to archived controls."""
import json
import shutil
import time
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure,PRIOR_BUILD
from scripts.prepare_native_main import ARCHIVE,digest
from scripts.probe_resident_evoformer import stats

def main():
  build,_=configure();rt=ROOT/'.loop/runtime';observations={};failures=[]
  for path in sorted(build.glob('native-main-*/report.json')):
    r=json.loads(path.read_text());name=path.parent.name
    if 'r0-' in name:continue
    item={k:r.get(k) for k in ('status','error','arguments','cold_s','warm_s','native_warm_s','parity','peak_rss_bytes','ANECCompile_FAILED_count','python_fallbacks','thermal_start','thermal_end','thermals','lifetime_nonaliasing','input_unchanged','injected_error_raised','injection_preserves_entry','post_error_recovery','rss_within_16gib','native_load_and_weight_prewrap_s','source_sha256','binary_sha256','storage_before','storage_after')}
    item['report_sha256']=digest(path)
    item['stage_medians_s']={k:v['median'] for k,v in r.get('warm_stage_s',{}).items()}
    item['stage_median_sum_s']=sum(item['stage_medians_s'].values()) if item['stage_medians_s'] else None
    item['models']=[{k:v for k,v in m.items() if k!='compute_plan'} for m in r.get('models',[])]
    if r['status']=='FAIL':failures.append(dict(path=str(path),sha256=digest(path),error=r.get('error')))
    observations[name]=item
  r0={};r0gates={}
  import numpy as np
  sys.path.insert(0,str(PRIOR_BUILD/'structure-analysis/python'))
  from tmtools import tm_align
  refpath=ARCHIVE/'parity-c6-r0-production-a';ref=json.loads((refpath/'report.json').read_text());arrays=np.load(refpath/'prediction.npz')
  for name in ('ne','gpu','ring-ne','ring-gpu'):
    path=build/('native-main-ring-r0-'+name[5:] if name.startswith('ring-') else 'native-main-r0-'+name)
    if not (path/'report.json').exists():continue
    r=json.loads((path/'report.json').read_text())
    item={k:r.get(k) for k in ('status','error','cold_predict_s','warm_samples','warm_mean_plddt','warm_ptm','coreml_prepare_s','jax_compile_s','surgical_stack_load_s','peak_rss_bytes','fallback_counts','surgical_main','native_ane_compile_failed_occurrences','thermal_state_start','thermal_state_end','storage_before','storage_after','settings','msa_sha256')}
    if r.get('status')=='OBSERVED_NOT_ACCEPTED':
      b=np.load(path/'prediction.npz');cold=np.load(path/'cold-prediction.npz')
      mask=(arrays['atom_mask'][:,1]*b['atom_mask'][:,1])>0
      x,y=[np.asarray(v['positions'][mask,1],np.float64) for v in (arrays,b)]
      seq=''.join(c for c,keep in zip(ref['sequence'],mask) if keep);aligned=tm_align(x,y,seq,seq)
      item.update(warm_s=stats([v['predict_s'] for v in r['warm_samples']]),ca_rmsd_angstrom=float(aligned.rmsd),ca_coverage=int(mask.sum()),
        plddt_mean_delta=abs(float(np.mean(b['plddt']))-float(np.mean(arrays['plddt']))),ptm_delta=abs(r['warm_ptm']-ref['warm_ptm']),
        cold_warm_max_deltas={k:float(np.max(np.abs(cold[k]-b[k]))) for k in b.files},
        output_sha256={n:digest(path/n) for n in ('prediction.npz','cold-prediction.npz','unrelaxed.pdb')},
        matched_settings={k:r[k]==ref[k] for k in ('sequence','seed','model','recycles','template_free','msa_sha256','settings')})
      sm=r['surgical_main']
      r0gates.update({name+'_complete':len(r['warm_samples'])==5,
        name+'_integrity':r['native_ane_compile_failed_occurrences']==0 and not r['fallback_counts'] and not sm['fallbacks'] and sm['executed_layers']==288,
        name+'_rss':r['peak_rss_bytes']<16*1024**3,
        name+'_nominal':r['thermal_state_start']==r['thermal_state_end']=='nominal' and all(v['thermal_state']=='nominal' for v in r['warm_samples']),
        name+'_accuracy':item['ca_rmsd_angstrom']<=.03511813 and item['ca_coverage']==238 and item['plddt_mean_delta']<=.1 and item['ptm_delta']<=.001,
        name+'_settings':all(item['matched_settings'].values())})
      # Record observed Apple-managed paths as reported by the runtime.
      item['report_sha256']=digest(path/'report.json')
      item['faster_than_archived_accepted_ane_r0']=item['warm_s']['median']<11.112172
      if name.startswith('ring-'):
        previous=build/('native-main-r0-'+name[5:])/'prediction.npz'
        old=np.load(previous)
        item['matches_pre_ring_candidate_arrays']=all(np.array_equal(b[k],old[k]) for k in b.files)
    else:r0gates[name+'_complete']=False
    r0[name]=item
  if all('warm_s' in r0[n] for n in ('ne','gpu')):
    delta=r0['gpu']['warm_s']['median']-r0['ne']['warm_s']['median']
    r0['comparison']=dict(candidate_ne_gain_vs_archived_ane_r0_s=11.112172-r0['ne']['warm_s']['median'],
      new_exact_gpu_ablation_gain_s=delta,combined_sample_stdev_s=(r0['gpu']['warm_s']['stdev']**2+r0['ne']['warm_s']['stdev']**2)**.5,
      note='One block per candidate; historical accepted ANE r0 comparison is noncontemporaneous. No r3 improvement measured.')
  if all(n in r0 and 'warm_s' in r0[n] for n in ('ring-ne','ring-gpu')):
    r0['ring-comparison']=dict(candidate_ne_gain_vs_archived_ane_r0_s=11.112172-r0['ring-ne']['warm_s']['median'],
      new_exact_gpu_ablation_gain_s=r0['ring-gpu']['warm_s']['median']-r0['ring-ne']['warm_s']['median'],
      combined_sample_stdev_s=(r0['ring-ne']['warm_s']['stdev']**2+r0['ring-gpu']['warm_s']['stdev']**2)**.5,
      note='One block each; no new r3 evidence or causal full-model gain established')
  report=dict(status='OBSERVED_NOT_ACCEPTED',micro=observations,retained_failed_attempts=failures,
    retained_failed_builds=[str(p) for p in (build/'native-main').glob('history-*/build-gate.json')],r0=r0,r0_gates=r0gates,
    archived_gpu_reference=dict(path=str(refpath),report_sha256=digest(refpath/'report.json'),arrays_sha256=digest(refpath/'prediction.npz'),
      array_mean_plddt=float(np.mean(arrays['plddt'])),report_mean_plddt=ref['warm_mean_plddt']),
    accepted_r3_reference_s=46.467757,new_r3_incremental_benefit='NOT_MEASURED',
    full_cli_amber='NOT_RUN for this new candidate',remote_fresh_source_regression='PENDING_SOURCE_PUBLICATION',
    actual_ane_utilization='UNMEASURED',native_fallback_count='UNMEASURED',energy='UNMEASURED',
    engineering_acceptance='PENDING_INDEPENDENT_REVIEW')
  out=rt/'further-c1-observations.json'
  if out.exists():shutil.copy2(out,rt/('further-c1-observations-history-'+str(time.time_ns())+'.json'))
  out.write_text(json.dumps(report,indent=2))
  gate=dict(status='PASS' if r0gates and all(r0gates.values()) else 'FAIL',gates=r0gates,
    scope='New native candidate r0 numerical/integrity observation only; no r3 or overall acceptance',observations_sha256=digest(out))
  (rt/'further-c1-r0-result-gate.json').write_text(json.dumps(gate,indent=2))
  print(json.dumps(dict(r0={n:{k:v for k,v in item.items() if k!='surgical_main'} for n,item in r0.items()},r0_gates=r0gates,failed_attempts=failures),indent=2))
if __name__=='__main__':main()
