"""Cycle 2 read-only identity admission and ABBA r3 observation analysis."""
import argparse
import json
from pathlib import Path
import shutil
import statistics
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure,PRIOR_BUILD
from scripts.prepare_native_main import ARCHIVE,digest
LABELS=['native-main-ring-r3-'+v for v in ('ne-a','gpu-a','gpu-b','ne-b')]
RT=ROOT/'.loop/runtime'

def save(name,value):
  path=RT/name
  if path.exists():raise FileExistsError(path)
  path.write_text(json.dumps(value,indent=2));print(path)

def prepare(build):
  c1=json.loads((RT/'cycle-1-engineering-report.json').read_text())
  candidate=build/'native-main/ring-candidate.json';c=json.loads(candidate.read_text())
  g={};e={}
  for filename in ('further-c1-ring-r0-admission.json','further-c1-ring-wrap-gate.json','further-c1-r0-result-gate.json','further-c1-native-final-gate.json'):
    p=RT/filename;r=json.loads(p.read_text());g[filename]=r['status']=='PASS' and bool(r['gates']) and all(r['gates'].values());e[str(p)]=digest(p)
  binary=build/'native-main/site/coremltools/libcoremlpython.so'
  g['bridge_exact']=digest(binary)==c['binary_sha256']==c1['native_identity']=='e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b'
  g['candidate_exact']=digest(candidate)==c1['artifacts']['candidate_sha256']
  admission=json.loads((RT/'further-c1-r0-admission.json').read_text())
  g['compiled_models_unchanged']=all(digest(Path(p)/n)==h for p,files in admission['compiled_artifact_hashes'].items() for n,h in files.items())
  g['scientific_source_unchanged']=all(digest(ROOT/n)==h for n,h in c1['source_selected_hashes'].items() if n!='scripts/benchmark_real_gfp.py')
  g['msa_exact']=digest(build/'gfp_inputs/uniref.a3m')=='880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94'
  g['weights_exact']=digest(build/'gfp_inputs/params/params_model_3_ptm.npz')=='b53a724294cdd46a45d530b306bced8e429ffee74a4f9a2a897551b30966c415'
  ref=ARCHIVE/'parity-c6-r3-production-a';r=json.loads((ref/'report.json').read_text())
  g['archived_reference_completed']=r['status']=='OBSERVED_NOT_ACCEPTED' and r['recycles']==3 and r['seed']==42 and r['model']=='model_3_ptm' and len(r['sequence'])==238
  g['fresh_output_labels']=all(not (build/label).exists() for label in LABELS)
  for p in (binary,candidate,ref/'report.json',ref/'prediction.npz',ref/'cold-prediction.npz'):
    e[str(p)]=digest(p)
  save('further-c2-r3-admission.json',dict(status='PASS' if all(g.values()) else 'FAIL',gates=g,
    evidence_sha256=e,compiled_artifact_hashes=admission['compiled_artifact_hashes'],reference=str(ref),
    scope='Authorizes only prescribed new Rank 1 candidate ABBA r3; historical r0 evidence reused without rerun',
    sample_contract='Four serial isolated processes ABBA; each one cold and five warm; no profile inference',
    source_sha256={n:digest(ROOT/n) for n in ('scripts/benchmark_real_gfp.py','scripts/validate_native_r3.py')},
    storage={p:shutil.disk_usage(p)._asdict() for p in ('/',str(build))}))
  return 0 if all(g.values()) else 1

def stats(v):
  import numpy as np
  return dict(samples=v,n=len(v),median=float(np.median(v)),iqr=float(np.percentile(v,75)-np.percentile(v,25)),
    min=min(v),max=max(v),mean=statistics.mean(v),stdev=statistics.stdev(v) if len(v)>1 else 0)

def analyze(build):
  import numpy as np
  from scipy.stats import mannwhitneyu
  sys.path.insert(0,str(PRIOR_BUILD/'structure-analysis/python'))
  from tmtools import tm_align
  admission=json.loads((RT/'further-c2-r3-admission.json').read_text());ref=Path(admission['reference'])
  rr=json.loads((ref/'report.json').read_text());a=np.load(ref/'prediction.npz');g={};blocks={}
  g['retained_reference_hashes_unchanged']=all(digest(Path(p))==h for p,h in admission['evidence_sha256'].items())
  g['compiled_models_unchanged']=all(digest(Path(p)/n)==h for p,files in admission['compiled_artifact_hashes'].items() for n,h in files.items())
  for label in LABELS:
    path=build/label;r=json.loads((path/'report.json').read_text());sm=r.get('surgical_main',{});samples=r.get('sample_observations',[])
    accuracies=[]
    for s in samples:
      b=np.load(s['arrays_path']);mask=(a['atom_mask'][:,1]*b['atom_mask'][:,1])>0
      seq=''.join(c for c,keep in zip(rr['sequence'],mask) if keep)
      al=tm_align(np.asarray(a['positions'][mask,1],np.float64),np.asarray(b['positions'][mask,1],np.float64),seq,seq)
      accuracies.append(dict(sample=s['index'],ca_coverage=int(mask.sum()),ca_rmsd_angstrom=float(al.rmsd),
        mean_plddt_delta=abs(float(np.mean(a['plddt']))-float(np.mean(b['plddt']))),ptm_delta=abs(float(b['ptm'])-rr['warm_ptm'])))
      s['native_wall_sum_s']=sum(p['native_wall_s'] for p in s['native_passes'])
      s['non_main_residual_s']=s['predict_s']-s['native_wall_sum_s']
      for p in s['native_passes']:p['stage_sums_s']={n:sum(p['stage_s'][i::3]) for i,n in enumerate(('row_col','msa','opm_pair'))}
    first=np.load(samples[0]['arrays_path']) if samples else None
    deterministic=bool(samples) and all(all(np.array_equal(first[k],np.load(s['arrays_path'])[k]) for k in first.files) for s in samples)
    g[label+'_complete']=r['status']=='OBSERVED_NOT_ACCEPTED' and len(samples)==6 and len(r['warm_samples'])==5
    g[label+'_accuracy']=len(accuracies)==6 and all(v['ca_coverage']==238 and v['ca_rmsd_angstrom']<=.03511813 and v['mean_plddt_delta']<=.1 and v['ptm_delta']<=.001 for v in accuracies)
    g[label+'_determinism']=deterministic
    g[label+'_integrity']=r['native_ane_compile_failed_occurrences']==0 and not r['fallback_counts'] and not sm.get('fallbacks') and sm.get('executed_layers')==1152 and len(samples)==6 and all(len(s['native_passes'])==4 and all(p['backing_matches']==144 and len(p['stage_s'])==144 for p in s['native_passes']) for s in samples)
    g[label+'_rss']=r['peak_rss_bytes']<16*1024**3
    g[label+'_settings']=all(r[k]==rr[k] for k in ('sequence','seed','model','recycles','template_free','msa_sha256','settings')) and r['compact_main_msa_opt_in'] and r['masks']['extra_msa_mask']['shape'][-2]==5120
    blocks[label]=dict(warm=stats([v['predict_s'] for v in r['warm_samples']]),accuracy=accuracies,deterministic=deterministic,
      samples=samples,report_sha256=digest(path/'report.json'),**{k:r.get(k) for k in ('cold_predict_s','coreml_prepare_s','coreml_compile_stats','surgical_stack_load_s','jax_compile_s','peak_rss_bytes','native_ane_compile_failed_occurrences','fallback_counts','thermal_state_start','thermal_state_end','storage_before','storage_after','compute_plans')})
  pools={device:stats([s['predict_s'] for label,b in blocks.items() if ('-'+device+'-') in label for s in b['samples'] if s['temperature']=='warm']) for device in ('ne','gpu')}
  ne,gpu=pools['ne'],pools['gpu'];u=mannwhitneyu(ne['samples'],gpu['samples'],alternative='two-sided')
  gap=gpu['median']-ne['median'];historical=46.467757-ne['median']
  drift={d:abs(blocks['native-main-ring-r3-'+d+'-a']['warm']['median']-blocks['native-main-ring-r3-'+d+'-b']['warm']['median']) for d in ('ne','gpu')}
  # No statistical significance threshold: repeatability is assessed conservatively
  # from complete block separation and measured drift relative to the observed gap.
  performance=dict(all_ne_blocks_faster_than_archived=all(b['warm']['median']<46.467757 for label,b in blocks.items() if '-ne-' in label),
    ne_block_medians_below_both_gpu_blocks=max(blocks['native-main-ring-r3-ne-'+s]['warm']['median'] for s in ('a','b'))<min(blocks['native-main-ring-r3-gpu-'+s]['warm']['median'] for s in ('a','b')),
    block_drift_below_observed_gap=max(drift.values())<gap)
  thermal_nominal=all(b['thermal_state_start']==b['thermal_state_end']=='nominal' and all(s['thermal_start']==s['thermal_end']=='nominal' for s in b['samples']) for b in blocks.values())
  g.update(performance)
  report=dict(status='PASS' if all(g.values()) else 'FAIL',gates=g,blocks=blocks,pooled=pools,
    comparison=dict(ne_gain_vs_matched_gpu_s=gap,ne_gain_vs_archived_ane_s=historical,ne_gain_vs_archived_ane_percent=100*historical/46.467757,
      archived_ane=dict(median_s=46.467757,stdev_s=1.578766,n=20,blocks=4,comparison='NONCONTEMPORANEOUS'),
      combined_stdev_s=(ne['stdev']**2+gpu['stdev']**2)**.5,block_median_drift_s=drift,all_observed_thermals_nominal=thermal_nominal,
      mann_whitney_u=dict(statistic=float(u.statistic),p_two_sided=float(u.pvalue),interpretation='DESCRIPTIVE: samples nested in two blocks per route; not independent causal proof')),
    stage2='AUTHORIZED_BY_STAGE1_EVIDENCE' if all(g.values()) else 'NOT_RUN: Stage 1 decision gate failed',
    actual_ane_utilization='UNMEASURED',native_fallback_count='UNMEASURED',energy='UNMEASURED',engineering_acceptance='NOT_ESTABLISHED')
  save('further-c2-r3-observations.json',report)
  print(json.dumps(dict(status=report['status'],gates=g,pooled=pools,comparison=report['comparison']),indent=2))
  return 0 if all(g.values()) else 1

if __name__=='__main__':
  p=argparse.ArgumentParser();p.add_argument('mode',choices=('prepare','analyze'));args=p.parse_args();build,_=configure()
  raise SystemExit(prepare(build) if args.mode=='prepare' else analyze(build))
