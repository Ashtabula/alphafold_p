"""Matched full-model stack measurements and strict r3 promotion decision."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure,PRIOR_BUILD
from scripts.probe_resident_evoformer import stats

def main():
  p=argparse.ArgumentParser();p.add_argument('--prefix',default='parity-c6-r0-');p.add_argument('--output');a=p.parse_args()
  build,_=configure()
  import numpy as np
  from scripts.benchmark_macos_gfp_scale import parity_metrics
  sys.path.insert(0,str(PRIOR_BUILD/'structure-analysis/python'))
  from tmtools import tm_align
  read=lambda p:json.loads(p.read_text())
  reports={p.parent.name[len(a.prefix):]:read(p) for p in build.glob(a.prefix+'*/report.json')}
  reference='production-b' if 'production-b' in reports else 'production-a';r=reports[reference];arr=np.load(build/(a.prefix+reference)/'prediction.npz')
  inter=np.load(build/(a.prefix+reference)/'post-evoformer.npz')
  observations={};gates={};promotion={}
  tolerance=read(ROOT/'.loop/runtime/parity-c6-accuracy-contract.json')
  for n,c in reports.items():
    path=build/(a.prefix+n)
    item={k:c.get(k) for k in ('status','cold_predict_s','warm_mean_plddt','warm_ptm','coreml_prepare_s','jax_compile_s','surgical_stack_load_s','peak_rss_bytes','thermal_state_start','thermal_state_end','fallback_counts','surgical_main','native_ane_compile_failed_occurrences','error')}
    if c.get('status')!='OBSERVED_NOT_ACCEPTED':observations[n]=item;gates[n+'_completed']=False;continue
    b=np.load(path/'prediction.npz');bi=np.load(path/'post-evoformer.npz')
    cold=np.load(path/'cold-prediction.npz')
    item['cold_warm_max_abs_deltas']={k:float(np.max(np.abs(cold[k]-b[k]))) for k in b.files}
    mask=(arr['atom_mask'][:,1]*b['atom_mask'][:,1])>0
    x,y=[np.asarray(v['positions'][mask,1],np.float64) for v in (arr,b)]
    seq=''.join(v for v,keep in zip(r['sequence'],mask) if keep)
    aligned=tm_align(x,y,seq,seq)
    item.update(warm_s=stats([v['predict_s'] for v in c['warm_samples']]),
        matched_settings={k:r[k]==c[k] for k in ('sequence','seed','model','recycles','template_free','msa_sha256','settings')},
        ca_rmsd_aligned_angstrom=float(aligned.rmsd),tm_score=float(aligned.tm_norm_chain1),aligned_residues=int(mask.sum()),
        plddt_max_abs_delta=float(np.max(np.abs(arr['plddt']-b['plddt']))),
        plddt_mean_delta=float(abs(r['warm_mean_plddt']-c['warm_mean_plddt'])),ptm_delta=float(abs(r['warm_ptm']-c['warm_ptm'])),
        intermediate={k:parity_metrics(inter[k],bi[k]) for k in inter.files})
    gates[n+'_completed']=len(c['warm_samples'])==5
    gates[n+'_integrity']=all(item['matched_settings'].values()) and c['native_ane_compile_failed_occurrences']==0 and c['peak_rss_bytes']<16*1024**3 and not c['fallback_counts']
    gates[n+'_accuracy']=all(np.isfinite(b[k]).all() for k in b.files) and item['ca_rmsd_aligned_angstrom']<=tolerance['ca_rmsd_angstrom'] and item['plddt_mean_delta']<=.1 and item['ptm_delta']<=.001 and item['aligned_residues']==238
    if 'surgical_main' in c:gates[n+'_coverage']=not c['surgical_main']['fallbacks'] and c['surgical_main']['executed_layers']==48*(c['recycles']+1)*7
    observations[n]=item
  for n,item in observations.items():
    if '-r3-' in a.prefix:continue
    if not n.endswith('-ne') or 'warm_s' not in item:continue
    ablation=n[:-3]+'-gpu'
    if ablation not in observations:continue
    control=observations[ablation];base=observations[reference]
    speed=item['warm_s'];controls=[v['warm_s'] for k,v in observations.items() if k.startswith('production-')]+[control['warm_s']]
    # Median gains must exceed the combined sample standard deviation; retain
    # every warm sample, including outliers. Report repeated orders separately.
    repeatable=all(v['median']-speed['median']>(speed['stdev']**2+v['stdev']**2)**.5 for v in controls)
    promotion[n]=dict(speed_beats_both_beyond_variability=repeatable,
        beats_cycle5_fastest=speed['median']<12.92031079204753,
        clean_accuracy=all(v for k,v in gates.items() if k.startswith(n+'_')))
  report=dict(status='PASS' if gates and all(gates.values()) else 'FAIL',gates={k:bool(v) for k,v in gates.items()},observations=observations,
      promotion=promotion,promote_r3=any(all(v.values()) for v in promotion.values()),
      scope='r0 measurement and accuracy integrity; promotion separate from overall engineering acceptance',
      engineering_acceptance='NOT_VERIFIED',actual_ane_utilization='UNMEASURED',native_fallback_count='UNMEASURED',energy='UNMEASURED')
  if '-r3-' in a.prefix:
    report['scope']='Genuine four-pass r3 measurement integrity and numerical contract; independent engineering acceptance remains pending'
    report['r3_speed']={}
    for n,item in observations.items():
      if not n.endswith('-ne') or 'warm_s' not in item:continue
      canonical=n.removeprefix('repeat-')
      controls=[v['warm_s'] for k,v in observations.items() if k.startswith('production-') or k==canonical[:-3]+'-gpu']
      speed=item['warm_s']
      report['r3_speed'][n]=dict(beats_historical_gpu=speed['median']<=48.910722,
          beats_fresh_production_and_gpu_ablation_beyond_variability=len(controls)>=2 and all(v['median']-speed['median']>(v['stdev']**2+speed['stdev']**2)**.5 for v in controls))
    if 'repeat-f16-ne' in observations:
      candidate=stats(observations['f16-ne']['warm_s']['samples']+observations['repeat-f16-ne']['warm_s']['samples'])
      controls={k:v['warm_s'] for k,v in observations.items() if k.startswith('production-') or k=='f16-gpu'}
      report['r3_combined_all_samples']=dict(candidate=candidate,controls=controls,protocol='All five original and all five closing warm samples, untrimmed; original series and controls retained separately',
          beats_historical_gpu=candidate['median']<=48.910722,
          beyond_combined_sample_variability={k:v['median']-candidate['median']>(v['stdev']**2+candidate['stdev']**2)**.5 for k,v in controls.items()})
  target=Path(a.output) if a.output else ROOT/('.loop/runtime/parity-c6-r3-observations.json' if '-r3-' in a.prefix else '.loop/runtime/parity-c6-r0-observations.json');target.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
