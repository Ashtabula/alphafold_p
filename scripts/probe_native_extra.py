"""Isolated one-block matched native Extra routes; no full-model dispatch."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure
from scripts.prepare_native_main import digest

def main():
  p=argparse.ArgumentParser();p.add_argument('--revision',type=int,default=1);p.add_argument('--case',choices=('gfp','active'),required=True);p.add_argument('--route',choices=('ne-serial','ne-overlap','gpu-serial','gpu-overlap','gpu-fused'),required=True);a=p.parse_args()
  build,_=configure();base=build/'native-extra';suffix='' if a.revision==1 else '-v'+str(a.revision);work=base/(a.case+'-'+a.route+suffix);work.mkdir(exist_ok=False)
  bridge=json.loads((base/('build-gate'+suffix+'.json')).read_text());models=json.loads((base/'models/model-gate.json').read_text());source=json.loads((base/('source-gate'+suffix+'.json')).read_text())
  if any(r['status']!='PASS' or not all(r['gates'].values()) for r in (bridge,models,source)):raise ValueError('Stage 2 prerequisite gate failed')
  if digest(Path(bridge['binary']))!=bridge['binary_sha256']:raise ValueError('Isolated bridge changed')
  sys.path.insert(0,str(base/'site'))
  import numpy as np
  from coremltools.libcoremlpython import _NativeExtraChunks
  from scripts.benchmark_macos_gfp_scale import HeartbeatTicker,parity_metrics
  from scripts.native_thermal import thermal_state
  from scripts.validate_native_r3 import stats
  r=dict(status='FAIL',gates={},case=a.case,route=a.route,samples=[],bridge_sha256=bridge['binary_sha256'],
    actual_ane_utilization='UNMEASURED',native_fallback_count='UNMEASURED',energy='UNMEASURED',python_fallbacks=0,
    timing_contract='float32 host entry/exit including native chunk casts/copies, float32 partial accumulation, full mask.T@mask denominator and one original float32 bias join',
    thermal_start=thermal_state(),storage_before={v:shutil.disk_usage(v)._asdict() for v in ('/',str(build))})
  ticker=HeartbeatTicker('model_loading');ticker.start();saved=[os.dup(1),os.dup(2)];streams=[open(work/n,'w+b') for n in ('stdout.log','stderr.log')]
  for fd,s in zip((1,2),streams):os.dup2(s.fileno(),fd)
  def checkpoint():
    temp=work/'report.tmp';temp.write_text(json.dumps(r,indent=2));temp.replace(work/'report.json')
  try:
    if digest(base/(a.case+'.npz'))!=source[a.case]['input_sha256']:raise ValueError('Input changed')
    paths=[];staged=[]
    for item in models['models']:
      path=Path(item['compiled_path'])
      if not all(digest(path/n)==h for n,h in item['compiled_hashes'].items()):raise ValueError('Compiled graph changed')
      weights=base/'models'/(item['stage']+'-weights.npz')
      if digest(weights)!=item['weights_sha256']:raise ValueError('Staged weights changed')
      paths.append(str(path));staged.append(dict(np.load(weights)))
    start=time.perf_counter();runner=_NativeExtraChunks(paths,staged,a.route.startswith('gpu'))
    r['native_model_load_weight_staging_backings_s']=time.perf_counter()-start
    case=np.load(base/(a.case+'.npz'));m,mask,z=[np.ascontiguousarray(case[k],dtype=np.float32) for k in ('msa_act','msa_mask','pair_act')]
    bias=np.load(base/'models/output-bias.npy');before={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in [('m',m),('mask',mask),('z',z)]}
    r.update(rows=len(m),active_rows=int(np.any(mask!=0,axis=1).sum()),chunks=10,chunk_rows=512,compaction=False,skipped_rows=0)
    overlap=a.route.endswith('overlap');fused=a.route.endswith('fused')
    held=None;first=None;deterministic=True;ticker.stage='inference'
    def predict():
      out=runner.predict(m,mask,overlap,fused)
      denom=mask.T@mask+np.float32(1e-3)
      pair=z+(out['opm_partial_sum']+bias)/denom[...,None]
      return out,dict(msa_out=out['msa_out'],pair_out=pair)
    for repeat in range(6):
      thermal=thermal_state();start=time.perf_counter();out,result=predict();elapsed=time.perf_counter()-start
      row=dict(total_s=elapsed,native_wall_s=out['native_wall_s'],backing_matches=out['backing_matches'],trace=out['trace'],thermal_start=thermal,thermal_end=thermal_state(),peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        output_sha256={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in result.items()})
      row['api_overlap_s']=sum(max(0,min(x['end'],y['end'])-max(x['start'],y['start'])) for x in out['trace'] for y in out['trace'] if x['stage']==0 and y['stage']==1)
      r['samples'].append(row)
      if first is None:first={k:v.copy() for k,v in result.items()};held=result
      else:deterministic=deterministic and all(np.array_equal(first[k],v) for k,v in result.items())
      checkpoint()
    ticker.stage='parity';r['parity']={k:parity_metrics(np.asarray(case[k]),v) for k,v in result.items()}
    r['gates']=dict(six_predictions=len(r['samples'])==6,all_rows_retained=r['rows']==5120 and r['skipped_rows']==0,
      backing_matches=all(s['backing_matches']==20 and len(s['trace'])==(10 if fused else 20) for s in r['samples']),
      finite=all(np.all(np.isfinite(v)) for v in result.values()),deterministic=deterministic,
      output_owned_nonaliasing=all(np.array_equal(held[k],first[k]) and not np.shares_memory(held[k],result[k]) for k in held),
      entry_unchanged=all(hashlib.sha256(v.tobytes()).hexdigest()==before[k] for k,v in [('m',m),('mask',mask),('z',z)]))
    # Bounded error control exercises in-flight future draining, then reuse.
    try:runner.predict(m,mask,overlap,fused,2);r['gates']['injected_error_raised']=False
    except RuntimeError:r['gates']['injected_error_raised']=True
    recovered,_=predict();r['gates']['post_error_recovery']=np.array_equal(out['msa_out'],recovered['msa_out']) and np.array_equal(out['opm_partial_sum'],recovered['opm_partial_sum'])
    np.savez(work/'candidate-final.npz',**result)
    r.update(status='OBSERVED_NOT_ACCEPTED',cold_s=r['samples'][0]['total_s'],warm_s=stats([s['total_s'] for s in r['samples'][1:]]))
  except BaseException as exc:
    import traceback
    r.update(status='FAIL',error=repr(exc),traceback=traceback.format_exc());traceback.print_exc()
  finally:
    ticker.stop()
    for fd,old in zip((1,2),saved):os.dup2(old,fd);os.close(old)
    for s in streams:s.close()
    r['ANECCompile_FAILED_count']=sum((work/n).read_bytes().count(b'ANECCompile() FAILED') for n in ('stdout.log','stderr.log'))
    r.update(peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,thermal_end=thermal_state(),storage_after={v:shutil.disk_usage(v)._asdict() for v in ('/',str(build))})
    r['gates'].update(compiler_clean=r['ANECCompile_FAILED_count']==0,rss_within_16gib=r['peak_rss_bytes']<16*1024**3)
    checkpoint();print(work/'report.json')
  return 0 if r['status']=='OBSERVED_NOT_ACCEPTED' and all(r['gates'].values()) else 1
if __name__=='__main__':raise SystemExit(main())
