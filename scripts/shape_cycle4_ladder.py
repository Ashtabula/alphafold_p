"""Serial authentic-scale full-stage hardware ladder, not biological inference."""
import argparse, gc, hashlib, json, os, resource, shutil, sys, threading, time, traceback
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure
from scripts.prepare_native_main import ARCHIVE,digest

def main():
  p=argparse.ArgumentParser();p.add_argument('--residues',type=int,required=True);p.add_argument('--rows',type=int,required=True);a=p.parse_args()
  build,_=configure()
  from alphafold.model.macos_coreml_stack_builder import enable_native_fp16_bridge,build_stack,folded_weights
  enable_native_fp16_bridge(build,native_main=True)
  import numpy as np, coremltools as ct, psutil
  from alphafold.model import data,macos_coreml as cm,macos_coreml_msa as mm
  from alphafold.model.macos_coreml_shapes import allocation_estimate,admit
  from alphafold.model.macos_coreml_resources import live_memory,CoreMLResourceError
  from scripts.native_thermal import thermal_state
  from scripts.benchmark_macos_gfp_scale import HeartbeatTicker
  k,n=a.rows,a.residues;work=build/f'shape-c4-ladder-k{k}-n{n}';work.mkdir(exist_ok=False)
  def live():return dict(memory=live_memory(),rss_bytes=psutil.Process().memory_info().rss,thermal_state=thermal_state(),storage={s:shutil.disk_usage(s)._asdict() for s in ('/','/Volumes/WD')})
  report=dict(status='RUNNING',shape=[k,n,256,128,2],gates={},biological_benchmark=False,
      activation_source='Authenticated GFP entry, tiled/sliced in residue/MSA axes, full source masks preserved',
      actual_ane_utilization='UNMEASURED',native_internal_fallback='UNMEASURED',energy='UNMEASURED',
      engineering_acceptance='NOT_VERIFIED',before=live(),stages=[],apple_managed_paths='Internal Core ML paths not fully exposed; explicit products and scratch task-local')
  def save():
    q=work/'report.tmp';q.write_text(json.dumps(report,indent=2));q.replace(work/'report.json')
  def metric(x,y):
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):return None
    return float(np.linalg.norm(x.astype(np.float64)-y)/max(np.linalg.norm(y.astype(np.float64)),1e-12))
  def stats(v):
    ok=np.isfinite(v);safe=v[ok].astype(np.float64)
    return dict(nonfinite=int(v.size-ok.sum()),max_abs=float(np.max(np.abs(safe))) if safe.size else None)
  logs=[open(work/s,'wb') for s in ('stdout.log','stderr.log')];sys.stdout.flush();sys.stderr.flush();saved=[os.dup(1),os.dup(2)]
  for fd,f in zip((1,2),logs):os.dup2(f.fileno(),fd)
  ticker=HeartbeatTicker('preparing');ticker.start();stop=threading.Event();peak=[psutil.Process().memory_info().rss]
  def sample():
    while not stop.wait(.05):peak[0]=max(peak[0],psutil.Process().memory_info().rss)
  thread=threading.Thread(target=sample,daemon=True);thread.start();stack=None
  try:
    report['bridge_sha256']=digest(build/'native-main/site/coremltools/libcoremlpython.so')
    assert report['bridge_sha256']=='e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b'
    assert digest(build/'gfp_inputs/params/params_model_3_ptm.npz')=='b53a724294cdd46a45d530b306bced8e429ffee74a4f9a2a897551b30966c415'
    prefix='alphafold/alphafold_iteration/evoformer/evoformer_iteration'
    params=data.get_model_haiku_params('model_3_ptm',str(build/'gfp_inputs'));weights=[]
    for i in range(2):
      lp=cm._slice_layer_params(params,prefix,i);lp={name:{key:np.array(value,copy=True) for key,value in values.items()} for name,values in lp.items()}
      mw=mm.flat_weights(lp,prefix);mw['op_ow']=mw.pop('op_o_w');mw['op_ob']=mw.pop('op_o_b');weights.append((mw,cm.extract_pair_stack_weights(lp,prefix)))
    del params,lp;gc.collect()
    shape=(k,n,256,128,2);weight_bytes=sum(v.nbytes for w in weights for family in w for v in family.values())
    report['admission']=admit(allocation_estimate(shape,heads=dict(row=8,col=8,tri_start=4,tri_end=4),outer_channels=32,weight_bytes=weight_bytes))
    save()
    if not report['admission']['admitted']:
      report.update(status='NOT_RUN_CAPACITY',reason='Shape-derived source allocation exceeds measured live resource budget');return 0
    oracle=ARCHIVE/'parity-c3-oracle';manifest=json.loads((oracle/'manifest.json').read_text())
    assert digest(oracle/'manifest.json')=='8c98cb461f0c9168dd8a914677683fdd0aa035b096d6493c021ec6e0efbe1dd6'
    assert all(digest(oracle/name)==h for name,h in manifest.items());report['oracle_manifest_sha256']=digest(oracle/'manifest.json')
    with np.load(oracle/'entry.npz') as x:
      ri=np.arange(n)%x['msa'].shape[1];ki=np.arange(k)%x['msa'].shape[0]
      entry=dict(msa_act=x['msa'][ki[:,None],ri[None,:]],pair_act=x['pair'][ri[:,None],ri[None,:]],
          msa_mask=x['mask'][ki[:,None],ri[None,:]],pair_mask=x['pmask'][ri[:,None],ri[None,:]])
    entry={name:np.ascontiguousarray(v,dtype=np.float16 if name.endswith('act') else np.float32) for name,v in entry.items()}
    report['input_stats']={name:stats(v) for name,v in entry.items()}
    report['input_sha256']={name:hashlib.sha256(v.tobytes()).hexdigest() for name,v in entry.items()}
    rt=SimpleNamespace(experimental_native_main=True,work_dir=work,compile_stats={},compute_precision=ct.precision.FLOAT16,compact_main_msa=False,
        _msa_opm_weights={(prefix,i):w[0] for i,w in enumerate(weights)},_pair_weights={(prefix,i):w[1] for i,w in enumerate(weights)},run_evoformer_block_fused=None)
    ticker.stage='compilation';started=time.perf_counter();cache=build_stack(rt,layers=2);stack=cache.resolver(shape,cache.identity(shape))
    report.update(preparation_s=time.perf_counter()-started,preparation=stack.preparation);records=stack.preparation['models'];save()
    ticker.stage='inference';started=time.perf_counter();out=stack.native_runner.predict(entry)
    native={name:np.array(out[name],copy=True) for name in ('msa_out','pair_out')}
    report['native_timings']={key:out[key] for key in ('native_wall_s','stage_s','backing_matches')}
    report['native_cold_s']=time.perf_counter()-started
    warm=stack.native_runner.predict(entry);report['native_warm_timings']={key:warm[key] for key in ('native_wall_s','stage_s','backing_matches')}
    report['gates']['warm_repeat_exact']=all(metric(warm[name],native[name])==0 for name in native)
    stack.close();stack=None;del out,warm;gc.collect()
    finals={}
    for variant in ('ne16','gpu16'):
      current={name:np.array(v,copy=True) for name,v in entry.items()};models={}
      for stage in ('row_col','msa','opm_pair'):
        rec=next(r for r in records if r['stage']==stage)
        started=time.perf_counter();models[stage]=ct.models.CompiledMLModel(rec['compiled_path'],compute_units=ct.ComputeUnit.CPU_AND_NE if stage=='msa' and variant=='ne16' else ct.ComputeUnit.CPU_AND_GPU)
        report.setdefault('stage_loads',[]).append(dict(variant=variant,stage=stage,load_s=time.perf_counter()-started))
      for i,w in enumerate(weights):
        raw=folded_weights(*w)
        for stage in ('row_col','msa','opm_pair'):
          rec=next(r for r in records if r['stage']==stage);names=rec['input_names']
          feed={key:np.ascontiguousarray(raw[key],dtype=np.float16) for key in names if key in raw};feed.update({key:v for key,v in current.items() if key in names})
          started=time.perf_counter();got=models[stage].predict(feed)['out'];elapsed=time.perf_counter()-started
          current['pair_act' if stage=='opm_pair' else 'msa_act']=np.array(got,copy=True)
          report['stages'].append(dict(variant=variant,layer=i,stage=stage,seconds=elapsed,activation=stats(got)));save()
      finals[variant]=dict(msa_out=current['msa_act'],pair_out=current['pair_act']);models.clear();del current,feed,got;gc.collect()
    report['native_vs_stage_ne']={name:metric(native[name],finals['ne16'][name]) for name in native}
    report['ne_vs_gpu16']={name:metric(native[name],finals['gpu16'][name]) for name in native}
    report['gates'].update(native_bit_exact=all(v==0 for v in report['native_vs_stage_ne'].values()),
        finite_every_stage=all(s['activation']['nonfinite']==0 for s in report['stages']),
        backing_matches=report['native_timings']['backing_matches']==6,
        static_7_ne=next(r for r in records if r['stage']=='msa')['rank1_7_of_7_ne_preference'])
    report['status']='PASS' if all(report['gates'].values()) else 'FAIL'
  except CoreMLResourceError as exc:report.update(status='NOT_RUN_CAPACITY',error=repr(exc))
  except BaseException as exc:report.update(status='FAIL',error=repr(exc),traceback=traceback.format_exc());traceback.print_exc()
  finally:
    if stack is not None:stack.close()
    ticker.stop();stop.set();thread.join(timeout=2)
    report.update(peak_rss_bytes=max(peak[0],resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),after=live())
    sys.stdout.flush();sys.stderr.flush()
    for fd,old in zip((1,2),saved):os.dup2(old,fd);os.close(old)
    for f in logs:f.close()
    report['ANECCompile_FAILED_count']=sum((work/s).read_bytes().count(b'ANECCompile() FAILED') for s in ('stdout.log','stderr.log'))
    if report['status'] not in ('NOT_RUN_CAPACITY','FAIL'):
      report['gates']['compiler_clean']=report['ANECCompile_FAILED_count']==0
      if not all(report['gates'].values()):report['status']='FAIL'
    save();print(work/'report.json',flush=True)
  return int(report['status']=='FAIL')
if __name__=='__main__':raise SystemExit(main())
