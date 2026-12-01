"""Independent patterned IOSurface dimension/stride probe, not model parity."""
import argparse
import gc
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure


def main():
  parser=argparse.ArgumentParser();parser.add_argument('--label',required=True);a=parser.parse_args()
  build,_=configure()
  from alphafold.model.macos_coreml_stack_builder import enable_native_fp16_bridge,NATIVE_MAIN_BRIDGE_SHA256
  from scripts.prepare_native_main import digest
  assert digest(build/'native-main/site/coremltools/libcoremlpython.so')==NATIVE_MAIN_BRIDGE_SHA256
  enable_native_fp16_bridge(build,native_main=True)
  import numpy as np
  import coremltools as ct
  from coremltools.converters.mil import Builder as mb
  from coremltools.libcoremlpython import _NativeMainStack
  from alphafold.model.macos_coreml_resources import live_memory,resource_failure
  from alphafold.model.macos_coreml_shapes import admit
  from scripts.benchmark_macos_gfp_scale import HeartbeatTicker
  work=build/a.label;work.mkdir(exist_ok=False)
  report=dict(status='RUNNING',gates={},observations=[],
      synthetic_identity_only=True,biological_benchmark=False,engineering_acceptance='NOT_VERIFIED',
      predeclared_tolerances=dict(rtol=.002,atol=.00001),
      before=dict(memory=live_memory(),storage={s:shutil.disk_usage(s)._asdict() for s in ('/','/Volumes/WD')}),
      bridge_sha256=NATIVE_MAIN_BRIDGE_SHA256,
      actual_ane_utilization='UNMEASURED',energy='UNMEASURED',native_internal_fallback='UNMEASURED')
  def save():
    tmp=work/'report.tmp';tmp.write_text(json.dumps(report,indent=2));tmp.replace(work/'report.json')
  streams=[open(work/s,'wb') for s in ('stdout.log','stderr.log')]
  sys.stdout.flush();sys.stderr.flush();saved=[os.dup(1),os.dup(2)]
  for fd,s in zip((1,2),streams):os.dup2(s.fileno(),fd)
  ticker=HeartbeatTicker('preparing');ticker.start()
  try:
    for n,k,cm,cz in [(17,7,15,7)]+[(n,k,256,128) for n in (64,128,238,384,505,768,949) for k in (342,512)]:
      shape=(k,n,cm,cz);item=dict(shape=shape,state='PREPARING',models=[])
      report['observations'].append(item)
      estimate=dict(estimated_bytes=8*(k*n*cm+n*n*cz)*2,
          estimate_contract='8 fp16 activation sets for owned input/output and backings; planning only')
      item['admission']=admit(estimate);save()
      if not item['admission']['admitted']:
        item.update(state='NOT_RUN_CAPACITY');save();continue
      directory=work/f'n{n}-k{k}';directory.mkdir();paths=[]
      runner=None
      try:
        for stage in ('row_col','msa','opm_pair'):
          dims=(n,n,cz) if stage=='opm_pair' else (k,n,cm)
          name='pair_act' if stage=='opm_pair' else 'msa_act'
          @mb.program(input_specs=[mb.TensorSpec(shape=dims,dtype=ct.converters.mil.mil.types.fp16)],opset_version=ct.target.macOS15)
          def program(x):return mb.add(x=x,y=np.float16(.001),name='out')
          ticker.stage='conversion';start=time.perf_counter()
          graph=ct.convert(program,convert_to='mlprogram',minimum_deployment_target=ct.target.macOS15,
              inputs=[ct.TensorType(name='x',dtype=np.float16)],outputs=[ct.TensorType(name='out',dtype=np.float16)],skip_model_load=True)
          spec=graph.get_spec();ct.utils.rename_feature(spec,'x',name)
          model=ct.models.MLModel(spec,weights_dir=graph.weights_dir,skip_model_load=True)
          package=directory/(stage+'.mlpackage');model.save(str(package));converted=time.perf_counter()
          ticker.stage='compilation'
          compiled=ct.models.utils.compile_model(str(package),destination_path=str(directory/(stage+'.mlmodelc')))
          paths.append(compiled);item['models'].append(dict(stage=stage,conversion_s=converted-start,
              compilation_s=time.perf_counter()-converted,compiled_path=compiled))
          del model,graph,program
        ticker.stage='model_loading';start=time.perf_counter()
        runner=_NativeMainStack(paths,[[{},{},{}],[{},{},{}]],False,True,False,True)
        item['load_s']=time.perf_counter()-start
        feed=dict(msa_act=np.zeros((k,n,cm),np.float16),pair_act=np.zeros((n,n,cz),np.float16),
            msa_mask=np.ones((k,n),np.float32),pair_mask=np.ones((n,n),np.float32))
        for name in ('msa_act','pair_act'):
          v=feed[name];v[:]=np.arange(v.shape[-1],dtype=np.float16)*np.float16(.001)
          v+=((np.arange(v.shape[0])%7).astype(np.float16)*np.float16(.01))[:,None,None]
          v+=((np.arange(v.shape[1])%11).astype(np.float16)*np.float16(.01))[None,:,None]
        before={name:digest_array(v) for name,v in feed.items()}
        ticker.stage='inference';out=runner.predict(feed)
        for name,source,count in (('msa_out','msa_act',4),('pair_out','pair_act',2)):
          expected=feed[source].copy()
          for _ in range(count):expected+=np.float16(.001)
          np.testing.assert_allclose(out[name],expected,rtol=.002,atol=.00001)
          del expected
        assert all(digest_array(v)==before[name] for name,v in feed.items())
        assert all(not np.shares_memory(out[name],v) for name in ('msa_out','pair_out') for v in feed.values())
        assert out['backing_matches']==6
        item.update(state='PASS',patterned_stride_parity=True,input_unchanged=True,nonaliasing=True,
            backing_matches=out['backing_matches'],native_wall_s=out['native_wall_s'],stage_s=out['stage_s'])
        del feed,out
      except Exception as exc:
        failure=resource_failure(exc,shape=shape,stage=ticker.stage,admission=item['admission'])
        item.update(state='OBSERVED_FAILURE',error=repr(exc),traceback=traceback.format_exc(),
            resource_diagnostic=failure.diagnostic if failure else None)
        traceback.print_exc()
        # A true backing/compiler error stops the diagnostic; no opt-out retry.
        report['stopped_after_observed_failure']=True;break
      finally:
        runner=None;gc.collect();item['memory_after']=live_memory();save()
    report['gates']['all_attempted_shapes_correct']=all(v['state'] in ('PASS','NOT_RUN_CAPACITY') for v in report['observations'])
    report['gates']['odd_stride_verified']=report['observations'][0]['state']=='PASS'
    report['status']='PASS' if all(report['gates'].values()) else 'FAIL'
  except BaseException as exc:
    report.update(status='FAIL',error=repr(exc),traceback=traceback.format_exc());traceback.print_exc()
  finally:
    ticker.stop();report['peak_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report['after']=dict(memory=live_memory(),storage={s:shutil.disk_usage(s)._asdict() for s in ('/','/Volumes/WD')})
    sys.stdout.flush();sys.stderr.flush()
    for fd,old in zip((1,2),saved):os.dup2(old,fd);os.close(old)
    for stream in streams:stream.close()
    report['ANECCompile_FAILED_count']=sum((work/s).read_bytes().count(b'ANECCompile() FAILED') for s in ('stdout.log','stderr.log'))
    save();print(work/'report.json',flush=True)
  return 0 if report['status']=='PASS' else 1


def digest_array(value):
  import hashlib
  return hashlib.sha256(memoryview(value).cast('B')).hexdigest()


if __name__=='__main__':raise SystemExit(main())
