"""Measure actual synchronized JAX casts at full Main stack boundaries."""
import json
import os
from pathlib import Path
import sys
import time
import argparse
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure
build,_=configure()
import jax
import jax.numpy as jnp
import numpy as np
from scripts.probe_resident_evoformer import stats

def main():
  parser=argparse.ArgumentParser();parser.add_argument('--coreml',action='store_true');parser.add_argument('--joint',action='store_true');args=parser.parse_args()
  if args.coreml:return coreml_cast()
  if args.joint:
    x=(jnp.ones((512,238,256),jnp.float32),jnp.ones((238,238,128),jnp.float32))
    down=jax.jit(lambda values:tuple(v.astype(jnp.float16) for v in values))
    up=jax.jit(lambda values:tuple(v.astype(jnp.float32) for v in values))
    y=jax.block_until_ready(down(x));jax.block_until_ready(up(y))
    report={}
    for name,fn,values in [('entry',down,x),('exit',up,y)]:
      samples=[]
      for _ in range(6):
        start=time.perf_counter();jax.block_until_ready(fn(values));samples.append(time.perf_counter()-start)
      report[name]=stats(samples[1:])
    (build/'parity-c6-joint-casts.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));return
  report={}
  for shape in [(512,238,256),(238,238,128)]:
    x=jnp.ones(shape,jnp.float32)
    down=jax.jit(lambda a:a.astype(jnp.float16));up=jax.jit(lambda a:a.astype(jnp.float32))
    y=down(x);y.block_until_ready();up(y).block_until_ready()
    samples=[]
    for _ in range(6):
      t=time.perf_counter();y=down(x);y.block_until_ready();z=up(y);z.block_until_ready();samples.append(time.perf_counter()-t)
    report[str(shape)]=stats(samples[1:])
  out=build/'parity-c6-casts.json';out.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

def coreml_cast():
  from scripts.fp16_bridge import enable
  bridge=enable(build)
  import coremltools as ct
  from coremltools.converters.mil.mil import Builder as mb,Function,Program,types
  from scripts.native_thermal import thermal_state
  import os,resource,shutil
  work=build/'parity-c6-coreml-cast';work.mkdir(exist_ok=False)
  report=dict(bridge=bridge,thermal_start=thermal_state(),models=[],storage_before={v:shutil.disk_usage(v)._asdict() for v in ('/',str(build))})
  saved=[os.dup(1),os.dup(2)];streams=[open(work/n,'w+b') for n in ('stdout.log','stderr.log')]
  for fd,s in zip((1,2),streams):os.dup2(s.fileno(),fd)
  try:
    feed=dict(msa=np.ones((512,238,256),np.float32),pair=np.ones((238,238,128),np.float32))
    for half in (True,False):
      dtype=types.fp32 if half else types.fp16;target='fp16' if half else 'fp32';npdtype=np.float16 if half else np.float32
      inputs={k:mb.placeholder(shape=v.shape,dtype=dtype) for k,v in feed.items()};program=Program();start=time.perf_counter()
      with Function(inputs,opset_version=ct.target.macOS15) as f:
        f.set_outputs([mb.cast(x=f.inputs[k],dtype=target,name=k+'_out') for k in inputs])
      program.add_function('main',f)
      model=ct.convert(program,convert_to='mlprogram',minimum_deployment_target=ct.target.macOS15,
          compute_precision=ct.precision.FLOAT32,compute_units=ct.ComputeUnit.CPU_AND_GPU,skip_model_load=True)
      item=dict(direction=target,conversion_s=time.perf_counter()-start)
      package=work/(target+'.mlpackage');model.save(str(package));start=time.perf_counter()
      path=ct.models.utils.compile_model(str(package),destination_path=str(work/(target+'.mlmodelc')))
      item.update(compile_s=time.perf_counter()-start,compiled_path=path);start=time.perf_counter()
      loaded=ct.models.CompiledMLModel(path,compute_units=ct.ComputeUnit.CPU_AND_GPU);item['load_s']=time.perf_counter()-start
      times=[]
      for _ in range(6):
        start=time.perf_counter();out=loaded.predict(feed);times.append(time.perf_counter()-start)
        if any(v.dtype!=npdtype for v in out.values()):raise ValueError('Core ML cast host dtype mismatch')
      item.update(cold_s=times[0],warm_s=stats(times[1:]));report['models'].append(item)
      feed=dict(msa=out['msa_out'],pair=out['pair_out'])
    report['status']='OBSERVED_NOT_ACCEPTED'
  finally:
    sys.stdout.flush();sys.stderr.flush()
    for fd,old in zip((1,2),saved):os.dup2(old,fd);os.close(old)
    for s in streams:s.close()
    report.update(peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,thermal_end=thermal_state(),storage_after={v:shutil.disk_usage(v)._asdict() for v in ('/',str(build))},ANECCompile_FAILED_count=sum((work/n).read_text(errors='replace').count('ANECCompile() FAILED') for n in ('stdout.log','stderr.log')))
    (work/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
