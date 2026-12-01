"""FP64 oracle for contraction/center normalization across range boundaries."""
import gc,json,os,resource,shutil,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure
from scripts.prepare_native_main import digest

def main():
  build,_=configure()
  from alphafold.model.macos_coreml_stack_builder import enable_native_fp16_bridge
  enable_native_fp16_bridge(build,native_main=True)
  import numpy as np,coremltools as ct
  from coremltools.converters.mil import Builder as mb
  from coremltools.converters.mil.mil import Program,Function,types
  from alphafold.model.macos_coreml_heterogeneous import _triangle_center_norm
  from scripts.benchmark_macos_gfp_scale import HeartbeatTicker
  work=build/'shape-c5-triangle-boundaries';work.mkdir(exist_ok=False)
  report=dict(status='RUNNING',gates={},cases=[],biological_benchmark=False,
      predeclared_tolerances=dict(relative_l2=.002,max_absolute=.01),
      source_sha256=digest(ROOT/'alphafold/model/macos_coreml_heterogeneous.py'),
      storage_before={s:shutil.disk_usage(s)._asdict() for s in ('/','/Volumes/WD')})
  def save():
    p=work/'report.tmp';p.write_text(json.dumps(report,indent=2));p.replace(work/'report.json')
  streams=[open(work/n,'wb') for n in ('stdout.log','stderr.log')];saved=[os.dup(1),os.dup(2)]
  sys.stdout.flush();sys.stderr.flush()
  for fd,f in zip((1,2),streams):os.dup2(f.fileno(),fd)
  ticker=HeartbeatTicker('compilation');ticker.start()
  try:
    rng=np.random.default_rng(43)
    for n in (17,64,105,238,335):
      c=13 # awkward channel count; no architecture or protein whitelist
      program=Program()
      with Function(dict(l=mb.placeholder(shape=(c,n,n),dtype=types.fp16),
                         r=mb.placeholder(shape=(c,n,n),dtype=types.fp16)),opset_version=ct.target.macOS15) as f:
        l=mb.cast(x=f.inputs['l'],dtype='fp32');r=mb.cast(x=f.inputs['r'],dtype='fp32')
        value=_triangle_center_norm(l,r,np.ones(c,np.float32),np.zeros(c,np.float32),'test')
        f.set_outputs([mb.identity(x=value,name='out')])
      program.add_function('main',f)
      graph=ct.convert(program,convert_to='mlprogram',minimum_deployment_target=ct.target.macOS15,
          inputs=[ct.TensorType(name=k,dtype=np.float16) for k in ('l','r')],
          outputs=[ct.TensorType(name='out',dtype=np.float32)],
          compute_precision=ct.transform.FP16ComputePrecision(op_selector=lambda op:not op.name.startswith('stable_triangle_')),
          compute_units=ct.ComputeUnit.CPU_AND_GPU,skip_model_load=True)
      package=work/f'n{n}.mlpackage';graph.save(str(package))
      compiled=ct.models.utils.compile_model(str(package),destination_path=str(work/f'n{n}.mlmodelc'))
      model=ct.models.CompiledMLModel(compiled,compute_units=ct.ComputeUnit.CPU_AND_GPU)
      for scale in (0.,1.,8.,32.,256.,4096.):
        # Exact half inputs, same higher precision oracle; no clipping.
        l=(rng.standard_normal((c,n,n))*scale).astype(np.float16)
        r=(rng.standard_normal((c,n,n))*scale).astype(np.float16)
        product=np.transpose(l.astype(np.float64)@r.astype(np.float64),(1,2,0))
        diff=product-product.mean(axis=-1,keepdims=True)
        want=diff/np.sqrt(np.mean(diff*diff,axis=-1,keepdims=True)+1e-5)
        ticker.stage='parity';start=time.perf_counter();got=model.predict(dict(l=l,r=r))['out'];seconds=time.perf_counter()-start
        finite=bool(np.isfinite(got).all())
        relative=float(np.linalg.norm(got-want)/max(np.linalg.norm(want),1e-12)) if finite else None
        maximum=float(np.max(np.abs(got-want))) if finite else None
        report['cases'].append(dict(N=n,C=c,scale=scale,finite=finite,relative_l2=relative,max_absolute=maximum,
            raw_product_max_abs=float(np.max(np.abs(product))),raw_squared_diff_max=float(np.max(diff*diff)),seconds=seconds,
            passed=finite and relative<=.002 and maximum<=.01))
        save()
      del model,graph;gc.collect()
    report['gates']=dict(all_cases=all(c['passed'] for c in report['cases']),
        contraction_overflow_exercised=any(c['raw_product_max_abs']>65504 for c in report['cases']),
        variance_only_overflow_exercised=any(c['raw_product_max_abs']<65504 and c['raw_squared_diff_max']>65504 for c in report['cases']),
        all_masked_zero=all(c['passed'] for c in report['cases'] if c['scale']==0))
    report['status']='PASS' if all(report['gates'].values()) else 'FAIL'
  except BaseException as exc:
    report.update(status='FAIL',error=repr(exc),traceback=traceback.format_exc());traceback.print_exc()
  finally:
    ticker.stop();report['peak_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report['storage_after']={s:shutil.disk_usage(s)._asdict() for s in ('/','/Volumes/WD')}
    sys.stdout.flush();sys.stderr.flush()
    for fd,old in zip((1,2),saved):os.dup2(old,fd);os.close(old)
    for f in streams:f.close()
    report['ANECCompile_FAILED_count']=sum((work/n).read_bytes().count(b'ANECCompile() FAILED') for n in ('stdout.log','stderr.log'))
    save();print(work/'report.json',flush=True)
  return int(report['status']!='PASS')
if __name__=='__main__':raise SystemExit(main())
