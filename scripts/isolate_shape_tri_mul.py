"""Bounded Cycle 4 diagnostic, retaining internal taps; no production patch."""
import gc, hashlib, inspect, json, os, resource, sys, time, traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure
from scripts.prepare_native_main import digest

def main():
  build,_=configure()
  from alphafold.model.macos_coreml_stack_builder import enable_native_fp16_bridge,folded_weights
  enable_native_fp16_bridge(build,native_main=True)
  import numpy as np
  import coremltools as ct
  from coremltools.converters.mil import Builder as mb
  from alphafold.model import data,macos_coreml as cm,macos_coreml_msa as mm,macos_coreml_heterogeneous as h
  from scripts.benchmark_macos_gfp_scale import HeartbeatTicker
  from alphafold.model.macos_coreml_resources import live_memory
  work=build/'shape-c4-tri-isolation';work.mkdir(exist_ok=False)
  report=dict(status='RUNNING',observations=[],biological_benchmark=False,gates={},
      scope='Tapped internal graph can alter fusion; diagnostic only',memory_before=live_memory())
  def save():
    p=work/'report.tmp';p.write_text(json.dumps(report,indent=2));p.replace(work/'report.json')
  def stats(v):
    good=np.isfinite(v);v=v[good].astype(np.float64)
    return dict(nonfinite=int(good.size-good.sum()),max_abs=float(np.max(np.abs(v))) if v.size else None)
  logs=[open(work/n,'wb') for n in ('stdout.log','stderr.log')];sys.stdout.flush();sys.stderr.flush()
  saved=[os.dup(1),os.dup(2)]
  for fd,f in zip((1,2),logs):os.dup2(f.fileno(),fd)
  ticker=HeartbeatTicker('parity');ticker.start()
  original_emit=h.emit_hwc;original_convert=ct.convert
  try:
    assert digest(build/'native-main/site/coremltools/libcoremlpython.so')=='e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b'
    path=build/'shape-c3-pair-localizer/layer0-pair-input.npz'
    report['retained_input_sha256']=digest(path)
    with np.load(path) as x:current={k:np.array(x[k],copy=True) for k in x.files}
    prefix='alphafold/alphafold_iteration/evoformer/evoformer_iteration'
    params=data.get_model_haiku_params('model_3_ptm',str(build/'gfp_inputs'))
    lp=cm._slice_layer_params(params,prefix,0)
    lp={k:{n:np.array(v,copy=True) for n,v in d.items()} for k,d in lp.items()}
    mw=mm.flat_weights(lp,prefix);mw['op_ow']=mw.pop('op_o_w');mw['op_ob']=mw.pop('op_o_b')
    pw=cm.extract_pair_stack_weights(lp,prefix);raw=folded_weights(mw,pw)
    del params,lp;gc.collect()
    source=inspect.getsource(original_emit)
    source=source.replace("a=ln(z,pw,tag+'_ln');mask3=", "a=ln(z,pw,tag+'_ln');tap(tag+'_ln',a);tap(tag+'_input_diff',mb.sub(x=z,y=mb.reduce_mean(x=z,axes=[-1],keep_dims=True)));mask3=")
    source=source.replace("update=linear(ln(product,pw,tag+'_cln'),pw,tag+'_op')", "tap(tag+'_product',product)\n      tap(tag+'_product_diff',mb.sub(x=product,y=mb.reduce_mean(x=product,axes=[-1],keep_dims=True)))\n      center=ln(product,pw,tag+'_cln');tap(tag+'_cln',center)\n      update=linear(center,pw,tag+'_op')")
    source=source.replace("    return z\n  if stage=='tri_attn':", "      tap(tag+'_out',z)\n    return z\n  if stage=='tri_attn':")
    for variant in ('cpu32_explicit','gpu16_explicit','gpu16_native'):
      taps=[]
      def tap(name,value):taps.append((name,value))
      env=dict(original_emit.__globals__,tap=tap)
      variant_source=source
      if variant=='gpu16_native':
        variant_source=variant_source.replace("return cm._mil_layer_norm_last(a, w[tag+'_s'], w[tag+'_b'])", "return mb.add(x=mb.mul(x=mb.layer_norm(x=a,axes=[-1],epsilon=np.float32(1e-5)),y=w[tag+'_s']),y=w[tag+'_b'])")
      exec(compile(variant_source,str(Path(__file__)), 'exec'),env)
      h.emit_hwc=env['emit_hwc']
      def convert(program,*args,**kwargs):
        f=program.functions['main']
        with f:f.set_outputs(list(f.outputs)+[mb.identity(x=mb.cast(x=v,dtype='fp32'),name='tap_'+n) for n,v in taps])
        kwargs['outputs']=[ct.TensorType(name=v.name,dtype=np.float32) for v in f.outputs]
        return original_convert(program,*args,**kwargs)
      ct.convert=convert
      dtype=np.float32 if variant.startswith('cpu') else np.float16
      units=ct.ComputeUnit.CPU_ONLY if dtype==np.float32 else ct.ComputeUnit.CPU_AND_GPU
      ticker.stage='compilation';start=time.perf_counter()
      graph=h.build_stage(342,238,(mw,pw),'opm_pair',runtime_weights=True,
          precision=ct.precision.FLOAT32 if dtype==np.float32 else ct.precision.FLOAT16,
          io_dtype=np.float32,weight_dtype=dtype,compute_units=units,strip_unused_inputs=True)
      names={v.name for v in graph.get_spec().description.input}
      package=work/(variant+'.mlpackage');graph.save(str(package))
      compiled=ct.models.utils.compile_model(str(package),destination_path=str(work/(variant+'.mlmodelc')))
      model=ct.models.CompiledMLModel(compiled,compute_units=units)
      feed={k:np.ascontiguousarray(raw[k],dtype=dtype) for k in names if k in raw}
      feed.update({k:np.ascontiguousarray(v,dtype=np.float32) for k,v in current.items() if k in names})
      ticker.stage='inference';out=model.predict(feed)
      report['observations'].append(dict(variant=variant,preparation_and_predict_s=time.perf_counter()-start,
          internal={k:stats(v) for k,v in out.items()}));save()
      del graph,model,out,feed;gc.collect()
    report['status']='OBSERVED'
  except BaseException as exc:report.update(status='FAIL',error=repr(exc),traceback=traceback.format_exc());traceback.print_exc()
  finally:
    h.emit_hwc=original_emit;ct.convert=original_convert;ticker.stop()
    report.update(peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,memory_after=live_memory())
    sys.stdout.flush();sys.stderr.flush()
    for fd,old in zip((1,2),saved):os.dup2(old,fd);os.close(old)
    for f in logs:f.close()
    report['ANECCompile_FAILED_count']=sum((work/n).read_bytes().count(b'ANECCompile() FAILED') for n in ('stdout.log','stderr.log'))
    save();print(work/'report.json',flush=True)
  return int(report['status']=='FAIL')
if __name__=='__main__':raise SystemExit(main())
