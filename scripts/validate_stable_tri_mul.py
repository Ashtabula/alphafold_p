"""Retained synthetic range regression; explicitly not biological acceptance."""
import argparse, gc, inspect, json, os, resource, shutil, sys, time, traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure
from scripts.prepare_native_main import digest

def main():
  parser=argparse.ArgumentParser();parser.add_argument('--authentic',action='store_true');args=parser.parse_args()
  build,_=configure()
  from alphafold.model.macos_coreml_stack_builder import enable_native_fp16_bridge,folded_weights
  enable_native_fp16_bridge(build,native_main=True)
  import numpy as np
  import coremltools as ct
  from alphafold.model import data,macos_coreml as cm,macos_coreml_msa as mm,macos_coreml_heterogeneous as h
  from scripts.benchmark_macos_gfp_scale import HeartbeatTicker
  from alphafold.model.macos_coreml_resources import live_memory
  work=build/('shape-c5-authentic-operator' if args.authentic else 'shape-c5-stable-triangle');work.mkdir(exist_ok=False)
  report=dict(status='RUNNING',gates={},biological_benchmark=False,observations=[],
      predeclared_tolerances=dict(relative_l2=.01,finite_required=True),memory_before=live_memory(),
      storage_before={s:shutil.disk_usage(s)._asdict() for s in ('/','/Volumes/WD')},
      apple_managed_paths='Core ML internal caches not redirected; explicit compile products task-local',
      source_sha256=digest(ROOT/'alphafold/model/macos_coreml_heterogeneous.py'))
  def save():
    p=work/'report.tmp';p.write_text(json.dumps(report,indent=2));p.replace(work/'report.json')
  logs=[open(work/n,'wb') for n in ('stdout.log','stderr.log')];sys.stdout.flush();sys.stderr.flush()
  saved=[os.dup(1),os.dup(2)]
  for fd,f in zip((1,2),logs):os.dup2(f.fileno(),fd)
  ticker=HeartbeatTicker('preparing');ticker.start();original=h.emit_hwc
  try:
    path=build/'shape-c3-pair-localizer/layer0-pair-input.npz'
    assert digest(path)=='b64e9a0ab73b00dd25b2079580b4b038a59c753d2dc5254cad570967b5fdbc37'
    report['retained_input_sha256']=digest(path)
    with np.load(path) as x:current={k:np.array(x[k],copy=True) for k in x.files}
    if args.authentic:
      from scripts.prepare_native_main import ARCHIVE
      oracle=ARCHIVE/'parity-c3-oracle';manifest=json.loads((oracle/'manifest.json').read_text())
      assert digest(oracle/'manifest.json')=='8c98cb461f0c9168dd8a914677683fdd0aa035b096d6493c021ec6e0efbe1dd6'
      assert all(digest(oracle/name)==sha for name,sha in manifest.items())
      with np.load(oracle/'entry.npz') as entry,np.load(oracle/'layer-0-opm.npz') as inputs:
        current=dict(msa_act=np.array(inputs['msa']),pair_act=np.array(inputs['pair']),
            msa_mask=np.array(entry['mask']),pair_mask=np.array(entry['pmask']))
      report['input_source']='Authenticated full GFP layer-0 OPM entry, all original rows and residues'
      report['oracle_manifest_sha256']=digest(oracle/'manifest.json')
    prefix='alphafold/alphafold_iteration/evoformer/evoformer_iteration'
    params=data.get_model_haiku_params('model_3_ptm',str(build/'gfp_inputs'))
    lp=cm._slice_layer_params(params,prefix,0)
    lp={k:{n:np.array(v,copy=True) for n,v in d.items()} for k,d in lp.items()}
    mw=mm.flat_weights(lp,prefix);mw['op_ow']=mw.pop('op_o_w');mw['op_ob']=mw.pop('op_o_b')
    pw=cm.extract_pair_stack_weights(lp,prefix);raw=folded_weights(mw,pw)
    del params,lp;gc.collect()
    old=inspect.getsource(original).replace("center=_triangle_center_norm(l,rr,pw[tag+'_cln_s'],pw[tag+'_cln_b'],tag)",
        "product=mb.transpose(x=mb.matmul(x=l,y=rr),perm=[1,2,0]);center=ln(product,pw,tag+'_cln')")
    env=dict(original.__globals__);exec(compile(old,__file__,'exec'),env);outputs={}
    for variant in ('oracle32','baseline16','stable16'):
      h.emit_hwc=env['emit_hwc'] if variant=='baseline16' else original
      ticker.stage='compilation';start=time.perf_counter()
      unit=ct.ComputeUnit.CPU_ONLY if variant=='oracle32' else ct.ComputeUnit.CPU_AND_GPU
      graph=h.build_stage(342,238,(mw,pw),'opm_pair',runtime_weights=True,
          precision=ct.precision.FLOAT32 if variant=='oracle32' else ct.precision.FLOAT16,
          io_dtype=np.float32,weight_dtype=np.float16,compute_units=unit,strip_unused_inputs=True)
      names={v.name for v in graph.get_spec().description.input}
      package=work/(variant+'.mlpackage');graph.save(str(package))
      compiled=ct.models.utils.compile_model(str(package),destination_path=str(work/(variant+'.mlmodelc')))
      model=ct.models.CompiledMLModel(compiled,compute_units=unit)
      feed={k:np.ascontiguousarray(raw[k],dtype=np.float16) for k in names if k in raw}
      feed.update({k:np.ascontiguousarray(v,dtype=np.float32) for k,v in current.items() if k in names})
      preparation=time.perf_counter()-start;ticker.stage='parity';timings=[]
      for repeat in range(6):
        start=time.perf_counter();out=model.predict(feed)['out'];timings.append(time.perf_counter()-start)
      outputs[variant]=np.array(out,copy=True);finite=bool(np.isfinite(out).all());relative=None
      if finite:
        want=outputs['oracle32'].astype(np.float64)
        relative=float(np.linalg.norm(out.astype(np.float64)-want)/np.linalg.norm(want))
      report['observations'].append(dict(variant=variant,finite=finite,nonfinite=int((~np.isfinite(out)).sum()),
          relative_l2=relative,preparation_s=preparation,cold_predict_s=timings[0],warm_predict_s=timings[1:]))
      np.save(work/(variant+'.npy'),out);save();del graph,model,out,feed;gc.collect()
    obs={x['variant']:x for x in report['observations']}
    report['gates']=dict(baseline_expected_finiteness=obs['baseline16']['finite']==args.authentic,repaired_finite=obs['stable16']['finite'],
        repaired_relative_l2=obs['stable16']['relative_l2'] is not None and obs['stable16']['relative_l2']<=.01)
    report['status']='PASS' if all(report['gates'].values()) else 'FAIL'
  except BaseException as exc:
    report.update(status='FAIL',error=repr(exc),traceback=traceback.format_exc());traceback.print_exc()
  finally:
    h.emit_hwc=original;ticker.stop()
    report.update(peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,memory_after=live_memory(),
        storage_after={s:shutil.disk_usage(s)._asdict() for s in ('/','/Volumes/WD')})
    sys.stdout.flush();sys.stderr.flush()
    for fd,old in zip((1,2),saved):os.dup2(old,fd);os.close(old)
    for f in logs:f.close()
    report['ANECCompile_FAILED_count']=sum((work/n).read_bytes().count(b'ANECCompile() FAILED') for n in ('stdout.log','stderr.log'))
    save();print(work/'report.json',flush=True)
  return int(report['status']!='PASS')
if __name__=='__main__':raise SystemExit(main())
