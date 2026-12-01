"""Serial two-layer precision decomposition; no biological acceptance claim."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time
import traceback
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure
from scripts.prepare_native_main import ARCHIVE,digest


def main():
  p=argparse.ArgumentParser();p.add_argument('--label',required=True)
  p.add_argument('--case',choices=['authentic','synthetic'],required=True)
  p.add_argument('--residues',type=int,choices=[64,238],required=True)
  a=p.parse_args();build,_=configure()
  from alphafold.model.macos_coreml_stack_builder import enable_native_fp16_bridge
  enable_native_fp16_bridge(build,native_main=True)
  import numpy as np
  import coremltools as ct
  from coremltools.libcoremlpython import _NativeMainStack
  from alphafold.model import data,macos_coreml as cm,macos_coreml_msa as mm
  from alphafold.model.macos_coreml_stack_builder import build_stack,folded_weights
  from alphafold.model.macos_coreml_heterogeneous import build_stage
  from alphafold.model.macos_coreml_resources import live_memory
  from scripts.probe_complete_msa import jax_msa_function
  from scripts.probe_complete_pair import jax_pair_function
  from scripts.benchmark_macos_gfp_scale import HeartbeatTicker
  work=build/a.label;work.mkdir(exist_ok=False)
  report=dict(status='RUNNING',case=a.case,gates={},observations=[],
      biological_benchmark=False,engineering_acceptance='NOT_VERIFIED',
      predeclared_tolerances=dict(authentic_msa=.000416,authentic_pair=.000537,
          cpu32_vs_haiku=.0001,ne_vs_matched_gpu16=.0005),
      requested_residues=a.residues,
      apple_managed_paths='Core ML system-managed caches: exact internal paths not exposed; explicit products task-local',
      memory_before=live_memory(),storage_before={s:shutil.disk_usage(s)._asdict() for s in ('/','/Volumes/WD')},
      source_sha256={str(f.relative_to(ROOT)):digest(f) for f in sorted((ROOT/'alphafold/model').glob('macos_coreml*.py'))},
      actual_ane_utilization='UNMEASURED',energy='UNMEASURED',native_internal_fallback='UNMEASURED')
  def checkpoint():
    tmp=work/'report.tmp';tmp.write_text(json.dumps(report,indent=2));tmp.replace(work/'report.json')
  def metric(got,want):
    if not np.all(np.isfinite(got)) or not np.all(np.isfinite(want)):
      return None
    return float(np.linalg.norm(got.astype(np.float64)-want)/max(np.linalg.norm(want.astype(np.float64)),1e-12))
  def activation(value):
    finite=np.isfinite(value);safe=value[finite].astype(np.float64)
    return dict(nonfinite_count=int(value.size-finite.sum()),
        finite_max_abs=float(np.max(np.abs(safe))) if safe.size else None,
        rms=float(np.sqrt(np.mean(safe**2))) if safe.size else None)
  streams=[open(work/s,'wb') for s in ('stdout.log','stderr.log')]
  sys.stdout.flush();sys.stderr.flush();saved=[os.dup(1),os.dup(2)]
  for fd,s in zip((1,2),streams):os.dup2(s.fileno(),fd)
  ticker=HeartbeatTicker('preparing');ticker.start()
  try:
    assert digest(build/'native-main/site/coremltools/libcoremlpython.so')=='e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b'
    assert digest(build/'gfp_inputs/params/params_model_3_ptm.npz')=='b53a724294cdd46a45d530b306bced8e429ffee74a4f9a2a897551b30966c415'
    oracle=ARCHIVE/'parity-c3-oracle';manifest=json.loads((oracle/'manifest.json').read_text())
    assert digest(oracle/'manifest.json')=='8c98cb461f0c9168dd8a914677683fdd0aa035b096d6493c021ec6e0efbe1dd6'
    assert all(digest(oracle/n)==h for n,h in manifest.items())
    report['oracle_manifest_sha256']=digest(oracle/'manifest.json')
    prefix='alphafold/alphafold_iteration/evoformer/evoformer_iteration'
    params=data.get_model_haiku_params('model_3_ptm',str(build/'gfp_inputs'))
    weights=[];oparams=[]
    for i in range(2):
      lp=cm._slice_layer_params(params,prefix,i)
      lp={k:{n:np.array(v,copy=True) for n,v in d.items()} for k,d in lp.items()}
      mw=mm.flat_weights(lp,prefix);mw['op_ow']=mw.pop('op_o_w');mw['op_ob']=mw.pop('op_o_b')
      weights.append((mw,cm.extract_pair_stack_weights(lp,prefix)))
      oparams.append({k[len(prefix)+1:]:v for k,v in lp.items() if k.startswith(prefix+'/')})
    del params,lp;gc.collect()
    if a.case=='authentic':
      x=np.load(oracle/'entry.npz')
      entry={n:np.array(x[k],copy=True) for n,k in [('msa_act','msa'),('pair_act','pair'),('msa_mask','mask'),('pair_mask','pmask')]}
      entry['msa_act']=entry['msa_act'][:,:a.residues].copy()
      entry['pair_act']=entry['pair_act'][:a.residues,:a.residues].copy()
      entry['msa_mask']=entry['msa_mask'][:,:a.residues].copy()
      entry['pair_mask']=entry['pair_mask'][:a.residues,:a.residues].copy()
    else:
      rng=np.random.default_rng(42)
      entry=dict(msa_act=(rng.standard_normal((342,a.residues,256),dtype=np.float32)*np.float32(.5)).astype(np.float16),
          pair_act=(rng.standard_normal((a.residues,a.residues,128),dtype=np.float32)*np.float32(.5)).astype(np.float16),
          msa_mask=np.ones((342,a.residues),np.float32),pair_mask=np.ones((a.residues,a.residues),np.float32))
    k,n,cm_=entry['msa_act'].shape;cz=entry['pair_act'].shape[-1]
    report['shape']=[k,n,cm_,cz,2]
    report['entry_sha256']={name:hashlib.sha256(v.tobytes()).hexdigest() for name,v in entry.items()}
    report['input_rms']={key:float(np.sqrt(np.mean(v.astype(np.float64)**2))) for key,v in entry.items()}
    stages=('row_col','msa','opm_pair')
    rt=SimpleNamespace(experimental_native_main=True,work_dir=work,compile_stats={},
        compute_precision=ct.precision.FLOAT16,compact_main_msa=False,
        _msa_opm_weights={(prefix,i):w[0] for i,w in enumerate(weights)},
        _pair_weights={(prefix,i):w[1] for i,w in enumerate(weights)},run_evoformer_block_fused=None)
    cache=build_stack(rt,layers=2);shape=tuple(report['shape'])
    ticker.stage='compilation';start=time.perf_counter()
    stack=cache.resolver(shape,cache.identity(shape))
    report['preparation']=stack.preparation;report['preparation_s']=time.perf_counter()-start
    ticker.stage='inference'
    feed={key:np.ascontiguousarray(v,dtype=np.float16 if key in ('msa_act','pair_act') else np.float32) for key,v in entry.items()}
    out=stack.native_runner.predict(feed)
    report['native_timings']={key:out[key] for key in ('native_wall_s','stage_s','backing_matches')}
    native={key:np.array(out[key],copy=True) for key in ('msa_out','pair_out')}
    report['native_activation']={key:activation(v) for key,v in native.items()}
    np.savez(work/'native-final.npz',**native)
    records=stack.preparation['models'];stack.close();del stack,out;gc.collect()
    report['gates']['static_7_ne']=next(r for r in records if r['stage']=='msa')['rank1_7_of_7_ne_preference']
    # Independent fp32 Haiku stage oracle, on exactly fp16-rounded entries.
    ticker.stage='parity';mf=jax_msa_function();pf=jax_pair_function()
    m=feed['msa_act'].astype(np.float32);z=feed['pair_act'].astype(np.float32)
    refs=[]
    for pa in oparams:
      row,col,mt,op=map(np.asarray,mf(pa,m,feed['msa_mask'],z))
      pair=np.asarray(pf(pa,op,feed['pair_mask'])[-1])
      refs.extend([col.copy(),mt.copy(),pair.copy()]);m,z=mt,pair
    reference=dict(msa_out=m,pair_out=z)
    np.savez(work/'haiku-final.npz',**reference)
    import jax
    jax.clear_caches();del mf,pf;gc.collect()
    variants={}
    # Three independently loaded variants. NE full-loop above uses the same
    # folded GPU row_col/opm_pair graph as the matched folded GPU control.
    for variant in ('cpu32','gpu16_folded','ne16_folded'):
      dtype=np.float32 if variant=='cpu32' else np.float16
      precision=ct.precision.FLOAT32 if variant=='cpu32' else ct.precision.FLOAT16
      folded=variant.endswith('folded');directory=work/variant;directory.mkdir()
      models={};names={};vrecords=[]
      for stage in stages:
        unit=ct.ComputeUnit.CPU_ONLY if variant=='cpu32' else ct.ComputeUnit.CPU_AND_NE if variant.startswith('ne16') and stage=='msa' else ct.ComputeUnit.CPU_AND_GPU
        reuse=variant in ('gpu16_folded','ne16_folded') or (variant.endswith('manual') and stage!='msa')
        if reuse:
          rec=next(r for r in records if r['stage']==stage);compiled=rec['compiled_path'];names[stage]=set(rec['input_names'])
        else:
          ticker.stage='compilation';start=time.perf_counter()
          w=(folded_weights(*weights[0]),weights[0][1]) if folded else weights[0]
          graph=build_stage(k,n,w,stage,runtime_weights=True,precision=precision,
              io_dtype=dtype,weight_dtype=dtype,compute_units=unit,strip_unused_inputs=True,
              msa_lowering='folded' if folded and stage=='msa' else 'manual')
          names[stage]={v.name for v in graph.get_spec().description.input}
          package=directory/(stage+'.mlpackage');graph.save(str(package))
          compiled=ct.models.utils.compile_model(str(package),destination_path=str(directory/(stage+'.mlmodelc')))
          vrecords.append(dict(stage=stage,conversion_compilation_s=time.perf_counter()-start,compiled_path=compiled))
          del graph
        models[stage]=ct.models.CompiledMLModel(compiled,compute_units=unit)
      current={key:np.array(v,dtype=dtype if key in ('msa_act','pair_act') else np.float32,copy=True) for key,v in feed.items()}
      errors=[];ticker.stage='inference'
      matched_gpu_msa=None
      if variant.startswith('ne16'):
        compiled=next(r for r in records if r['stage']=='msa')['compiled_path'] if folded else str(work/'gpu16_manual/msa.mlmodelc')
        matched_gpu_msa=ct.models.CompiledMLModel(compiled,compute_units=ct.ComputeUnit.CPU_AND_GPU)
      for i,w in enumerate(weights):
        raw=folded_weights(*w) if folded else {**w[0],**w[1]}
        for j,stage in enumerate(stages):
          values={key:np.ascontiguousarray(raw[key],dtype=dtype) for key in names[stage] if key in raw}
          values.update({key:v for key,v in current.items() if key in names[stage]})
          got=models[stage].predict(values)['out']
          local={}
          if stage=='msa' and matched_gpu_msa is not None:
            gpu=matched_gpu_msa.predict(values)['out']
            local['same_input_ne_vs_gpu_relative_l2']=metric(got,gpu)
          current['pair_act' if stage=='opm_pair' else 'msa_act']=np.array(got,copy=True)
          errors.append(dict(layer=i,stage=stage,relative_l2=metric(got,refs[i*3+j]),
              activation=activation(got),**local))
      result=dict(msa_out=current['msa_act'],pair_out=current['pair_act'])
      variants[variant]=result
      report['observations'].append(dict(variant=variant,stages=errors,models=vrecords,
          final={name:metric(result[name],reference[name]) for name in reference}))
      np.savez(directory/'final.npz',**result);checkpoint()
      models.clear();del matched_gpu_msa,current,values,got;gc.collect()
    report['native_vs_stage_ne']={name:metric(native[name],variants['ne16_folded'][name]) for name in native}
    report['ne_vs_gpu16']={name:metric(native[name],variants['gpu16_folded'][name]) for name in native}
    report['gates']['cpu32_vs_haiku']=all(metric(variants['cpu32'][name],reference[name])<=.0001 for name in native)
    report['ne_vs_haiku']={name:metric(native[name],reference[name]) for name in native}
    report['gates']['native_vs_stage_ne']=all(v==0.0 for v in report['native_vs_stage_ne'].values())
    report['gates']['finite_all_routes']=all(
        np.all(np.isfinite(v)) for values in (native,*variants.values()) for v in values.values())
    # Combined factorial decision is a separate prerequisite gate.
    report['status']='PASS' if all(report['gates'].values()) else 'FAIL'
  except BaseException as exc:
    report.update(status='FAIL',error=repr(exc),traceback=traceback.format_exc());traceback.print_exc()
  finally:
    ticker.stop();gc.collect()
    report['peak_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report['memory_after']=live_memory();report['storage_after']={s:shutil.disk_usage(s)._asdict() for s in ('/','/Volumes/WD')}
    sys.stdout.flush();sys.stderr.flush()
    for fd,old in zip((1,2),saved):os.dup2(old,fd);os.close(old)
    for stream in streams:stream.close()
    report['ANECCompile_FAILED_count']=sum((work/s).read_bytes().count(b'ANECCompile() FAILED') for s in ('stdout.log','stderr.log'))
    report['gates']['compiler_clean']=report['ANECCompile_FAILED_count']==0
    if not all(report['gates'].values()):report['status']='FAIL'
    checkpoint();print(work/'report.json',flush=True)
  return 0 if report['status']=='PASS' else 1


if __name__=='__main__':raise SystemExit(main())
