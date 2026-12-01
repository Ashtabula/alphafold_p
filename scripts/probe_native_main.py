"""Bounded authentic Main3 native handoff candidate; no archived baseline runs."""
import argparse
from collections import Counter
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
from scripts.prepare_native_main import ARCHIVE,digest

def main():
  p=argparse.ArgumentParser();p.add_argument('--label',required=True)
  p.add_argument('--gpu',action='store_true');p.add_argument('--hints',action='store_true')
  p.add_argument('--low-precision',action='store_true');p.add_argument('--backings',action='store_true')
  p.add_argument('--lowering',choices=['manual','native','folded','folded_2d','folded_transpose'],default='manual')
  p.add_argument('--reuse',help='Reuse exact candidate compiled models, changing only native load settings')
  p.add_argument('--reuse-common',help='Reuse unchanged candidate row_col/opm_pair only')
  a=p.parse_args();build,_=configure();native=build/'native-main'
  gate=json.loads((native/'build-gate.json').read_text())
  if gate['status']!='PASS' or not all(gate['gates'].values()) or digest(Path(gate['binary']))!=gate['binary_sha256']:raise ValueError('Native build integrity failed')
  sys.path.insert(0,str(native/'site'))
  import numpy as np
  import coremltools as ct
  from coremltools.libcoremlpython import _NativeMainStack
  from alphafold.model import data,macos_coreml as cm,macos_coreml_msa as mm,macos_coreml_heterogeneous as h
  from scripts.probe_resident_evoformer import PREFIX,stats
  from scripts.benchmark_macos_gfp_scale import HeartbeatTicker,parity_metrics
  from scripts.native_thermal import thermal_state
  work=build/a.label;work.mkdir(exist_ok=False)
  report=dict(status='RUNNING',arguments=vars(a),models=[],binary_sha256=gate['binary_sha256'],
      source_sha256={str(f.relative_to(ROOT)):digest(f) for f in (Path(__file__),ROOT/'alphafold/model/macos_coreml_heterogeneous.py',ROOT/'scripts/native_main_stack.inc')},
      compute_plan_contract='Static preferred assignment only',actual_ane_utilization='UNMEASURED',native_fallback_count='UNMEASURED',energy='UNMEASURED',python_fallbacks=0,
      thermal_start=thermal_state(),storage_before={v:shutil.disk_usage(v)._asdict() for v in ('/',str(build))},engineering_acceptance='NOT_VERIFIED',
      timing_contract='Float32 host entry/exit including NumPy casts and native owned entry allocation; separate prediction-only timers',
      historical_comparison='Noncontemporaneous; archived sum of per-stage medians 147.382 ms/layer and NE MSA advantage 10.056 ms/layer')
  def checkpoint():
    tmp=work/'report.tmp';tmp.write_text(json.dumps(report,indent=2));tmp.replace(work/'report.json')
  saved=[os.dup(1),os.dup(2)];streams=[open(work/n,'w+b') for n in ('stdout.log','stderr.log')]
  sys.stdout.flush();sys.stderr.flush()
  for fd,s in zip((1,2),streams):os.dup2(s.fileno(),fd)
  ticker=HeartbeatTicker('preparing');ticker.start();checkpoint()
  try:
    oracle=ARCHIVE/'parity-c3-oracle';manifest=json.loads((oracle/'manifest.json').read_text())
    if digest(oracle/'manifest.json')!='8c98cb461f0c9168dd8a914677683fdd0aa035b096d6493c021ec6e0efbe1dd6' or not all(digest(oracle/n)==sha for n,sha in manifest.items()):raise ValueError('Oracle changed')
    report['oracle_manifest_sha256']=digest(oracle/'manifest.json')
    entry=np.load(oracle/'entry.npz');expected=np.load(oracle/'final-2.npz')
    original={k:np.array(entry[v],copy=True) for k,v in [('msa_act','msa'),('pair_act','pair'),('msa_mask','mask'),('pair_mask','pmask')]}
    before={k:v.copy() for k,v in original.items()}
    if digest(ARCHIVE/'gfp_inputs/params/params_model_3_ptm.npz')!='b53a724294cdd46a45d530b306bced8e429ffee74a4f9a2a897551b30966c415':raise ValueError('Weights changed')
    params=data.get_model_haiku_params('model_3_ptm',str(ARCHIVE/'gfp_inputs'));weights=[]
    for i in range(2):
      lp=cm._slice_layer_params(params,PREFIX,i)
      mw=mm.flat_weights(lp,PREFIX);mw['op_ow']=mw.pop('op_o_w');mw['op_ob']=mw.pop('op_o_b');pw=cm.extract_pair_stack_weights(lp,PREFIX)
      if a.lowering.startswith('folded'):
        # Fold in float32 BEFORE fp16 staging; original scientific weights stay untouched.
        w=np.asarray(mw['mt_t1_w'],np.float32)
        mw['mt_t1_b']=np.asarray(mw['mt_t1_b'],np.float32)+np.asarray(mw['mt_ln_b'],np.float32).reshape(-1)@w
        mw['mt_t1_w']=np.asarray(mw['mt_ln_s'],np.float32).reshape(-1,1)*w
      weights.append(({k:np.ascontiguousarray(v,dtype=np.float16) for k,v in mw.items()},
                      {k:np.ascontiguousarray(v,dtype=np.float16) for k,v in pw.items()}))
    stages=('row_col','msa','opm_pair');paths=[];names=[]
    reuse=json.loads(Path(a.reuse).read_text()) if a.reuse else None
    common=json.loads(Path(a.reuse_common).read_text()) if a.reuse_common else None
    if reuse and reuse['arguments']['lowering']!=a.lowering:raise ValueError('Cannot reuse different lowering')
    for stage in stages:
      unit=ct.ComputeUnit.CPU_AND_NE if stage=='msa' and not a.gpu else ct.ComputeUnit.CPU_AND_GPU
      selected=reuse or (common if stage!='msa' else None)
      if selected:
        item=dict(next(v for v in selected['models'] if v['stage']==stage));compiled=item['compiled_path'];item['reused_from']=a.reuse or a.reuse_common
      else:
        ticker.stage='conversion';start=time.perf_counter()
        model=h.build_stage(342,238,weights[0],stage,runtime_weights=True,io_dtype=np.float16,weight_dtype=np.float16,
          compute_units=unit,strip_unused_inputs=True,msa_lowering=a.lowering if stage=='msa' else 'manual')
        item=dict(stage=stage,conversion_s=time.perf_counter()-start,input_names=[v.name for v in model.get_spec().description.input],
          mil_op_counts=dict(Counter(op.op_type for op in model._mil_program.functions['main'].operations)))
        package=work/f'{stage}.mlpackage';model.save(str(package));ticker.stage='compilation';start=time.perf_counter()
        compiled=ct.models.utils.compile_model(str(package),destination_path=str(work/f'{stage}.mlmodelc'))
        item.update(compiled_path=compiled,compilation_s=time.perf_counter()-start)
      from coremltools.models.compute_plan import MLComputePlan
      ticker.stage='model_loading';plan=MLComputePlan.load_from_path(compiled,compute_units=unit);ops=[]
      for op in plan.model_structure.program.functions['main'].block.operations:
        usage=plan.get_compute_device_usage_for_mlprogram_operation(op)
        ops.append(dict(op=op.operator_name,preferred=type(usage.preferred_compute_device).__name__ if usage else 'Unknown'))
      item.update(units=str(unit),compute_plan=ops,typed_device_op_counts=dict(Counter(v['preferred'] for v in ops if v['op'] not in ('const','identity'))))
      report['models'].append(item);paths.append(compiled);names.append(set(item['input_names']));checkpoint()
    staged=[[{k:v for k,v in {**mw,**pw}.items() if k in ns} for ns in names] for mw,pw in weights]
    start=time.perf_counter();runner=_NativeMainStack(paths,staged,a.gpu,a.hints,a.low_precision,a.backings)
    report['native_load_and_weight_prewrap_s']=time.perf_counter()-start
    samples=[];first=None;held=None;thermals=[]
    ticker.stage='inference'
    for repeat in range(6):
      start=time.perf_counter()
      feed={k:np.ascontiguousarray(v,dtype=np.float16 if k in ('msa_act','pair_act') else np.float32) for k,v in original.items()}
      packed=time.perf_counter();out=runner.predict(feed);predicted=time.perf_counter()
      result={k:np.array(out[k],dtype=np.float32,copy=True) for k in ('msa_out','pair_out')};end=time.perf_counter()
      samples.append(dict(total_s=end-start,pack_s=packed-start,bridge_s=predicted-packed,unpack_s=end-predicted,
        native_wall_s=out['native_wall_s'],stage_s=out['stage_s'],backing_matches=out.get('backing_matches',0)))
      if first is None:first={k:v.copy() for k,v in result.items()};held={k:out[k] for k in result}
      thermals.append(thermal_state());report.update(samples=samples,thermals=thermals);checkpoint()
    report['parity']={k:parity_metrics(expected['msa' if k=='msa_out' else 'pair'],v) for k,v in result.items()}
    # Owned output survives later calls, has no alias to entry or another call.
    report['lifetime_nonaliasing']=all(np.array_equal(held[k],first[k].astype(held[k].dtype)) and not np.shares_memory(held[k],out[k]) for k in first)
    report['input_unchanged']=all(np.array_equal(before[k],original[k]) for k in original)
    try:runner.predict(feed,2);report['injected_error_raised']=False
    except RuntimeError:report['injected_error_raised']=True
    report['injection_preserves_entry']=all(np.array_equal(before[k],original[k]) for k in original)
    # Reusable runner recovers on the next transaction from the untouched entry.
    recovered=runner.predict(feed)
    report['post_error_recovery']=all(np.array_equal(recovered[k],out[k]) for k in first)
    report.update(status='OBSERVED_NOT_ACCEPTED',cold_s=samples[0]['total_s'],warm_s=stats([s['total_s'] for s in samples[1:]]),
      native_warm_s=stats([s['native_wall_s'] for s in samples[1:]]),
      warm_stage_s={stage:stats([s['stage_s'][j] for s in samples[1:] for j in (i,i+3)]) for i,stage in enumerate(stages)})
    np.savez(work/'candidate-final.npz',**result)
  except BaseException as exc:report.update(status='FAIL',error=repr(exc),traceback=traceback.format_exc());traceback.print_exc()
  finally:
    ticker.stop();report.update(thermal_end=thermal_state(),peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
      storage_after={v:shutil.disk_usage(v)._asdict() for v in ('/',str(build))})
    sys.stdout.flush();sys.stderr.flush()
    for fd,old in zip((1,2),saved):os.dup2(old,fd);os.close(old)
    for s in streams:s.close()
    report['ANECCompile_FAILED_count']=sum((work/n).read_text(errors='replace').count('ANECCompile() FAILED') for n in ('stdout.log','stderr.log'))
    report['rss_within_16gib']=report['peak_rss_bytes']<16*1024**3;checkpoint();print(work/'report.json')
  return 1 if report['status']=='FAIL' else 0
if __name__=='__main__':raise SystemExit(main())
