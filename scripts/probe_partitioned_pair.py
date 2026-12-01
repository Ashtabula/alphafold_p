"""Isolated complete Pair stack with explicit precision boundaries; never dispatched by RunModel."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--units', choices=['CPU_AND_NE', 'CPU_AND_GPU', 'ALL'], required=True)
  p.add_argument('--label', required=True)
  p.add_argument('--capture-dir', required=True)
  args = p.parse_args()
  build = Path(os.environ['LOOP_BUILD_ROOT'])
  work = build / args.label
  work.mkdir(exist_ok=False)
  for key, name in (('TMPDIR','tmp'),('TMP','tmp'),('TEMP','tmp'),('XDG_CACHE_HOME','cache'),('MPLCONFIGDIR','matplotlib')):
    (build/name).mkdir(exist_ok=True)
    os.environ[key] = str(build/name)
  import coremltools as ct
  import numpy as np
  from alphafold.model import data, macos_coreml as cm, macos_coreml_pair as cp
  from scripts.benchmark_macos_gfp_scale import HeartbeatTicker, parity_metrics
  from scripts.native_thermal import thermal_state
  from scripts.probe_complete_pair import jax_pair_function
  ticker = HeartbeatTicker('preparing')
  ticker.start()
  saved = (os.dup(1), os.dup(2))
  streams = [open(work/name,'w+b') for name in ('stdout.log','stderr.log')]
  for fd,stream in zip((1,2),streams):
    os.dup2(stream.fileno(),fd)
  storage = lambda: {v:shutil.disk_usage(v)._asdict() for v in ('/',str(work))}
  report = dict(status='RUNNING', compute_units=args.units, architecture='tmo,tmi(fp32) then tas,tae,pt(fp16)',
    production_adopted=False, engineering_acceptance='NOT_VERIFIED', partitions=[],
    actual_ane_runtime_utilization='UNAVAILABLE; assignment is not execution proof',
    native_fallback_count='UNAVAILABLE', energy_power='UNAVAILABLE',
    storage_before=storage(), thermal_state_start=thermal_state(),
    source_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in
      ('alphafold/model/macos_coreml_pair.py','scripts/probe_partitioned_pair.py')})
  def checkpoint():
    tmp=work/'report.tmp'
    tmp.write_text(json.dumps(report,indent=2))
    tmp.replace(work/'report.json')
  try:
    capture=Path(args.capture_dir)/'first-evoformer-tensors.npz'
    arrays=np.load(capture)
    z,mask=[np.array(arrays[k],np.float32,copy=True) for k in ('pair_act','pair_mask')]
    report.update(capture_path=str(capture),capture_sha256=hashlib.sha256(capture.read_bytes()).hexdigest())
    start=time.perf_counter()
    params=data.get_model_haiku_params('model_3_ptm',str(build/'gfp_inputs'))
    prefix='alphafold/alphafold_iteration/evoformer/evoformer_iteration'
    lp=cm._slice_layer_params(params,prefix,0)
    weights=cm.extract_pair_stack_weights(lp,prefix)
    oracle_params={k[len(prefix)+1:]:v for k,v in lp.items() if k.startswith(prefix+'/')}
    report['input_weight_preparation_s']=time.perf_counter()-start
    ticker.stage='compilation'
    start=time.perf_counter()
    oracle=jax_pair_function()
    refs=tuple(np.asarray(a) for a in oracle(oracle_params,z,mask))
    report['jax_compile_cold_s']=time.perf_counter()-start
    np.savez(work/'jax-stages.npz',**dict(zip(cp.STAGES,refs)))
    models=[]
    units=getattr(ct.ComputeUnit,args.units)
    for number,(stages,precision) in enumerate(((('tmo','tmi'),ct.precision.FLOAT32),(('tas','tae','pt'),ct.precision.FLOAT16))):
      item=dict(stages=stages,precision=str(precision),storage_before=storage())
      report['partitions'].append(item)
      ticker.stage='conversion'
      start=time.perf_counter()
      model=cp.build_pair_stack_nchw(z.shape[0],weights,stages=stages,precision=precision,
        compute_units=units,skip_model_load=True)
      item['conversion_s']=time.perf_counter()-start
      package=work/f'partition{number}.mlpackage'
      model.save(str(package))
      ticker.stage='compilation'
      start=time.perf_counter()
      compiled=ct.models.utils.compile_model(str(package),destination_path=str(work/f'partition{number}.mlmodelc'))
      item.update(compilation_s=time.perf_counter()-start,compiled_path=compiled,package_path=str(package))
      ticker.stage='model_loading'
      start=time.perf_counter()
      model=ct.models.CompiledMLModel(compiled,compute_units=units)
      item['loading_s']=time.perf_counter()-start
      models.append(model)
      try:
        from coremltools.models.compute_plan import MLComputePlan
        plan=MLComputePlan.load_from_path(compiled,compute_units=units)
        ops=[]
        for op in plan.model_structure.program.functions['main'].block.operations:
          usage=plan.get_compute_device_usage_for_mlprogram_operation(op)
          ops.append(dict(op=op.operator_name,device=type(usage.preferred_compute_device).__name__ if usage else 'Unknown'))
        item['compute_plan']=dict(assignment_only=True,ops=ops,
          device_op_counts={d:sum(o['device']==d for o in ops) for d in {o['device'] for o in ops}})
      except Exception as exc:
        item['compute_plan_unavailable']=repr(exc)
      item['storage_after']=storage()
      checkpoint()
    ticker.stage='inference'
    repeats=[]
    start=time.perf_counter()
    initial=np.array(z.transpose(2,0,1)[None],copy=True,order='C')
    mask4=np.array(mask[None,None],copy=True,order='C')
    report['input_layout_preparation_s']=time.perf_counter()-start
    report['timing_scope']='Cold/warm totals begin from packed NCHW input; initial layout preparation reported separately'
    for repeat in range(4):
      start=time.perf_counter()
      x=initial
      copies,timings=[],[]
      for number,model in enumerate(models):
        t=time.perf_counter()
        feed=dict(pair_act=cm._as_c_f32(x),pair_mask=cm._as_c_f32(mask4))
        copies.append(time.perf_counter()-t)
        t=time.perf_counter()
        output=model.predict(feed)
        timings.append(time.perf_counter()-t)
        x=np.asarray(output['tmi' if number==0 else 'out'])
        if number==0:
          intermediate=x[0].transpose(1,2,0)
      repeats.append(dict(total_s=time.perf_counter()-start,python_copy_s=copies,partition_predict_s=timings))
    final=x[0].transpose(1,2,0)
    np.savez(work/'partitioned-stages.npz',tmi=intermediate,pt=final)
    report.update(repeats=repeats,cold_s=repeats[0]['total_s'],warm_median_s=float(np.median([r['total_s'] for r in repeats[1:]])),
      parity_vs_jax={'tmi':parity_metrics(refs[1],intermediate),'pt':parity_metrics(refs[-1],final)},
      device_copies='Native device transfer included in predict; explicit Python copies measured separately')
    suffix={'CPU_AND_NE':'ne','CPU_AND_GPU':'gpu','ALL':'all'}[args.units]
    prior=build/f'cycle4-pair-final-{suffix}'
    baseline=np.load(prior/'existing_fused-stages.npz')['pt']
    report['parity_vs_preserved_fused']=parity_metrics(baseline,final)
    report['preserved_fused_report']=str(prior/'report.json')
    report['status']='OBSERVED_NOT_ACCEPTED'
    return 0
  except Exception as exc:
    report.update(status='FAIL',error=repr(exc),failed_stage=ticker.stage)
    raise
  finally:
    ticker.stop()
    report.update(storage_after=storage(),thermal_state_end=thermal_state(),peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    sys.stdout.flush()
    sys.stderr.flush()
    report['native_ane_compile_failed_occurrences']=0
    for stream in streams:
      stream.flush()
      stream.seek(0)
      report['native_ane_compile_failed_occurrences']+=stream.read().count(b'ANECCompile() FAILED')
    checkpoint()
    for fd,original in zip((1,2),saved):
      os.dup2(original,fd)
      os.close(original)
    for stream in streams:
      stream.close()
    print(work/'report.json',flush=True)


if __name__=='__main__':
  raise SystemExit(main())
