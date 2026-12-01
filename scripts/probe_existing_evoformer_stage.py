"""Existing standalone GPU builders, with residual included in native output.

The full MSA/OPM and Pair fused builders lack isolated column/OPM/triangle-group
entry contracts; complete reference-1/2 benchmarks cover those fused paths.
"""
import argparse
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
from scripts.probe_resident_evoformer import PREFIX,stats,digest


def main():
  p=argparse.ArgumentParser();p.add_argument('--stage',choices=['row','msa','pt'],required=True)
  p.add_argument('--oracle',required=True);p.add_argument('--label',required=True);args=p.parse_args()
  build,_=configure()
  import numpy as np
  import coremltools as ct
  from coremltools.converters.mil import Builder as mb
  from alphafold.model import data,macos_coreml as cm
  from scripts.benchmark_macos_gfp_scale import HeartbeatTicker,parity_metrics
  from scripts.native_thermal import thermal_state
  work=build/args.label;work.mkdir(exist_ok=False)
  report=dict(status='RUNNING',arguments=dict(vars(args),mode='existing_stage'),models=[],
      production_adopted=False,engineering_acceptance='NOT_VERIFIED',
      actual_ane_utilization='UNMEASURED',native_fallback_count='UNMEASURED',energy='UNMEASURED',
      storage_before={v:shutil.disk_usage(v)._asdict() for v in ('/',str(build))},thermal_start=thermal_state(),
      source_sha256={str(f.relative_to(ROOT)):digest(f) for f in [Path(__file__),ROOT/'alphafold/model/macos_coreml.py']})
  def checkpoint():
    temp=work/'report.tmp';temp.write_text(json.dumps(report,indent=2));temp.replace(work/'report.json')
  saved=[os.dup(1),os.dup(2)];streams=[open(work/n,'w+b') for n in ('stdout.log','stderr.log')]
  sys.stdout.flush();sys.stderr.flush()
  for fd,s in zip((1,2),streams):os.dup2(s.fileno(),fd)
  ticker=HeartbeatTicker('preparing');ticker.start();checkpoint()
  try:
    oracle=Path(args.oracle);manifest=json.loads((oracle/'manifest.json').read_text())
    paths=[oracle/'entry.npz',oracle/f'layer-0-{args.stage}.npz']
    if not all(digest(f)==manifest[f.name] for f in paths):raise ValueError('Oracle hash mismatch')
    entry=np.load(paths[0]);source=np.load(paths[1]);m,z=source['msa'],source['pair']
    mask=entry['mask'];params=data.get_model_haiku_params('model_3_ptm',str(build/'gfp_inputs'))
    lp=cm._slice_layer_params(params,PREFIX,0);unit=ct.ComputeUnit.CPU_AND_GPU
    start=time.perf_counter();ticker.stage='conversion'
    if args.stage=='row':
      base=cm.build_msa_row_attention_coreml(lp,PREFIX+'/msa_row_attention_with_pair_bias',342,238,compute_units=unit)
      key='msa_act'
    else:
      base=cm.build_transition_coreml(lp,PREFIX+('/msa_transition' if args.stage=='msa' else '/pair_transition'),
          (342,238) if args.stage=='msa' else (238,238),compute_units=unit)
      key='x'
    report['initial_builder_conversion_compile_load_s']=time.perf_counter()-start
    # Existing standalone APIs return updates; include the same residual as
    # the isolated experimental stage before native output materialization.
    program=base._mil_program;f=program.functions['main']
    with f:
      result=mb.add(x=f.inputs[key],y=f.outputs[0],name='stage_out')
      f.set_outputs([result])
    start=time.perf_counter()
    model=ct.convert(program,convert_to='mlprogram',minimum_deployment_target=ct.target.macOS15,
        compute_precision=ct.precision.FLOAT16,compute_units=unit,skip_model_load=True)
    report['residual_conversion_s']=time.perf_counter()-start
    package=work/'existing.mlpackage';model.save(str(package));del base
    ticker.stage='compilation';start=time.perf_counter()
    compiled=ct.models.utils.compile_model(str(package),destination_path=str(work/'existing.mlmodelc'))
    report.update(compilation_s=time.perf_counter()-start,compiled_path=compiled)
    ticker.stage='model_loading';start=time.perf_counter();model=ct.models.CompiledMLModel(compiled,compute_units=unit)
    report['model_loading_s']=time.perf_counter()-start
    try:
      from coremltools.models.compute_plan import MLComputePlan
      from collections import Counter
      start=time.perf_counter();plan=MLComputePlan.load_from_path(compiled,compute_units=unit);counts=Counter()
      for op in plan.model_structure.program.functions['main'].block.operations:
        usage=plan.get_compute_device_usage_for_mlprogram_operation(op)
        counts[type(usage.preferred_compute_device).__name__ if usage else 'Unknown']+=1
      report.update(static_device_op_counts=dict(counts),compute_plan_load_s=time.perf_counter()-start)
    except Exception as exc:report['compute_plan_error']=repr(exc)
    pack=lambda x:np.ascontiguousarray(x.transpose(2,0,1)[None],dtype=np.float32)
    times=[];native=[];packing=[];unpacking=[];ticker.stage='inference'
    for repeat in range(6):
      start=time.perf_counter();mp,zp=pack(m),pack(z)
      feed=dict(msa_act=mp,msa_mask=mask[None,None],pair_act=zp) if args.stage=='row' else dict(x=mp if args.stage=='msa' else zp)
      packed=time.perf_counter();out=model.predict(feed);predicted=time.perf_counter()
      value=np.ascontiguousarray(next(iter(out.values()))[0].transpose(1,2,0));finished=time.perf_counter()
      times.append(finished-start);native.append(predicted-packed);packing.append(packed-start);unpacking.append(finished-predicted)
    report.update(cold_s=times[0],warm_s=stats(times[1:]),native_cold_s=native[0],native_warm_s=stats(native[1:]),
      pack_s=stats(packing[1:]),unpack_s=stats(unpacking[1:]),parity=dict(out=parity_metrics(source['out'],value)),
      timing_contract='Same final stage residual host output; no intermediate outputs',status='OBSERVED_NOT_ACCEPTED')
    return 0
  except Exception as exc:
    report.update(status='FAIL',error=repr(exc),traceback=traceback.format_exc());traceback.print_exc();return 1
  finally:
    ticker.stop();report.update(peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,thermal_end=thermal_state(),
      storage_after={v:shutil.disk_usage(v)._asdict() for v in ('/',str(build))},temp_environment={k:os.environ.get(k) for k in ('TMPDIR','TMP','TEMP')})
    sys.stdout.flush();sys.stderr.flush()
    for fd,old in zip((1,2),saved):os.dup2(old,fd);os.close(old)
    for s in streams:s.close()
    report['ANECCompile_FAILED_count']=sum((work/n).read_text(errors='replace').count('ANECCompile() FAILED') for n in ('stdout.log','stderr.log'))
    report['rss_within_16gib']=report['peak_rss_bytes']<16*1024**3;checkpoint();print(work/'report.json',flush=True)

if __name__=='__main__':raise SystemExit(main())
