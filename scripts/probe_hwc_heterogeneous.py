"""Serial isolated-process HWC stages and heterogeneous Main-layer probe."""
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
from scripts.probe_resident_evoformer import PREFIX,stats,digest


def main():
  p=argparse.ArgumentParser()
  p.add_argument('--stage',choices=['row','col','msa','opm','msa_opm','tri_mul','tri_attn','pt'])
  p.add_argument('--backend',choices=['hwc','nchw','hybrid','gpu_ablation'],default='hwc')
  p.add_argument('--units',choices=['CPU_AND_NE','CPU_AND_GPU'],default='CPU_AND_GPU')
  p.add_argument('--layers',type=int,choices=[1,2],default=1)
  p.add_argument('--row-chunk',type=int);p.add_argument('--col-chunk',type=int)
  p.add_argument('--runtime-weights',action='store_true')
  p.add_argument('--oracle',required=True);p.add_argument('--label',required=True)
  args=p.parse_args();build,_=configure()
  import numpy as np
  import coremltools as ct
  from alphafold.model import data,macos_coreml as cm,macos_coreml_pair as cp
  from alphafold.model import macos_coreml_heterogeneous as h
  from scripts.benchmark_macos_gfp_scale import HeartbeatTicker,parity_metrics
  from scripts.native_thermal import thermal_state
  work=build/args.label;work.mkdir(exist_ok=False)
  report=dict(status='RUNNING',arguments=vars(args),models=[],production_adopted=False,
      engineering_acceptance='NOT_VERIFIED',actual_ane_utilization='UNMEASURED',
      native_fallback_count='UNMEASURED',energy='UNMEASURED',
      compute_plan_contract='Static preferred assignment, not runtime utilization',
      apple_managed_internal_writes='UNMEASURED; explicit compiled paths and TMP are task-local',
      storage_before={v:shutil.disk_usage(v)._asdict() for v in ('/',str(build))},thermal_start=thermal_state(),
      source_sha256={str(f.relative_to(ROOT)):digest(f) for f in
        [Path(__file__),ROOT/'alphafold/model/macos_coreml_heterogeneous.py',ROOT/'alphafold/model/macos_coreml_resident.py']})
  def checkpoint():
    temp=work/'report.tmp';temp.write_text(json.dumps(report,indent=2));temp.replace(work/'report.json')
  saved=[os.dup(1),os.dup(2)];streams=[open(work/n,'w+b') for n in ('stdout.log','stderr.log')]
  sys.stdout.flush();sys.stderr.flush()
  for fd,s in zip((1,2),streams):os.dup2(s.fileno(),fd)
  ticker=HeartbeatTicker('preparing');ticker.start();checkpoint()
  try:
    oracle=Path(args.oracle);manifest=json.loads((oracle/'manifest.json').read_text())
    required=['entry.npz',f'final-{args.layers}.npz']
    if args.stage:required.append(f'layer-0-{"msa" if args.stage=="msa_opm" else args.stage}.npz')
    if not all(digest(oracle/n)==manifest[n] for n in required):raise ValueError('Oracle hash mismatch')
    report['oracle_manifest_sha256']=digest(oracle/'manifest.json')
    entry=np.load(oracle/'entry.npz');mask,pmask=entry['mask'],entry['pmask']
    source=np.load(oracle/required[-1]) if args.stage else entry
    m,z=source['msa'],source['pair']
    if args.stage=='msa_opm':
      target=np.load(oracle/'layer-0-opm.npz');expected=dict(msa_out=target['msa'],pair_out=target['out'])
    elif args.stage:expected=dict(out=source['out'])
    else:
      final=np.load(oracle/f'final-{args.layers}.npz');expected=dict(msa_out=final['msa'],pair_out=final['pair'])
    params=data.get_model_haiku_params('model_3_ptm',str(build/'gfp_inputs'))
    models=[]
    for i in range(args.layers):
      lp=cm._slice_layer_params(params,PREFIX,i)
      mw=cm.extract_msa_opm_weights(lp,PREFIX);pw=cm.extract_pair_stack_weights(lp,PREFIX)
      stages=[args.stage] if args.stage else ['row_col','msa_opm_tri_mul','tri_attn','pt']
      for stage in stages:
        backend=args.backend
        unit=getattr(ct.ComputeUnit,args.units)
        if backend in ('hybrid','gpu_ablation'):
          backend='hwc' if stage in ('row_col','tri_attn') else 'nchw'
          unit=ct.ComputeUnit.CPU_AND_NE if args.backend=='hybrid' and backend=='nchw' else ct.ComputeUnit.CPU_AND_GPU
        ticker.stage='conversion';start=time.perf_counter()
        rw=args.runtime_weights or args.backend in ('hybrid','gpu_ablation') and backend=='hwc'
        model=h.build_stage(342,238,(mw,pw),stage,backend=backend,row_chunk=args.row_chunk,
            col_chunk=args.col_chunk,runtime_weights=rw,compute_units=unit)
        item=dict(layer=i,stage=stage,backend=backend,units=str(unit),conversion_s=time.perf_counter()-start)
        report['models'].append(item)
        program=model._mil_program
        item['mil_op_counts']=dict(Counter(op.op_type for op in program.functions['main'].operations))
        item['max_mil_rank']=max(v.rank for op in program.functions['main'].operations for v in op.outputs)
        package=work/f'layer-{i}-{stage}.mlpackage';model.save(str(package))
        ticker.stage='compilation';start=time.perf_counter()
        compiled=ct.models.utils.compile_model(str(package),destination_path=str(work/f'layer-{i}-{stage}.mlmodelc'))
        item.update(compilation_s=time.perf_counter()-start,compiled_path=compiled)
        ticker.stage='model_loading';start=time.perf_counter();model=ct.models.CompiledMLModel(compiled,compute_units=unit)
        item['model_loading_s']=time.perf_counter()-start;checkpoint()
        try:
          from coremltools.models.compute_plan import MLComputePlan
          start=time.perf_counter();plan=MLComputePlan.load_from_path(compiled,compute_units=unit);counts=Counter();ops=[]
          for op in plan.model_structure.program.functions['main'].block.operations:
            usage=plan.get_compute_device_usage_for_mlprogram_operation(op)
            device=type(usage.preferred_compute_device).__name__ if usage else 'Unknown'
            counts[device]+=1;ops.append(dict(op=op.operator_name,preferred=device))
          item.update(static_device_op_counts=dict(counts),compute_plan=ops,compute_plan_load_s=time.perf_counter()-start)
        except Exception as exc:item['compute_plan_error']=repr(exc)
        runtime={}
        if rw:
          if backend=='nchw':
            mw=dict(mw);mw['op_o_w']=mw.pop('op_ow');mw['op_o_b']=mw.pop('op_ob')
            runtime={**cp.nchw_weights(mw),**cp.nchw_weights(pw)}
          else:runtime={**mw,**pw}
          names={v.name for v in ct.models.utils.load_spec(str(package/'Data/com.apple.CoreML/model.mlmodel')).description.input}
          runtime={k:v for k,v in runtime.items() if k in names}
        models.append((stage,model,runtime));checkpoint()
    def predict(feed):
      current=dict(feed)
      for stage,model,runtime in models:
        out=model.predict({**current,**runtime})
        if stage in ('msa_opm','msa_opm_tri_mul'):current.update(msa_act=out['msa_out'],pair_act=out['pair_out'])
        else:current['msa_act' if stage in ('row','col','row_col','msa') else 'pair_act']=out['out']
      return out if args.stage else dict(msa_out=current['msa_act'],pair_out=current['pair_act'])
    ticker.stage='inference';times=[];native=[];packing=[];unpacking=[]
    for repeat in range(6):
      start=time.perf_counter()
      feed=dict(msa_act=np.ascontiguousarray(m),msa_mask=np.ascontiguousarray(mask),
          pair_act=np.ascontiguousarray(z),pair_mask=np.ascontiguousarray(pmask))
      packed=time.perf_counter();out=predict(feed);predicted=time.perf_counter()
      result={k:np.ascontiguousarray(v) for k,v in out.items()};finished=time.perf_counter()
      times.append(finished-start);native.append(predicted-packed);packing.append(packed-start);unpacking.append(finished-predicted)
      report['completed_predictions']=repeat+1;checkpoint()
    report.update(cold_s=times[0],warm_s=stats(times[1:]),native_cold_s=native[0],native_warm_s=stats(native[1:]),
      pack_s=stats(packing[1:]),unpack_s=stats(unpacking[1:]),
      parity={k:parity_metrics(expected[k],result[k]) for k in expected},
      timing_contract='Raw HWC float32 entry to identical final residual host outputs; no NumPy transpose; transfers included in native',
      status='OBSERVED_NOT_ACCEPTED')
    np.savez(work/'candidate-final.npz',**result)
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
