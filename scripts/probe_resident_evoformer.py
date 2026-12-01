"""Serial isolated complete-layer reference and static resident diagnostics.

Timing exports only final msa_out/pair_out. Intermediate diagnostics are a
separate graph and never count as equal-contract speed evidence.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import statistics
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure

PREFIX='alphafold/alphafold_iteration/evoformer/evoformer_iteration'

def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def stats(samples):
  return dict(samples=samples,median=statistics.median(samples),min=min(samples),
              max=max(samples),stdev=statistics.stdev(samples) if len(samples)>1 else 0)

def main():
  p=argparse.ArgumentParser()
  p.add_argument('--mode',choices=['reference','resident','diagnostic'],required=True)
  p.add_argument('--units',choices=['CPU_AND_NE','ALL','CPU_AND_GPU'],required=True)
  p.add_argument('--layers',type=int,choices=[1,2],default=2)
  p.add_argument('--norm',choices=['native','legacy'],default='native')
  p.add_argument('--attention',choices=['sdpa','sdpa_batched','explicit'],default='explicit')
  p.add_argument('--precision',choices=['fp16','fp32'],default='fp16')
  p.add_argument('--capture',required=True)
  p.add_argument('--label',required=True)
  args=p.parse_args()
  build,_=configure()
  import numpy as np
  import coremltools as ct
  from alphafold.model import data, macos_coreml as cm, macos_coreml_msa as mm
  from alphafold.model import macos_coreml_resident as resident
  from scripts.probe_complete_msa import jax_msa_function
  from scripts.probe_complete_pair import jax_pair_function
  from scripts.benchmark_macos_gfp_scale import HeartbeatTicker,parity_metrics
  from scripts.native_thermal import thermal_state
  work=build/args.label
  work.mkdir(exist_ok=False)
  report=dict(status='RUNNING',arguments=vars(args),production_adopted=False,
      engineering_acceptance='NOT_VERIFIED',results={},
      actual_ane_utilization='UNMEASURED',native_fallback_count='UNMEASURED',energy='UNMEASURED',
      compute_plan_contract='Static preferred/supported device assignment; not actual utilization',
      timing_contract='Final msa_out and pair_out only; packing/unpacking measured separately',
      storage_before={v:shutil.disk_usage(v)._asdict() for v in ('/',str(build))},
      thermal_start=thermal_state(),source_sha256={str(f.relative_to(ROOT)):digest(f)
          for f in [Path(__file__),ROOT/'alphafold/model/macos_coreml_resident.py']})
  def checkpoint():
    temp=work/'report.tmp';temp.write_text(json.dumps(report,indent=2));temp.replace(work/'report.json')
  saved=[os.dup(1),os.dup(2)]
  streams=[open(work/name,'w+b') for name in ('stdout.log','stderr.log')]
  sys.stdout.flush();sys.stderr.flush()
  for fd,stream in zip((1,2),streams):os.dup2(stream.fileno(),fd)
  ticker=HeartbeatTicker('preparing');ticker.start()
  checkpoint()
  try:
    capture=Path(args.capture)
    saved_layers=[np.load(capture/f'main-layer-{i}.npz') for i in range(2)]
    source=json.loads((capture/'report.json').read_text())
    report['capture_source']={k:source.get(k) for k in ('seed','model','recycles','msa_sha256',
        'msa_raw_rows','msa_unique_rows','fallback_counts','status')}
    report['capture_sha256']={str(capture/f'main-layer-{i}.npz'):digest(capture/f'main-layer-{i}.npz') for i in range(2)}
    a=saved_layers[0]
    msa,mask,pair,pmask=[np.array(a[k],dtype=np.float32,copy=True) for k in ('msa_act','msa_mask','pair_act','pair_mask')]
    gates=dict(authentic_shape=msa.shape==(342,238,256) and pair.shape==(238,238,128),
        msa_identity=source['msa_sha256']=='880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94',
        layers_chain_exact=bool(np.array_equal(a['msa_out'],saved_layers[1]['msa_act']) and
                               np.array_equal(a['pair_out'],saved_layers[1]['pair_act'])),
        restoration_exact=all(np.array_equal(x['msa_out'][x['inverse']],x['full_msa_out']) for x in saved_layers))
    report['input_gates']=gates
    if not all(gates.values()):raise ValueError('Capture invariant failed')
    params=data.get_model_haiku_params('model_3_ptm',str(build/'gfp_inputs'))
    layers=[];oparams=[]
    for i in range(args.layers):
      lp=cm._slice_layer_params(params,PREFIX,i)
      layers.append((mm.flat_weights(lp,PREFIX),cm.extract_pair_stack_weights(lp,PREFIX)))
      oparams.append({k[len(PREFIX)+1:]:v for k,v in lp.items() if k.startswith(PREFIX+'/')})
    # Independent actual Haiku modules; sequential complete layers, starting
    # from the same authentic entry, with no Core ML activation substitutions.
    mf=jax_msa_function();pf=jax_pair_function()
    start=time.perf_counter();om,oz=msa,pair;oracle=[]
    for i,pa in enumerate(oparams):
      row,col,om,op=tuple(np.asarray(v) for v in mf(pa,om,mask,oz))
      pairs=tuple(np.asarray(v) for v in pf(pa,op,pmask));oz=pairs[-1]
      oracle.append([row,col,om,op,*pairs])
    report['haiku_compile_and_cold_s']=time.perf_counter()-start
    report['captured_gpu_vs_haiku']=[dict(layer=i,msa=parity_metrics(oracle[i][2],saved_layers[i]['msa_out']),
        pair=parity_metrics(oracle[i][-1],saved_layers[i]['pair_out'])) for i in range(args.layers)]
    np.savez(work/'haiku-final.npz',msa_out=om,pair_out=oz)
    units=getattr(ct.ComputeUnit,args.units)
    precision=getattr(ct.precision,'FLOAT16' if args.precision=='fp16' else 'FLOAT32')
    if args.mode=='reference':
      ticker.stage='compilation'
      start=time.perf_counter()
      rt=cm.CoreMLHybridRuntime(precision=args.precision,compute_units=args.units,
          enabled_subgraphs=('evoformer_block_fused',),work_dir=work/'reference')
      rt.prepare(params,num_res=238,num_seq=342,num_evoformer_blocks=args.layers)
      report.update(prepare_compile_load_s=time.perf_counter()-start,compile_stats=rt.compile_stats,
                    compute_plans=rt.compute_plans)
      def predict():
        m,z=msa,pair
        for i in range(args.layers):m,z=rt.run_evoformer_block_fused(PREFIX,i,m,mask,z,pmask)
        return dict(msa_out=m,pair_out=z)
      timings=[]
      ticker.stage='inference'
      for i in range(6):
        start=time.perf_counter();out=predict();timings.append(time.perf_counter()-start)
      report.update(cold_s=timings[0],warm_s=stats(timings[1:]),
          python_fallback_counts=rt.fallback_counts,
          parity=dict(msa=parity_metrics(om,out['msa_out']),pair=parity_metrics(oz,out['pair_out'])),
          packing_contract='Included in runtime call: identical final host arrays; no diagnostic outputs')
      rt.close()
    else:
      ticker.stage='conversion';start=time.perf_counter()
      model=resident.build_resident(342,238,layers,norm=args.norm,attention=args.attention,
          precision=precision,compute_units=units,expose_stages=args.mode=='diagnostic')
      report['conversion_s']=time.perf_counter()-start
      output_names=[v.name for v in model.get_spec().description.output]
      report['max_mil_rank']=max(v.rank for op in model._mil_program.functions['main'].operations for v in op.outputs)
      package=work/'resident.mlpackage';model.save(str(package))
      ticker.stage='compilation';start=time.perf_counter()
      compiled=ct.models.utils.compile_model(str(package),destination_path=str(work/'resident.mlmodelc'))
      report.update(compilation_s=time.perf_counter()-start,compiled_path=compiled)
      ticker.stage='model_loading';start=time.perf_counter()
      model=ct.models.CompiledMLModel(compiled,compute_units=units)
      report['model_loading_s']=time.perf_counter()-start
      checkpoint()
      plan_start=time.perf_counter()
      try:
        from coremltools.models.compute_plan import MLComputePlan
        plan=MLComputePlan.load_from_path(compiled,compute_units=units)
        ops=[]
        for op in plan.model_structure.program.functions['main'].block.operations:
          usage=plan.get_compute_device_usage_for_mlprogram_operation(op)
          ops.append(dict(index=len(ops),op=op.operator_name,outputs=[v.name for v in op.outputs],
              preferred=type(usage.preferred_compute_device).__name__ if usage else None,
              supported=[type(d).__name__ for d in usage.supported_compute_devices] if usage else []))
        report['compute_plan']=ops
      except Exception as exc:report['compute_plan_error']=repr(exc)
      report['compute_plan_load_s']=time.perf_counter()-plan_start
      checkpoint()
      pack=lambda x:np.ascontiguousarray(x.transpose(2,0,1)[None],dtype=np.float32)
      unpack=lambda x:np.ascontiguousarray(x[0].transpose(1,2,0))
      ticker.stage='inference';timings=[];native=[];packing=[];unpacking=[]
      for i in range(6):
        start=time.perf_counter()
        feed=dict(msa_act=pack(msa),msa_mask=mask[None,None],pair_act=pack(pair),pair_mask=pmask[None,None])
        packed=time.perf_counter()
        out=model.predict(feed)
        predicted=time.perf_counter()
        result={k:unpack(v) for k,v in out.items()}
        finished=time.perf_counter()
        packing.append(packed-start);native.append(predicted-packed)
        unpacking.append(finished-predicted);timings.append(finished-start)
        report['completed_predictions']=i+1;checkpoint()
      report.update(cold_s=timings[0],warm_s=stats(timings[1:]),
          native_cold_s=native[0],native_warm_s=stats(native[1:]),
          layout_pack_s=stats(packing[1:]),layout_unpack_s=stats(unpacking[1:]),
          parity=dict(msa=parity_metrics(om,result['msa_out']),pair=parity_metrics(oz,result['pair_out'])),
          python_fallback_counts={},returned_outputs=list(result))
      np.savez(work/'candidate-final.npz',msa_out=result['msa_out'],pair_out=result['pair_out'])
      if args.mode=='diagnostic':
        expected=[v for row in oracle for v in row]
        # MIL output names follow their SSA names and are retained in order.
        names=output_names[:-2]
        report['stages']=[dict(name=n,layer=i//9,stage=('row','col','msa','opm','tmo','tmi','tas','tae','pt')[i%9],
            parity=parity_metrics(ref,result[n])) for i,(n,ref) in enumerate(zip(names,expected))]
    report['status']='OBSERVED_NOT_ACCEPTED'
    return 0
  except Exception as exc:
    report.update(status='FAIL',error=repr(exc),traceback=traceback.format_exc())
    traceback.print_exc()
    return 1
  finally:
    ticker.stop()
    report.update(peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        thermal_end=thermal_state(),storage_after={v:shutil.disk_usage(v)._asdict() for v in ('/',str(build))},
        temp_environment={k:os.environ.get(k) for k in ('TMPDIR','TMP','TEMP','XDG_CACHE_HOME')})
    sys.stdout.flush();sys.stderr.flush()
    for fd,old in zip((1,2),saved):os.dup2(old,fd);os.close(old)
    for stream in streams:stream.close()
    report['ANECCompile_FAILED_count']=sum((work/n).read_text(errors='replace').count('ANECCompile() FAILED') for n in ('stdout.log','stderr.log'))
    report['rss_within_16gib']=report['peak_rss_bytes']<16*1024**3
    checkpoint()
    print(work/'report.json',flush=True)

if __name__=='__main__':raise SystemExit(main())
