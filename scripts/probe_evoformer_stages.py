"""Isolated equal-contract stages and concurrent independent-batch experiment.

No production integration. Each invocation owns its models and native streams.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time
import threading
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure
from scripts.probe_resident_evoformer import PREFIX,stats,digest


def main():
  p=argparse.ArgumentParser()
  p.add_argument('--mode',choices=['prepare','stage','composed','resident'],required=True)
  p.add_argument('--stage',choices=['row','col','msa','opm','tri_mul','tri_attn','pt'])
  p.add_argument('--units',choices=['CPU_AND_NE','CPU_AND_GPU'],default='CPU_AND_NE')
  p.add_argument('--attention',choices=['explicit','explicit_batched','explicit_prescale'],default='explicit')
  p.add_argument('--opm-tile',type=int)
  p.add_argument('--opm-scale',type=int,choices=[1,16],default=1)
  p.add_argument('--layer-index',type=int,choices=[0,1,2,3],default=0,
      help='Isolated-stage localization on an exact later Haiku input')
  p.add_argument('--layers',type=int,choices=[1,2,4],default=1)
  p.add_argument('--group-size',type=int,choices=[1,2,4],
      help='Resident native-layout chaining; default is one complete group')
  p.add_argument('--split',type=float,default=0,
      help='Fraction of independent batches assigned to first shard')
  p.add_argument('--ablation',action='store_true',help='Both shards on GPU')
  p.add_argument('--trace-calls',action='store_true',help='Record real prediction API call overlap, not hardware utilization')
  p.add_argument('--capture',required=True)
  p.add_argument('--oracle',required=True)
  p.add_argument('--label',required=True)
  args=p.parse_args()
  build,_=configure()
  import numpy as np
  import coremltools as ct
  from alphafold.model import data,macos_coreml as cm,macos_coreml_msa as mm
  from alphafold.model import macos_coreml_resident as r
  from scripts.probe_complete_msa import jax_msa_function
  from scripts.probe_complete_pair import jax_pair_function
  from scripts.benchmark_macos_gfp_scale import HeartbeatTicker,parity_metrics
  from scripts.native_thermal import thermal_state
  work=build/args.label;work.mkdir(exist_ok=False)
  report=dict(status='RUNNING',arguments=vars(args),production_adopted=False,
      engineering_acceptance='NOT_VERIFIED',models=[],
      actual_ane_utilization='UNMEASURED',native_fallback_count='UNMEASURED',energy='UNMEASURED',
      compute_plan_contract='Static assignment only; not utilization',
      apple_managed_internal_writes='UNMEASURED; task TMP does not redirect every Apple cache',
      storage_before={v:shutil.disk_usage(v)._asdict() for v in ('/',str(build))},
      thermal_start=thermal_state(),source_sha256={str(f.relative_to(ROOT)):digest(f)
          for f in [Path(__file__),ROOT/'alphafold/model/macos_coreml_resident.py']})
  def checkpoint():
    temp=work/'report.tmp';temp.write_text(json.dumps(report,indent=2));temp.replace(work/'report.json')
  saved=[os.dup(1),os.dup(2)]
  streams=[open(work/name,'w+b') for name in ('stdout.log','stderr.log')]
  sys.stdout.flush();sys.stderr.flush()
  for fd,stream in zip((1,2),streams):os.dup2(stream.fileno(),fd)
  ticker=HeartbeatTicker('preparing');ticker.start();checkpoint()
  pool=None
  try:
    capture=Path(args.capture);oracle=Path(args.oracle)
    src=json.loads((capture/'report.json').read_text())
    a=np.load(capture/'main-layer-0.npz');a1=np.load(capture/'main-layer-1.npz')
    gates=dict(authentic_shape=a['msa_act'].shape==(342,238,256) and a['pair_act'].shape==(238,238,128),
      msa_identity=src['msa_sha256']=='880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94',
      chain=bool(np.array_equal(a['msa_out'],a1['msa_act']) and np.array_equal(a['pair_out'],a1['pair_act'])))
    report['input_gates']=gates
    report['capture_sha256']={str(capture/f'main-layer-{i}.npz'):digest(capture/f'main-layer-{i}.npz') for i in range(2)}
    if not all(gates.values()):raise ValueError('Authentic capture failed')
    params=data.get_model_haiku_params('model_3_ptm',str(build/'gfp_inputs'))
    layers=[];oparams=[]
    for i in range(4 if args.mode=='prepare' else args.layers):
      lp=cm._slice_layer_params(params,PREFIX,i+(args.layer_index if args.mode=='stage' else 0))
      layers.append((mm.flat_weights(lp,PREFIX),cm.extract_pair_stack_weights(lp,PREFIX)))
      oparams.append({k[len(PREFIX)+1:]:v for k,v in lp.items() if k.startswith(PREFIX+'/')})
    pack=lambda x:np.ascontiguousarray(x.transpose(2,0,1)[None],dtype=np.float32)
    unpack=lambda x:np.ascontiguousarray(x[0].transpose(1,2,0))
    if args.mode=='prepare':
      oracle.mkdir(exist_ok=False)
      start=time.perf_counter();mf=jax_msa_function();pf=jax_pair_function()
      m,z=a['msa_act'],a['pair_act'];mask,pmask=a['msa_mask'],a['pair_mask']
      np.savez(oracle/'entry.npz',msa=m,pair=z,mask=mask,pmask=pmask)
      for i,pa in enumerate(oparams):
        row,col,mt,op=[np.asarray(x) for x in mf(pa,m,mask,z)]
        pairs=[np.asarray(x) for x in pf(pa,op,pmask)]
        inputs=[(m,z,row),(row,z,col),(col,z,mt),(mt,z,op),
                (mt,op,pairs[1]),(mt,pairs[1],pairs[3]),(mt,pairs[3],pairs[4])]
        for stage,(mi,zi,out) in zip(r.STAGE_GROUPS,inputs):
          np.savez(oracle/f'layer-{i}-{stage}.npz',msa=mi,pair=zi,out=out)
        m,z=mt,pairs[-1]
        np.savez(oracle/f'final-{i+1}.npz',msa=m,pair=z)
      report['haiku_compile_and_prepare_s']=time.perf_counter()-start
      manifest={f.name:digest(f) for f in oracle.glob('*.npz')}
      (oracle/'manifest.json').write_text(json.dumps(manifest,indent=2))
      report['oracle_manifest_sha256']=digest(oracle/'manifest.json')
      report['status']='OBSERVED_NOT_ACCEPTED';return 0
    manifest=json.loads((oracle/'manifest.json').read_text())
    required=['entry.npz',f'final-{args.layers}.npz']
    if args.mode=='stage':required.append(f'layer-{args.layer_index}-{args.stage}.npz')
    if not all(digest(oracle/f)==manifest[f] for f in required):raise ValueError('Oracle hash mismatch')
    report['oracle_manifest_sha256']=digest(oracle/'manifest.json')
    entry=np.load(oracle/'entry.npz');mask,pmask=entry['mask'],entry['pmask']
    target=np.load(oracle/f'final-{args.layers}.npz')
    if args.mode=='stage':
      source=np.load(oracle/f'layer-{args.layer_index}-{args.stage}.npz');m,z=source['msa'],source['pair']
    else:m,z=entry['msa'],entry['pair']
    units=getattr(ct.ComputeUnit,args.units)
    def load(model,name,unit,start):
      item=dict(name=name,units=str(unit),conversion_s=time.perf_counter()-start)
      report['models'].append(item)
      item['max_mil_rank']=max(v.rank for op in model._mil_program.functions['main'].operations for v in op.outputs)
      item['mil_op_counts']=dict(Counter(op.op_type for op in model._mil_program.functions['main'].operations))
      if item['max_mil_rank']>4:raise ValueError('Rank exceeds 4')
      package=work/(name+'.mlpackage');model.save(str(package))
      ticker.stage='compilation';start=time.perf_counter()
      compiled=ct.models.utils.compile_model(str(package),destination_path=str(work/(name+'.mlmodelc')))
      item.update(compilation_s=time.perf_counter()-start,compiled_path=compiled)
      ticker.stage='model_loading';start=time.perf_counter()
      model=ct.models.CompiledMLModel(compiled,compute_units=unit)
      item['model_loading_s']=time.perf_counter()-start;checkpoint()
      try:
        from coremltools.models.compute_plan import MLComputePlan
        start=time.perf_counter();plan=MLComputePlan.load_from_path(compiled,compute_units=unit)
        counts=Counter();ops=[]
        for op in plan.model_structure.program.functions['main'].block.operations:
          usage=plan.get_compute_device_usage_for_mlprogram_operation(op)
          device=type(usage.preferred_compute_device).__name__ if usage else 'Unknown'
          counts[device]+=1;ops.append(dict(op=op.operator_name,preferred=device))
        item.update(static_device_op_counts=dict(counts),compute_plan=ops,compute_plan_load_s=time.perf_counter()-start)
      except Exception as exc:item['compute_plan_error']=repr(exc)
      checkpoint();return model
    call_trace=[];current_repeat=-1
    def stage_model(i,stage,ns=342,nr=238,unit=units,suffix=''):
      ticker.stage='conversion';start=time.perf_counter()
      model=r.build_stage(ns,nr,layers[i],stage,attention=args.attention,opm_tile=args.opm_tile,
          opm_scale=args.opm_scale,compute_units=unit)
      loaded=load(model,f'layer-{i}-{stage}{suffix}',unit,start)
      if args.trace_calls and suffix:
        class TracedModel:
          def predict(self,feed):
            begin=time.perf_counter();state='FAIL'
            try:
              out=loaded.predict(feed);state='COMPLETED';return out
            finally:
              call_trace.append(dict(layer=i,stage=stage,shard=suffix,units=str(unit),repeat=current_repeat,
                  start=begin,end=time.perf_counter(),thread_id=threading.get_ident(),state=state))
        return TracedModel()
      return loaded
    if args.mode=='resident':
      size=args.group_size or args.layers;resident_models=[]
      for begin in range(0,args.layers,size):
        start=time.perf_counter();ticker.stage='conversion'
        resident_models.append(load(r.build_resident(342,238,layers[begin:begin+size],attention=args.attention,
            opm_tile=args.opm_tile,opm_scale=args.opm_scale,compute_units=units),f'resident-{begin}',units,start))
      def predict(feed):
        current=dict(feed)
        for model in resident_models:
          out=model.predict(current)
          current.update(msa_act=out['msa_out'],pair_act=out['pair_out'])
        return out
    else:
      models={};split_models={};pool=ThreadPoolExecutor(max_workers=2)
      for i in range(args.layers):
        for stage in ([args.stage] if args.mode=='stage' else r.STAGE_GROUPS):
          if args.split and stage in ('row','col','msa'):
            size=238 if stage=='col' else 342;cut=int(size*args.split)
            if not 0<cut<size:raise ValueError('Invalid split')
            shards=[]
            for j,width in enumerate((cut,size-cut)):
              unit=ct.ComputeUnit.CPU_AND_GPU if j==1 or args.ablation else ct.ComputeUnit.CPU_AND_NE
              shards.append(stage_model(i,stage,342 if stage=='col' else width,width if stage=='col' else 238,unit,f'-shard-{j}'))
            split_models[i,stage]=(shards,cut)
          else:models[i,stage]=stage_model(i,stage)
      def predict(feed):
        current=dict(feed);out=None
        for i in range(args.layers):
          for stage in ([args.stage] if args.mode=='stage' else r.STAGE_GROUPS):
            if (i,stage) in split_models:
              shards,cut=split_models[i,stage]
              def forbidden(_):raise RuntimeError('Concurrent prediction fallback; no timing acceptance')
              out=r.predict_split(shards,current,stage,cut,pool,forbidden)
            else:out=models[i,stage].predict(current)
            current['msa_act' if stage in ('row','col','msa') else 'pair_act']=out['out']
        return out if args.mode=='stage' else dict(msa_out=current['msa_act'],pair_out=current['pair_act'])
    ticker.stage='inference';timings=[];native=[];packing=[];unpacking=[]
    report['timing_contract']='Final host stage output only' if args.mode=='stage' else 'Final host msa_out and pair_out only'
    for repeat in range(6):
      current_repeat=repeat
      start=time.perf_counter();feed=dict(msa_act=pack(m),msa_mask=mask[None,None],pair_act=pack(z),pair_mask=pmask[None,None])
      packed=time.perf_counter();out=predict(feed);predicted=time.perf_counter()
      result={k:unpack(v) for k,v in out.items()};finished=time.perf_counter()
      packing.append(packed-start);native.append(predicted-packed);unpacking.append(finished-predicted);timings.append(finished-start)
      report['completed_predictions']=repeat+1;checkpoint()
    if args.trace_calls:
      report['concurrent_predict_calls']=call_trace
      report['overlap_contract']='Overlap of real model.predict API call intervals; hardware kernel overlap/utilization remains UNMEASURED'
      grouped={}
      for call in call_trace:grouped.setdefault((call['repeat'],call['layer'],call['stage']),[]).append(call)
      report['predict_call_overlap']=[dict(repeat=key[0],layer=key[1],stage=key[2],
          calls=len(calls),overlap_s=max(0,min(c['end'] for c in calls)-max(c['start'] for c in calls)),
          call_durations_s=[c['end']-c['start'] for c in calls]) for key,calls in grouped.items()]
    report.update(cold_s=timings[0],warm_s=stats(timings[1:]),native_cold_s=native[0],native_warm_s=stats(native[1:]),
      pack_s=stats(packing[1:]),unpack_s=stats(unpacking[1:]),python_fallback_counts=0,
      parity={'out':parity_metrics(source['out'],result['out'])} if args.mode=='stage' else
        {k:parity_metrics(target[k.split('_')[0]],result[k]) for k in ('msa_out','pair_out')})
    if args.mode=='stage' and args.stage=='opm':
      denominator=(mask.T@mask+np.float32(1e-3))[:,:,None]
      projected=(source['out']-z)*denominator
      overflow=np.abs(projected)>np.finfo(np.float16).max
      coordinate=np.unravel_index(np.argmax(np.abs(projected)),projected.shape)
      report['opm_reference_range']=dict(
          max_abs_projected_before_denominator=float(np.max(np.abs(projected))),
          abs_above_fp16_max=int(np.count_nonzero(overflow)),
          coordinate=list(map(int,coordinate)),
          target_update_at_coordinate=float((source['out']-z)[coordinate]),
          candidate_update_at_coordinate=float((result['out']-z)[coordinate]),
          fp16_projection_limit_after_denominator=float((np.float32(65504)/denominator)[coordinate[0],coordinate[1],0]))
      if np.any(overflow):
        clipped=z+np.clip(projected,-65504,65504)/denominator
        report['opm_reference_range']['candidate_vs_clipped_reference_at_overflow']=parity_metrics(
            clipped[overflow],result['out'][overflow])
    # Resident boundary experiment: caller already owns NCHW arrays. Same
    # final-output contract; this is native-layout evidence, not host speedup.
    if args.mode=='resident':
      native_layout=[]
      for _ in range(6):
        start=time.perf_counter();out=predict(feed);native_layout.append(time.perf_counter()-start)
      report['resident_layout_first_sample_s']=native_layout[0]
      report['resident_layout_series_contract']='Additional already-warm graph series with prepacked NCHW inputs; first sample is not cold'
      report['resident_layout_warm_s']=stats(native_layout[1:])
    np.savez(work/'candidate-final.npz',**result)
    report['status']='OBSERVED_NOT_ACCEPTED';return 0
  except Exception as exc:
    report.update(status='FAIL',error=repr(exc),traceback=traceback.format_exc());traceback.print_exc();return 1
  finally:
    if pool:pool.shutdown(wait=True)
    ticker.stop()
    report.update(peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,thermal_end=thermal_state(),
      storage_after={v:shutil.disk_usage(v)._asdict() for v in ('/',str(build))},
      temp_environment={k:os.environ.get(k) for k in ('TMPDIR','TMP','TEMP','XDG_CACHE_HOME')})
    sys.stdout.flush();sys.stderr.flush()
    for fd,old in zip((1,2),saved):os.dup2(old,fd);os.close(old)
    for stream in streams:stream.close()
    report['ANECCompile_FAILED_count']=sum((work/n).read_text(errors='replace').count('ANECCompile() FAILED') for n in ('stdout.log','stderr.log'))
    report['rss_within_16gib']=report['peak_rss_bytes']<16*1024**3
    checkpoint();print(work/'report.json',flush=True)

if __name__=='__main__':raise SystemExit(main())
