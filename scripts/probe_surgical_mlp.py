"""Opt-in surgical MLP probes; serial processes, final float32 host contracts."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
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
  p.add_argument('--mode',choices=['main3','main4','isolated','residency','extra','pipeline'],required=True)
  p.add_argument('--stage',choices=['msa','pt'],default='msa')
  p.add_argument('--gpu',action='store_true');p.add_argument('--dynamic',action='store_true')
  p.add_argument('--fp16-io',action='store_true');p.add_argument('--layers',type=int,default=1)
  p.add_argument('--native-fp16-bridge',action='store_true')
  p.add_argument('--fp16-weights',action='store_true')
  p.add_argument('--pair-fp32',action='store_true',help='Two-layer mixed-I/O diagnostic, not a stack admission report')
  p.add_argument('--oracle',required=True);p.add_argument('--label',required=True)
  a=p.parse_args();build,_=configure()
  if a.pair_fp32 and (not a.fp16_io or a.mode!='main3'):p.error('Mixed Pair I/O requires fp16 Main3 diagnostic')
  bridge=None
  if a.native_fp16_bridge:
    from scripts.fp16_bridge import enable
    bridge=enable(build)
  import numpy as np
  import coremltools as ct
  from alphafold.model import data,macos_coreml as cm,macos_coreml_msa as mm
  from alphafold.model import macos_coreml_heterogeneous as h
  from alphafold.model.macos_coreml_surgical import pipeline_extra
  from scripts.benchmark_macos_gfp_scale import HeartbeatTicker,parity_metrics
  from scripts.native_thermal import thermal_state
  work=build/a.label;work.mkdir(exist_ok=False)
  report=dict(status='RUNNING',arguments=vars(a),models=[],production_adopted=False,
      experimental_bridge=bridge,
      engineering_acceptance='NOT_VERIFIED',actual_ane_utilization='UNMEASURED',
      native_fallback_count='UNMEASURED',energy='UNMEASURED',
      compute_plan_contract='Static preferred assignment, not utilization',
      apple_managed_internal_writes='UNMEASURED; explicit paths task-local',
      storage_before={v:shutil.disk_usage(v)._asdict() for v in ('/',str(build))},thermal_start=thermal_state(),
      source_sha256={str(f.relative_to(ROOT)):digest(f) for f in [Path(__file__),ROOT/'alphafold/model/macos_coreml_heterogeneous.py']})
  def checkpoint():
    tmp=work/'report.tmp';tmp.write_text(json.dumps(report,indent=2));tmp.replace(work/'report.json')
  saved=[os.dup(1),os.dup(2)];streams=[open(work/n,'w+b') for n in ('stdout.log','stderr.log')]
  sys.stdout.flush();sys.stderr.flush()
  for fd,s in zip((1,2),streams):os.dup2(s.fileno(),fd)
  ticker=HeartbeatTicker('preparing');ticker.start();checkpoint();pool=None
  try:
    oracle=Path(a.oracle);manifest=json.loads((oracle/'manifest.json').read_text())
    for n,sha in manifest.items():
      if digest(oracle/n)!=sha:raise ValueError('Oracle hash mismatch: '+n)
    report['oracle_manifest_sha256']=digest(oracle/'manifest.json')
    entry=np.load(oracle/'entry.npz');mask,pmask=entry['mask'],entry['pmask']
    extra=a.mode in ('extra','pipeline')
    if extra:source=np.load(oracle/'layer-0-msa_opm.npz')
    elif a.mode in ('isolated','residency'):source=np.load(oracle/f'layer-0-{a.stage}.npz')
    else:source=entry
    m,z=source['msa'],source['pair'];dtype=np.float16 if a.fp16_io else np.float32
    pair_dtype=np.float32 if a.pair_fp32 else dtype
    if extra:
      target=np.load(oracle/'final-msa_opm.npz');expected={k:target[k] for k in ('msa_out','pair_out')}
    elif a.mode in ('isolated','residency'):expected=dict(out=source['out'])
    else:
      target=np.load(oracle/f'final-{a.layers}.npz');expected=dict(msa_out=target['msa'],pair_out=target['pair'])
    params=data.get_model_haiku_params('model_3_ptm',str(build/'gfp_inputs'))
    prefix=PREFIX.replace('evoformer_iteration','extra_msa_stack') if extra else PREFIX
    weights=[];oracle_params=[]
    for i in range(a.layers):
      lp=cm._slice_layer_params(params,prefix,i)
      mw=mm.flat_weights(lp,prefix,extra=extra);mw['op_ow']=mw.pop('op_o_w');mw['op_ob']=mw.pop('op_o_b')
      pw=cm.extract_pair_stack_weights(lp,prefix)
      if a.fp16_weights:mw={k:np.asarray(v,np.float16) for k,v in mw.items()};pw={k:np.asarray(v,np.float16) for k,v in pw.items()}
      weights.append((mw,pw))
      oracle_params.append({k[len(prefix)+1:]:v for k,v in lp.items() if k.startswith(prefix+'/')})
    residency_expected=[]
    if a.mode=='residency':
      import haiku as hk
      import jax
      from alphafold.model import config,modules
      cfg=config.model_config('model_3_ptm');ec=cfg.model.embeddings_and_evoformer.evoformer
      def transition(x,ma):
        return x+modules.Transition(ec.msa_transition,cfg.model.global_config,name='msa_transition')(x,ma,is_training=False)
      oracle_fn=jax.jit(hk.without_apply_rng(hk.transform(transition)).apply)
      start=time.perf_counter()
      for i,pa in enumerate(oracle_params):
        path=work/f'haiku-mlp-{i}.npy';np.save(path,np.asarray(oracle_fn(pa,m,mask)))
        residency_expected.append(path)
      report['haiku_residency_oracle_s']=time.perf_counter()-start
    cache={};calls=[]
    def prepare(stage,i,ne,runtime):
      key=(stage,0 if runtime else i,ne)
      if key in cache:return cache[key]
      unit=ct.ComputeUnit.CPU_AND_NE if ne else ct.ComputeUnit.CPU_AND_GPU
      backend='nchw' if ne and not a.dynamic else 'hwc'
      ticker.stage='conversion';start=time.perf_counter()
      model=h.build_stage(512 if extra else m.shape[0],m.shape[1],weights[i],stage,
          backend=backend,runtime_weights=runtime,extra=extra,io_dtype=dtype,pair_io_dtype=pair_dtype,weight_dtype=np.float16 if a.fp16_weights else np.float32,compute_units=unit)
      item=dict(layer=i,stage=stage,units=str(unit),runtime_weights=runtime,
          conversion_s=time.perf_counter()-start,
          mil_op_counts=dict(Counter(op.op_type for op in model._mil_program.functions['main'].operations)),
          max_mil_rank=max(v.rank for op in model._mil_program.functions['main'].operations for v in op.outputs))
      report['models'].append(item)
      package=work/f'{stage}-{i}.mlpackage';model.save(str(package))
      names={v.name for v in model.get_spec().description.input}
      ticker.stage='compilation';start=time.perf_counter()
      compiled=ct.models.utils.compile_model(str(package),destination_path=str(work/f'{stage}-{i}.mlmodelc'))
      item.update(compilation_s=time.perf_counter()-start,compiled_path=compiled)
      ticker.stage='model_loading';start=time.perf_counter();loaded=ct.models.CompiledMLModel(compiled,compute_units=unit)
      item['model_loading_s']=time.perf_counter()-start;checkpoint()
      from coremltools.models.compute_plan import MLComputePlan
      start=time.perf_counter();plan=MLComputePlan.load_from_path(compiled,compute_units=unit);counts=Counter();ops=[]
      for op in plan.model_structure.program.functions['main'].block.operations:
        usage=plan.get_compute_device_usage_for_mlprogram_operation(op)
        device=type(usage.preferred_compute_device).__name__ if usage else 'Unknown'
        counts[device]+=1;ops.append(dict(op=op.operator_name,preferred=device))
      item.update(static_device_op_counts=dict(counts),compute_plan=ops,compute_plan_load_s=time.perf_counter()-start)
      item['typed_device_op_counts']=dict(Counter(op['preferred'] for op in ops if op['op'] not in ('const','identity')))
      cache[key]=(loaded,names,runtime);checkpoint();return cache[key]
    stages=['row_col','msa','opm_pair'] if a.mode=='main3' else ['row_col','msa','opm_tri','pt'] if a.mode=='main4' else ['msa','opm_partial'] if a.mode=='pipeline' else [a.stage]
    for i in range(a.layers):
      for stage in stages:
        ne=stage in ('msa','pt') and not a.gpu
        prepare(stage,i,ne,(not ne and a.mode!='residency') or a.dynamic)
    def call(stage,i,feed):
      ne=stage in ('msa','pt') and not a.gpu
      model,names,runtime=prepare(stage,i,ne,(not ne and a.mode!='residency') or a.dynamic)
      rw={**weights[i][0],**weights[i][1]} if runtime else {}
      start=time.perf_counter()
      try:
        result=model.predict({k:v for k,v in {**feed,**rw}.items() if k in names})
        report.setdefault('observed_output_dtypes',{})[stage]={k:str(v.dtype) for k,v in result.items()}
        expected_dtype=pair_dtype if stage=='opm_pair' else dtype
        if a.fp16_io and a.native_fp16_bridge and any(v.dtype!=expected_dtype for v in result.values()):
          raise ValueError('Native fp16 contract violated')
        return result
      finally:calls.append(dict(stage=stage,layer=i,start=start,end=time.perf_counter()))
    feed=dict(msa_act=np.ascontiguousarray(m,dtype=dtype),msa_mask=np.ascontiguousarray(mask),
        pair_act=np.ascontiguousarray(z,dtype=pair_dtype),pair_mask=np.ascontiguousarray(pmask))
    per_layer=[]
    if a.mode=='pipeline':pool=ThreadPoolExecutor(max_workers=1)
    def predict():
      current=dict(feed)
      if a.mode=='pipeline':
        return pipeline_extra(lambda part:call('msa',0,part),lambda part:call('opm_partial',0,part),
            current,512,pool,weights[0][0]['op_ob'])
      if extra:
        outputs=[];partials=[];pending=None
        for lo in range(0,m.shape[0],512):
          part=dict(current,msa_act=current['msa_act'][lo:lo+512].copy(),msa_mask=mask[lo:lo+512].copy())
          out=call('msa',0,part)['out'];outputs.append(out)
          if a.mode=='pipeline':
            if pending is not None:partials.append(pending.result()['out'])
            pending=pool.submit(call,'opm_partial',0,dict(part,msa_act=out))
        if pending is not None:partials.append(pending.result()['out'])
        result=dict(msa_out=np.concatenate(outputs))
        if partials:
          denom=mask.T@mask+np.float32(1e-3)
          result['pair_out']=z+(sum(np.asarray(v,np.float32) for v in partials)+weights[0][0]['op_ob'])/denom[...,None]
        return result
      for i in range(a.layers):
        if a.mode=='residency':current=dict(feed)
        start=time.perf_counter()
        for stage in stages:
          out=call(stage,i,current)['out']
          current['msa_act' if stage in ('row_col','msa') else 'pair_act']=out
        per_layer.append(time.perf_counter()-start)
      return dict(out=out) if a.mode in ('isolated','residency') else dict(msa_out=current['msa_act'],pair_out=current['pair_act'])
    ticker.stage='inference';times=[];packing=[];native=[];unpacking=[]
    for repeat in range(6):
      start=time.perf_counter()
      feed=dict(msa_act=np.ascontiguousarray(m,dtype=dtype),msa_mask=np.ascontiguousarray(mask),
          pair_act=np.ascontiguousarray(z,dtype=pair_dtype),pair_mask=np.ascontiguousarray(pmask))
      packed=time.perf_counter();out=predict();predicted=time.perf_counter()
      result={k:np.ascontiguousarray(v,dtype=np.float32) for k,v in out.items()};end=time.perf_counter()
      times.append(end-start);packing.append(packed-start);native.append(predicted-packed);unpacking.append(end-predicted)
      report['completed_predictions']=repeat+1;checkpoint()
    report.update(status='OBSERVED_NOT_ACCEPTED',cold_s=times[0],warm_s=stats(times[1:]),
        native_cold_s=native[0],native_warm_s=stats(native[1:]),pack_s=stats(packing[1:]),unpack_s=stats(unpacking[1:]),
        parity={} if a.mode=='residency' else {k:parity_metrics(expected[k],result[k]) for k in result},predict_calls=calls,
        residency_contract='Distinct authentic layer weights on same authentic stage input; no stacked-layer accuracy claim' if a.mode=='residency' else None,
        warm_per_layer_s=per_layer[a.layers:],rows=int(m.shape[0]),compaction=False,
        timing_contract='Identical float32 host entry to final float32 host output; fp16 conversions, native transfers and assembly included')
    if a.mode=='residency':
      ticker.stage='parity';start=time.perf_counter();report['residency_parity']=[]
      for i,path in enumerate(residency_expected):
        observed=call('msa',i,feed)['out']
        report['residency_parity'].append(dict(layer=i,**parity_metrics(np.load(path),observed)))
      report['separate_residency_parity_s']=time.perf_counter()-start
    np.savez(work/'candidate-final.npz',**result);return 0
  except BaseException as exc:
    report.update(status='FAIL',error=repr(exc),traceback=traceback.format_exc());traceback.print_exc()
    return 130 if isinstance(exc,KeyboardInterrupt) else 1
  finally:
    if pool:pool.shutdown(wait=True)
    ticker.stop();report.update(peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,thermal_end=thermal_state(),
        storage_after={v:shutil.disk_usage(v)._asdict() for v in ('/',str(build))})
    sys.stdout.flush();sys.stderr.flush()
    for fd,old in zip((1,2),saved):os.dup2(old,fd);os.close(old)
    for s in streams:s.close()
    report['ANECCompile_FAILED_count']=sum((work/n).read_text(errors='replace').count('ANECCompile() FAILED') for n in ('stdout.log','stderr.log'))
    report['rss_within_16gib']=report['peak_rss_bytes']<16*1024**3;checkpoint();print(work/'report.json',flush=True)

if __name__=='__main__':raise SystemExit(main())
