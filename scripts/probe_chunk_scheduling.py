"""One or two reusable models, complete-row chunk scheduling; no adoption."""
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
  p=argparse.ArgumentParser();p.add_argument('--extra',action='store_true')
  p.add_argument('--existing-gpu',action='store_true',help='Use production parameterized Extra builders and production host layout adapters')
  p.add_argument('--stage',choices=['row','col','msa_partial_opm'],required=True)
  p.add_argument('--mode',choices=['gpu','ne','heterogeneous','gpu_ablation'],required=True)
  p.add_argument('--oracle',required=True);p.add_argument('--label',required=True);a=p.parse_args()
  build,_=configure()
  import numpy as np
  import coremltools as ct
  from alphafold.model import data,macos_coreml as cm,macos_coreml_msa as mm
  from alphafold.model import macos_coreml_heterogeneous as h
  from scripts.benchmark_macos_gfp_scale import HeartbeatTicker,parity_metrics
  from scripts.native_thermal import thermal_state
  work=build/a.label;work.mkdir(exist_ok=False)
  report=dict(status='RUNNING',arguments=vars(a),models=[],production_adopted=False,engineering_acceptance='NOT_VERIFIED',
      actual_ane_utilization='UNMEASURED',native_fallback_count='UNMEASURED',energy='UNMEASURED',
      storage_before={v:shutil.disk_usage(v)._asdict() for v in ('/',str(build))},thermal_start=thermal_state(),
      source_sha256={str(f.relative_to(ROOT)):digest(f) for f in [Path(__file__),ROOT/'alphafold/model/macos_coreml_heterogeneous.py',ROOT/'alphafold/model/macos_coreml_resident.py']},
      apple_managed_internal_writes='UNMEASURED; explicit TMP and compiled paths task-local')
  def checkpoint():
    f=work/'report.tmp';f.write_text(json.dumps(report,indent=2));f.replace(work/'report.json')
  saved=[os.dup(1),os.dup(2)];streams=[open(work/n,'w+b') for n in ('stdout.log','stderr.log')]
  sys.stdout.flush();sys.stderr.flush()
  for fd,s in zip((1,2),streams):os.dup2(s.fileno(),fd)
  ticker=HeartbeatTicker('preparing');ticker.start();checkpoint();pool=None
  try:
    oracle=Path(a.oracle);manifest=json.loads((oracle/'manifest.json').read_text())
    source_name=('msa_opm' if a.extra else 'msa') if a.stage=='msa_partial_opm' else a.stage
    names=['entry.npz',f'layer-0-{source_name}.npz']
    for name in names:
      if digest(oracle/name)!=manifest[name]:raise ValueError('Oracle hash mismatch')
    entry=np.load(oracle/'entry.npz');src=np.load(oracle/names[-1])
    m,z=src['msa'],src['pair'];mask,pmask=entry['mask'],entry['pmask']
    feed={k:np.array(v,dtype=np.float32,copy=True) for k,v in dict(msa_act=m,msa_mask=mask,pair_act=z,pair_mask=pmask).items()}
    if a.stage=='msa_partial_opm':
      target=np.load(oracle/('final-msa_opm.npz' if a.extra else 'layer-0-opm.npz'))
      expected=dict(msa_out=target['msa_out' if a.extra else 'msa'],pair_out=target['pair_out' if a.extra else 'out'])
    else:expected=dict(msa_out=src['out'])
    report.update(rows=int(m.shape[0]),masked_rows=int(np.sum(np.all(mask==0,axis=1))),compaction=False,
        oracle_manifest_sha256=digest(oracle/'manifest.json'))
    params=data.get_model_haiku_params('model_3_ptm',str(build/'gfp_inputs'))
    prefix=PREFIX.replace('evoformer_iteration','extra_msa_stack') if a.extra else PREFIX
    lp=cm._slice_layer_params(params,prefix,0)
    mw=mm.flat_weights(lp,prefix,extra=a.extra);mw['op_ow']=mw.pop('op_o_w');mw['op_ob']=mw.pop('op_o_b')
    pw=cm.extract_pair_stack_weights(lp,prefix)
    width=(64 if a.stage=='col' else 512) if a.extra else 171
    ns,nr=(m.shape[0],width) if a.stage=='col' else (width,m.shape[1])
    count=2 if a.mode in ('heterogeneous','gpu_ablation') else 1
    models=[];trace=[];repeat=-1;pair_bias=None
    extra_weights=cm.extract_extra_msa_weights(lp,prefix) if a.extra else None
    for index in range(count):
      ne=a.mode=='ne' or a.mode=='heterogeneous' and index==0
      unit=ct.ComputeUnit.CPU_AND_NE if ne else ct.ComputeUnit.CPU_AND_GPU
      ticker.stage='conversion';start=time.perf_counter()
      existing=a.existing_gpu and a.extra and not ne
      if existing:
        if a.stage=='row':model=cm.build_parameterized_extra_msa_row_attn_coreml(ns,nr,compute_units=unit)
        elif a.stage=='col':model=cm.build_parameterized_extra_msa_col_global_attn_coreml(ns,nr,compute_units=unit)
        else:model=cm.build_parameterized_extra_msa_trans_opm_coreml(ns,nr,compute_units=unit)
      else:
        model=h.build_stage(ns,nr,(mw,pw),a.stage,backend='nchw' if ne else 'hwc',
            extra=a.extra,runtime_weights=not ne,compute_units=unit)
      item=dict(index=index,units=str(unit),conversion_s=time.perf_counter()-start,backend='NCHW in-graph HWC I/O' if ne else 'HWC GPU matmul/SDPA')
      report['models'].append(item)
      if existing:
        item['initial_production_builder_conversion_compile_load_s']=item.pop('conversion_s')
        item['initial_conversion_only_s']='UNMEASURED: production API loads before returning'
        item['initial_production_compiled_path']=model.get_compiled_model_path()
        item['backend']='Existing production Extra parameterized builder'
      package=work/f'worker-{index}.mlpackage';model.save(str(package))
      names={v.name for v in model.get_spec().description.input}
      runtime={} if ne else {k:v for k,v in {**mw,**pw}.items() if k in names}
      if existing:runtime=extra_weights[dict(row='row',col='col',msa_partial_opm='trans_opm')[a.stage]]
      ticker.stage='compilation';start=time.perf_counter()
      compiled=ct.models.utils.compile_model(str(package),destination_path=str(work/f'worker-{index}.mlmodelc'))
      item.update(compilation_s=time.perf_counter()-start,compiled_path=compiled)
      ticker.stage='model_loading';start=time.perf_counter();loaded=ct.models.CompiledMLModel(compiled,compute_units=unit)
      item['model_loading_s']=time.perf_counter()-start;checkpoint()
      try:
        from coremltools.models.compute_plan import MLComputePlan
        plan=MLComputePlan.load_from_path(compiled,compute_units=unit);counts=Counter()
        for op in plan.model_structure.program.functions['main'].block.operations:
          usage=plan.get_compute_device_usage_for_mlprogram_operation(op)
          counts[type(usage.preferred_compute_device).__name__ if usage else 'Unknown']+=1
        item['static_device_op_counts']=dict(counts)
      except Exception as exc:item['compute_plan_error']=repr(exc)
      class Adapter:
        def __init__(self,model,runtime,index,existing):self.model=model;self.runtime=runtime;self.index=index;self.existing=existing
        def predict(self,part):
          start=time.perf_counter()
          try:
            if self.existing:
              if a.stage=='col':
                prepared=dict(msa_act_t=np.ascontiguousarray(part['msa_act'].transpose(1,0,2)),
                    msa_mask_t=np.ascontiguousarray(part['msa_mask'].T[:,:,None]))
                out=self.model.predict({**prepared,**self.runtime})
                return dict(out=np.ascontiguousarray(out['msa_out_t'].transpose(1,0,2)))
              prepared={k:part[k] for k in ('msa_act','msa_mask')}
              if a.stage=='row':prepared['pair_bias']=pair_bias
              out=self.model.predict({**prepared,**self.runtime})
              return dict(out=out['msa_out']) if a.stage=='row' else out
            return self.model.predict({**part,**self.runtime})
          finally:trace.append(dict(repeat=repeat,worker=self.index,start=start,end=time.perf_counter()))
      models.append(Adapter(loaded,runtime,index,existing));checkpoint()
    pool=ThreadPoolExecutor(max_workers=2);ticker.stage='inference';times=[]
    for repeat in range(6):
      start=time.perf_counter()
      if a.existing_gpu and a.extra and a.stage=='row' and a.mode!='ne':
        pb=extra_weights['pair_bias'];mean=z.mean(axis=-1,keepdims=True)
        var=np.mean((z-mean)**2,axis=-1,keepdims=True)
        norm=(z-mean)/np.sqrt(var+cm.LAYER_NORM_EPS)*pb['mr_fn_s']+pb['mr_fn_b']
        pair_bias=np.ascontiguousarray(np.einsum('ijc,ch->hij',norm,pb['mr_fb_w'],optimize=True)[None],dtype=np.float32)
      out=h.predict_chunks(models,feed,a.stage,width,pool,mw['op_ob'])
      times.append(time.perf_counter()-start)
      report['completed_predictions']=repeat+1;checkpoint()
    report.update(cold_s=times[0],warm_s=stats(times[1:]),
        parity={k:parity_metrics(expected[k],out[k]) for k in expected},status='OBSERVED_NOT_ACCEPTED',
        predict_calls=trace,timing_contract='Identical final HWC outputs, all rows and masks, host chunk copies + scheduling + native predict + single join + exact OPM assembly included',
        overlap_contract='API interval overlap only; hardware utilization UNMEASURED')
    report['api_overlap_seconds_by_repeat']=[sum(max(0,min(x['end'],y['end'])-max(x['start'],y['start']))
        for x in trace for y in trace if x['repeat']==i and y['repeat']==i and x['worker']==0 and y['worker']==1) for i in range(6)]
    np.savez(work/'candidate-final.npz',**out);return 0
  except Exception as exc:
    report.update(status='FAIL',error=repr(exc),traceback=traceback.format_exc());traceback.print_exc();return 1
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
