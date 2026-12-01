"""Bounded authentic-column sub-op export, distinct from timing contracts."""
import argparse
from collections import OrderedDict,Counter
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
from scripts.probe_resident_evoformer import PREFIX,digest,stats


def main():
  p=argparse.ArgumentParser();p.add_argument('--units',choices=['CPU_AND_NE','CPU_AND_GPU'],required=True)
  p.add_argument('--oracle',required=True);p.add_argument('--label',required=True);a=p.parse_args()
  build,_=configure()
  import numpy as np
  import jax.numpy as jnp
  import haiku as hk
  import coremltools as ct
  from coremltools.converters.mil import Builder as mb
  from coremltools.converters.mil.mil import Function,Program
  from alphafold.model import data,macos_coreml as cm,macos_coreml_pair as cp,macos_coreml_resident as r
  from scripts.benchmark_macos_gfp_scale import HeartbeatTicker,parity_metrics
  from scripts.native_thermal import thermal_state
  work=build/a.label;work.mkdir(exist_ok=False)
  report=dict(status='RUNNING',arguments=vars(a),production_adopted=False,engineering_acceptance='NOT_VERIFIED',
      actual_ane_utilization='UNMEASURED',native_fallback_count='UNMEASURED',energy='UNMEASURED',
      storage_before={v:shutil.disk_usage(v)._asdict() for v in ('/',str(build))},thermal_start=thermal_state(),
      contract='Diagnostic exports perturb fusion; 16 authentic residue columns, all 342 sequence keys, no timing adoption',
      source_sha256={str(f.relative_to(ROOT)):digest(f) for f in [Path(__file__),ROOT/'alphafold/model/macos_coreml_resident.py']})
  def checkpoint():
    f=work/'report.tmp';f.write_text(json.dumps(report,indent=2));f.replace(work/'report.json')
  saved=[os.dup(1),os.dup(2)];streams=[open(work/n,'w+b') for n in ('stdout.log','stderr.log')]
  sys.stdout.flush();sys.stderr.flush()
  for fd,s in zip((1,2),streams):os.dup2(s.fileno(),fd)
  ticker=HeartbeatTicker('preparing');ticker.start();checkpoint()
  try:
    oracle=Path(a.oracle);manifest=json.loads((oracle/'manifest.json').read_text())
    for n in ('entry.npz','layer-0-col.npz'):
      if digest(oracle/n)!=manifest[n]:raise ValueError('Oracle hash mismatch')
    source=np.load(oracle/'layer-0-col.npz');entry=np.load(oracle/'entry.npz')
    x=np.array(source['msa'][:,:16],copy=True);mask=np.array(entry['mask'][:,:16],copy=True)
    pa=data.get_model_haiku_params('model_3_ptm',str(build/'gfp_inputs'));lp=cm._slice_layer_params(pa,PREFIX,0)
    w=cm.extract_msa_opm_weights(lp,PREFIX);nw=cp.nchw_weights(w)
    def norm_forward(x):return hk.LayerNorm(axis=-1,create_scale=True,create_offset=True,eps=1e-5,name='norm')(x)
    norm=hk.without_apply_rng(hk.transform(norm_forward))
    normalized=norm.apply({'norm':{'scale':jnp.asarray(w['mc_qn_s'].reshape(-1)),
        'offset':jnp.asarray(w['mc_qn_b'].reshape(-1))}},jnp.asarray(x.transpose(1,0,2)))
    refs={'norm':np.asarray(normalized)}
    for key in ('q','k','v'):
      refs[key]=np.asarray(jnp.matmul(normalized,jnp.asarray(w['mc_'+key+'_w']))).reshape(16,342,8,32).transpose(0,2,1,3)
    logits=jnp.matmul(jnp.asarray(refs['q'])*np.float32(32**-.5),jnp.asarray(refs['k']).swapaxes(-1,-2))
    valid=mask.T[:,None,None,:]>0
    logits=jnp.where(valid,logits,np.float32(cm.SOFTMAX_MASK_VALUE))
    import jax.nn
    prob=jax.nn.softmax(logits,axis=-1);context=jnp.matmul(prob,jnp.asarray(refs['v']))
    refs.update(logits=np.asarray(logits),softmax=np.asarray(prob),context=np.asarray(context))
    gate_logits=jnp.matmul(normalized,jnp.asarray(w['mc_g_w']))+jnp.asarray(w['mc_g_b'])
    gate=jax.nn.sigmoid(gate_logits)
    gated=jnp.asarray(refs['context']).transpose(0,2,1,3).reshape(16,342,256)*gate
    projected=jnp.matmul(gated,jnp.asarray(w['mc_o_w']))+jnp.asarray(w['mc_o_b'])
    refs.update(gate_logits=np.asarray(gate_logits),gate=np.asarray(gate),gated=np.asarray(gated),projected=np.asarray(projected),
        residual=np.asarray(jnp.asarray(x)+projected.transpose(1,0,2)))
    program=Program();inputs=OrderedDict(x=mb.placeholder(shape=x.shape),mask=mb.placeholder(shape=mask.shape))
    ticker.stage='conversion';start=time.perf_counter()
    with Function(inputs,opset_version=ct.target.macOS15) as f:
      xx=mb.expand_dims(x=mb.transpose(x=f.inputs['x'],perm=[2,1,0]),axes=[0])
      aa=r.normalize(xx,nw['mc_qn_s'],nw['mc_qn_b'],'native')
      normout=mb.transpose(x=mb.squeeze(x=aa,axes=[0]),perm=[1,2,0])
      values=[]
      for key in ('q','k','v'):
        t=mb.conv(x=aa,weight=nw['mc_'+key+'_w'])
        t=mb.reshape(x=t,shape=[8,32,16,342])
        values.append(mb.transpose(x=t,perm=[2,0,3,1]))
      q,k,v=values
      logits=mb.matmul(x=mb.mul(x=q,y=np.float32(32**-.5)),y=k,transpose_y=True)
      valid=mb.greater(x=mb.expand_dims(x=mb.transpose(x=f.inputs['mask'],perm=[1,0]),axes=[1,2]),y=np.float32(0))
      logits=mb.select(cond=valid,a=logits,b=np.float32(cm.SOFTMAX_MASK_VALUE))
      prob=mb.softmax(x=logits,axis=-1);context=mb.matmul(x=prob,y=v)
      gate_logit_n=mb.conv(x=aa,weight=nw['mc_g_w'],bias=nw['mc_g_b'])
      gate_logits=mb.transpose(x=mb.squeeze(x=gate_logit_n,axes=[0]),perm=[1,2,0])
      gate_n=mb.sigmoid(x=gate_logit_n)
      gate=mb.transpose(x=mb.squeeze(x=gate_n,axes=[0]),perm=[1,2,0])
      context_n=mb.reshape(x=mb.transpose(x=context,perm=[1,3,0,2]),shape=[1,256,16,342])
      gated_n=mb.mul(x=context_n,y=gate_n)
      gated=mb.transpose(x=mb.squeeze(x=gated_n,axes=[0]),perm=[1,2,0])
      projected_n=mb.conv(x=gated_n,weight=nw['mc_o_w'],bias=nw['mc_o_b'])
      projected=mb.transpose(x=mb.squeeze(x=projected_n,axes=[0]),perm=[1,2,0])
      residual=mb.transpose(x=mb.squeeze(x=mb.add(x=xx,y=projected_n),axes=[0]),perm=[2,1,0])
      names=['norm','q','k','v','logits','softmax','context','gate_logits','gate','gated','projected','residual']
      f.set_outputs([mb.identity(x=t,name=n) for n,t in zip(names,[normout,q,k,v,logits,prob,context,gate_logits,gate,gated,projected,residual])])
    program.add_function('main',f);units=getattr(ct.ComputeUnit,a.units)
    model=ct.convert(program,convert_to='mlprogram',minimum_deployment_target=ct.target.macOS15,
        compute_precision=ct.precision.FLOAT16,compute_units=units,skip_model_load=True)
    report['conversion_s']=time.perf_counter()-start
    package=work/'diagnostic.mlpackage';model.save(str(package));ticker.stage='compilation';start=time.perf_counter()
    compiled=ct.models.utils.compile_model(str(package),destination_path=str(work/'diagnostic.mlmodelc'))
    report.update(compilation_s=time.perf_counter()-start,compiled_path=compiled)
    ticker.stage='model_loading';start=time.perf_counter();model=ct.models.CompiledMLModel(compiled,compute_units=units)
    report['model_loading_s']=time.perf_counter()-start
    try:
      from coremltools.models.compute_plan import MLComputePlan
      plan=MLComputePlan.load_from_path(compiled,compute_units=units);counts=Counter();ops=[]
      for op in plan.model_structure.program.functions['main'].block.operations:
        usage=plan.get_compute_device_usage_for_mlprogram_operation(op)
        device=type(usage.preferred_compute_device).__name__ if usage else 'Unknown'
        counts[device]+=1;ops.append(dict(op=op.operator_name,preferred=device))
      report.update(static_device_op_counts=dict(counts),compute_plan=ops)
    except Exception as exc:report['compute_plan_error']=repr(exc)
    ticker.stage='parity';times=[]
    for repeat in range(6):
      start=time.perf_counter();out=model.predict(dict(x=x,mask=mask));times.append(time.perf_counter()-start)
    report.update(cold_s=times[0],warm_s=stats(times[1:]),parity={k:parity_metrics(refs[k],out[k]) for k in refs},
        status='OBSERVED_NOT_ACCEPTED')
    # Conditional references hold each native sub-op's inputs fixed. These
    # separate local arithmetic error from propagated upstream error and are
    # diagnostics only, never replacement prediction targets or tolerances.
    nj=jnp.asarray(out['norm']);conditional={}
    for key in ('q','k','v'):
      conditional[key]=jnp.matmul(nj,jnp.asarray(w['mc_'+key+'_w'])).reshape(16,342,8,32).transpose(0,2,1,3)
    qk=jnp.matmul(jnp.asarray(out['q'])*np.float32(32**-.5),jnp.asarray(out['k']).swapaxes(-1,-2))
    conditional['logits']=jnp.where(mask.T[:,None,None,:]>0,qk,np.float32(cm.SOFTMAX_MASK_VALUE))
    conditional['softmax']=jax.nn.softmax(jnp.asarray(out['logits']),axis=-1)
    conditional['context']=jnp.matmul(jnp.asarray(out['softmax']),jnp.asarray(out['v']))
    conditional['gate']=jax.nn.sigmoid(jnp.matmul(nj,jnp.asarray(w['mc_g_w']))+jnp.asarray(w['mc_g_b']))
    conditional['gate_logits']=jnp.matmul(nj,jnp.asarray(w['mc_g_w']))+jnp.asarray(w['mc_g_b'])
    conditional['sigmoid_only']=jax.nn.sigmoid(jnp.asarray(out['gate_logits']))
    conditional['gated']=jnp.asarray(out['context']).transpose(0,2,1,3).reshape(16,342,256)*jnp.asarray(out['gate'])
    conditional['projected']=jnp.matmul(jnp.asarray(out['gated']),jnp.asarray(w['mc_o_w']))+jnp.asarray(w['mc_o_b'])
    conditional['residual']=jnp.asarray(x)+jnp.asarray(out['projected']).transpose(1,0,2)
    report['local_error_conditioned_on_native_inputs']={k:parity_metrics(np.asarray(v),out['gate' if k=='sigmoid_only' else k]) for k,v in conditional.items()}
    report['residual_vs_full_haiku_stage']=parity_metrics(source['out'][:,:16],out['residual'])
    np.savez(work/'candidate-subops.npz',**out);np.savez(work/'haiku-subops.npz',**refs)
    return 0
  except Exception as exc:
    report.update(status='FAIL',error=repr(exc),traceback=traceback.format_exc());traceback.print_exc();return 1
  finally:
    ticker.stop();report.update(peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,thermal_end=thermal_state(),
        storage_after={v:shutil.disk_usage(v)._asdict() for v in ('/',str(build))})
    sys.stdout.flush();sys.stderr.flush()
    for fd,old in zip((1,2),saved):os.dup2(old,fd);os.close(old)
    for s in streams:s.close()
    report['ANECCompile_FAILED_count']=sum((work/n).read_text(errors='replace').count('ANECCompile() FAILED') for n in ('stdout.log','stderr.log'))
    report['rss_within_16gib']=report['peak_rss_bytes']<16*1024**3;checkpoint();print(work/'report.json',flush=True)

if __name__=='__main__':raise SystemExit(main())
