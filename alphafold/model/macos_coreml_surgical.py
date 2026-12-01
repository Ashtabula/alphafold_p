"""Opt-in Main stack and MLP/partial OPM pipeline experiments."""
import numpy as np


class SurgicalMainStack:
  """Explicit single-callback Main stack; default runtime never selects it.

  Mask arguments are invariant for the entire loop. Compaction is checked once
  at entry. On any native failure replay all layers from untouched full input.
  """
  stages=('row_col','msa','opm_pair')

  def __init__(self,runtime,models,weight_names,*,dtype=np.float32,weight_dtype=np.float32,layers=48,native_runner=None):
    self.runtime=runtime;self.models=models;self.weight_names=weight_names
    self.dtype=dtype;self.layers=layers;self.original=runtime.run_evoformer_block_fused
    self.calls=0;self.executed_layers=0;self.fallbacks=[];self.disabled=False
    self.weights={}
    self.native_runner=native_runner
    self.native_timings=[]
    for path,index in runtime._msa_opm_weights:
      if (path,index) not in runtime._pair_weights:continue
      merged={**runtime._msa_opm_weights[(path,index)],**runtime._pair_weights[(path,index)]}
      self.weights[(path,index)]={stage:{k:np.require(merged[k],dtype=weight_dtype,requirements=['C','W'])
          for k in names if k in merged} for stage,names in weight_names.items()}

  @classmethod
  def load(cls,runtime,report,*,gpu=False,fp32_report=None):
    import coremltools as ct
    if report['arguments']['fp16_io'] and 'parity-c5-fp16-bridge' not in ct.__file__:
      if fp32_report is None:raise ValueError('Native fp16 bridge unavailable; supply fp32 stack report')
      report=fp32_report
    if report['status']!='OBSERVED_NOT_ACCEPTED' or report['ANECCompile_FAILED_count']:
      raise ValueError('Stack requires compiler-clean native evidence')
    models={};names={}
    for item in report['models']:
      stage=item['stage']
      if not item['runtime_weights']:raise ValueError('Stack requires shared runtime weights')
      unit=ct.ComputeUnit.CPU_AND_NE if stage=='msa' and not gpu else ct.ComputeUnit.CPU_AND_GPU
      models[stage]=ct.models.CompiledMLModel(item['compiled_path'],compute_units=unit)
      package=item['compiled_path'].replace('.mlmodelc','.mlpackage')
      spec=ct.models.utils.load_spec(package+'/Data/com.apple.CoreML/model.mlmodel')
      names[stage]={v.name for v in spec.description.input}
    if set(models)!=set(cls.stages):raise ValueError('Incomplete stack models')
    args=report['arguments']
    return cls(runtime,models,names,dtype=np.float16 if args['fp16_io'] else np.float32,
        weight_dtype=np.float16 if args.get('fp16_weights') else np.float32)

  def eligible(self,path,mshape,zshape,layers):
    return (not self.disabled and layers==self.layers and
        self.runtime.has_fused_evoformer_block(path,msa_shape=mshape,pair_shape=zshape) and
        all((path,i) in self.weights for i in range(layers)))

  def __call__(self,path,m,mask,z,pmask,original_entry=None):
    from alphafold.model.msa_compaction import main_msa_plan
    plan,reason=main_msa_plan(m,mask) if not self.disabled else (None,'disabled_after_native_error')
    if plan is not None:
      kept,inverse=plan
      expected=getattr(self,'compact_shape',(342,238,256))
      if (len(kept),*m.shape[1:])!=expected:plan=None;reason='unsupported_compact_shape'
    if plan is not None:
      try:
        native=lambda a:np.require(a,dtype=self.dtype,requirements=['C','W'])
        feed=dict(msa_act=native(m[kept]),msa_mask=np.require(mask[kept],requirements=['C','W']),
            pair_act=np.array(z,dtype=self.dtype,order='C',copy=True),pair_mask=np.require(pmask,requirements=['C','W']))
        if self.native_runner is not None:
          if getattr(self,'native_parameter_path',path)!=path:
            raise ValueError('Native stack parameter path mismatch')
          out=self.native_runner.predict(feed)
          self.native_timings.append({k:out[k] for k in ('native_wall_s','stage_s','backing_matches') if k in out})
          for key,name in [('msa_act','msa_out'),('pair_act','pair_out')]:
            value=out[name]
            if value.dtype!=self.dtype or value.shape!=feed[key].shape:
              raise ValueError('Invalid native loop output contract')
            feed[key]=value
        else:
          for i in range(self.layers):
            for stage in self.stages:
              values=dict(self.weights[(path,i)][stage])
              values.update((k,v) for k,v in feed.items() if k in self.weight_names[stage])
              out=self.models[stage].predict(values)['out']
              if out.dtype!=self.dtype:
                raise ValueError('Invalid native stack output contract')
              feed['pair_act' if stage=='opm_pair' else 'msa_act']=out
        self.calls+=1;self.executed_layers+=self.layers
        result=np.ascontiguousarray(feed['msa_act'][inverse],dtype=m.dtype),np.ascontiguousarray(feed['pair_act'],dtype=z.dtype)
        if getattr(self,'capture',False):self.last_arrays=result
        return result
      except Exception as exc:self.disabled=True;reason=repr(exc)
    self.fallbacks.append(dict(reason=reason))
    # Restart from the full, unchanged stack entry, never partially updated state.
    fm,fz=(np.array(a,dtype=np.float32,copy=True) for a in (original_entry if original_entry is not None else (m,z)))
    compact=getattr(self.runtime,'compact_main_msa',False)
    try:
      self.runtime.compact_main_msa=False
      for i in range(self.layers):fm,fz=self.original(path,i,fm,mask,fz,pmask)
    finally:self.runtime.compact_main_msa=compact if not self.disabled else False
    return np.ascontiguousarray(fm,dtype=m.dtype),np.ascontiguousarray(fz,dtype=z.dtype)

  def report(self):
    return dict(calls=self.calls,executed_layers=self.executed_layers,fallbacks=self.fallbacks,
        disabled=self.disabled,io_dtype=str(np.dtype(self.dtype)),layers=self.layers,
        native_loop=self.native_runner is not None,native_timings=self.native_timings,
        backing_matches_total=sum(p.get('backing_matches',0) for p in self.native_timings),
        experimental_only=True,native_fallback_count='UNMEASURED',energy='UNMEASURED',
        actual_ane_utilization='UNMEASURED')


class SurgicalMain:
  """Benchmark-only three shared models: GPU attention, NE MLP, GPU OPM/Pair.

  Uses the original compaction guard and full GPU callback on any unsupported
  shape or native error. No production runtime selects this class.
  """
  def __init__(self, runtime, models, weight_names):
    self.runtime=runtime;self.models=models;self.weight_names=weight_names
    self.original=runtime.run_evoformer_block_fused
    self.calls=0;self.fallbacks=[];self.disabled=False

  @classmethod
  def load(cls,runtime,report):
    import coremltools as ct
    models={};names={}
    if report['status']!='OBSERVED_NOT_ACCEPTED' or report['ANECCompile_FAILED_count']:
      raise ValueError('Candidate native report is not compiler-clean')
    if {m['stage'] for m in report['models']}!={'row_col','msa','opm_pair'}:
      raise ValueError('Unexpected surgical model set')
    for item in report['models']:
      stage=item['stage'];unit=ct.ComputeUnit.CPU_AND_NE if stage=='msa' else ct.ComputeUnit.CPU_AND_GPU
      if not item['runtime_weights']:raise ValueError('Full model requires shared runtime weights')
      models[stage]=ct.models.CompiledMLModel(item['compiled_path'],compute_units=unit)
      # The opt-in exporter saves the sibling package with the exact interface.
      package=item['compiled_path'].replace('.mlmodelc','.mlpackage')
      spec=ct.models.utils.load_spec(package+'/Data/com.apple.CoreML/model.mlmodel')
      names[stage]={v.name for v in spec.description.input}
    return cls(runtime,models,names)

  def __call__(self,path,index,m,mask,z,pmask):
    from alphafold.model.msa_compaction import main_msa_plan
    reason='disabled_after_native_error' if self.disabled else None
    if not self.disabled:
      plan,reason=main_msa_plan(m,mask)
      if plan is not None and len(plan[0])==342 and m.shape[1:]==(238,256) and z.shape==(238,238,128):
        kept,inverse=plan;key=(path,int(index))
        try:
          weights={**self.runtime._msa_opm_weights[key],**self.runtime._pair_weights[key]}
          # JAX callbacks may supply read-only host views. The retained native
          # bridge requests mutable_data even though predict treats inputs as
          # values. Copy only where C-contiguous writable ownership is absent.
          native=lambda a:np.require(a,dtype=np.float32,requirements=['C','W'])
          feed=dict(msa_act=native(m[kept]),msa_mask=native(mask[kept]),
              pair_act=native(z),pair_mask=native(pmask))
          for stage in ('row_col','msa','opm_pair'):
            out=self.models[stage].predict({k:v for k,v in {**feed,**weights}.items() if k in self.weight_names[stage]})['out']
            feed['pair_act' if stage=='opm_pair' else 'msa_act']=out
          self.calls+=1
          self.runtime.compaction_counts['surgical_executed']=self.runtime.compaction_counts.get('surgical_executed',0)+1
          return np.ascontiguousarray(feed['msa_act'][inverse]),np.ascontiguousarray(feed['pair_act'])
        except Exception as exc:
          self.disabled=True;reason=repr(exc)
    self.fallbacks.append(dict(layer=int(index),reason=reason or 'unsupported_shape'))
    return self.original(path,index,m,mask,z,pmask)

  def report(self):
    return dict(calls=self.calls,fallbacks=self.fallbacks,disabled=self.disabled,
        architecture='Two shared GPU models plus one shared runtime-matmul NE MSA transition; zero ANE sigmoid; Extra unchanged',
        experimental_only=True,engineering_acceptance='NOT_VERIFIED')


def pipeline_extra(transition, partial_opm, feed, chunk_size, executor,
                   output_bias, fallback=None):
  """Overlap transition k with OPM k-1; drain native work before fallback.

  Partial OPM excludes bias and denominator. Accumulate in float32 and apply
  the original bias once, including for empty masks. No rows are discarded.
  """
  pending=None
  try:
    if chunk_size<1 or feed['msa_act'].shape[0]%chunk_size:
      raise ValueError('Pipeline requires complete fixed-size chunks')
    outputs=[];partials=[]
    for lo in range(0,feed['msa_act'].shape[0],chunk_size):
      part=dict(feed,msa_act=feed['msa_act'][lo:lo+chunk_size].copy(),
                msa_mask=feed['msa_mask'][lo:lo+chunk_size].copy())
      out=transition(part)['out'];outputs.append(out)
      if pending is not None:partials.append(pending.result()['out']);pending=None
      pending=executor.submit(partial_opm,dict(part,msa_act=out))
    if pending is not None:partials.append(pending.result()['out']);pending=None
    if not outputs:raise ValueError('Empty pipeline input')
    mask=np.asarray(feed['msa_mask'],np.float32)
    denom=mask.T@mask+np.float32(1e-3)
    pair=np.asarray(feed['pair_act'],np.float32)+(sum(np.asarray(v,np.float32) for v in partials)+output_bias)/denom[...,None]
    return dict(msa_out=np.concatenate(outputs),pair_out=pair)
  except Exception:
    if pending is not None:
      try:pending.result()
      except Exception:pass
    if fallback is not None:return fallback(feed)
    raise
