"""Opt-in MLP/partial OPM pipeline; no inference runtime dispatch."""
import numpy as np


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
