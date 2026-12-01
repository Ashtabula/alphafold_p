"""Locate fp16 hazards on authentic Haiku intermediates, without adoption.

NumPy emulates rounding/square range only; this is not native accumulation or
device execution evidence. Native complete-graph comparisons are separate.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure

def main():
  build,_=configure()
  import numpy as np
  from alphafold.model import data,macos_coreml as cm
  from scripts.probe_complete_msa import jax_msa_function
  from scripts.probe_complete_pair import jax_pair_function
  from scripts.benchmark_macos_gfp_scale import HeartbeatTicker,parity_metrics
  capture=build/'parity-c2-capture'
  work=build/'parity-c2-precision-range';work.mkdir(exist_ok=False)
  report=dict(scope='Float32 Haiku arrays and NumPy fp16 range/rounding diagnostics only',
              native_accumulation='UNMEASURED by this script',records=[])
  ticker=HeartbeatTicker('parity');ticker.start()
  def inspect(x,layer,stage):
    x=np.asarray(x,dtype=np.float32)
    diff=x-x.mean(axis=-1,keepdims=True)
    var=np.mean(diff*diff,axis=-1,keepdims=True)
    with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
      half=x.astype(np.float16)
      hd=(half-half.mean(axis=-1,keepdims=True)).astype(np.float16)
      square=(hd*hd).astype(np.float16)
      hv=square.mean(axis=-1,keepdims=True).astype(np.float16)
      normalized=(hd/np.sqrt(hv+np.float16(1e-5))).astype(np.float32)
    reference=diff/np.sqrt(var+np.float32(1e-5))
    report['records'].append(dict(layer=layer,stage=stage,shape=list(x.shape),
        max_abs=float(np.max(np.abs(x))),max_abs_centered=float(np.max(np.abs(diff))),
        fp16_input_nonfinite=int(np.sum(~np.isfinite(half))),
        fp16_square_nonfinite=int(np.sum(~np.isfinite(square))),
        fp16_variance_nonfinite=int(np.sum(~np.isfinite(hv))),
        normalized_parity=parity_metrics(reference,normalized) if np.all(np.isfinite(normalized)) else 'NONFINITE'))
    return reference
  try:
    params=data.get_model_haiku_params('model_3_ptm',str(build/'gfp_inputs'))
    prefix='alphafold/alphafold_iteration/evoformer/evoformer_iteration'
    mf=jax_msa_function();pf=jax_pair_function()
    for i in range(2):
      path=capture/f'main-layer-{i}.npz'
      a=np.load(path);m,mask,z,pm=[a[k] for k in ('msa_act','msa_mask','pair_act','pair_mask')]
      lp=cm._slice_layer_params(params,prefix,i)
      pa={k[len(prefix)+1:]:v for k,v in lp.items() if k.startswith(prefix+'/')}
      row,col,m,op=[np.asarray(v) for v in mf(pa,m,mask,z)]
      pairs=[np.asarray(v) for v in pf(pa,op,pm)]
      for stage,x in [('row_norm',a['msa_act']),('column_norm',row),('transition_norm',col),('opm_norm',m)]:inspect(x,i,stage)
      w=cm.extract_pair_stack_weights(lp,prefix)
      for stage,x in [('tmo',op),('tmi',pairs[0])]:
        n=inspect(x,i,stage+'_input_norm')
        n=n*w[stage+'_ln_s']+w[stage+'_ln_b']
        proj=lambda name:n@w[stage+'_'+name+'_w']+w[stage+'_'+name+'_b']
        sigmoid=lambda x:1/(1+np.exp(-x))
        left=proj('lp')*pm[...,None]*sigmoid(proj('lg'))
        right=proj('rp')*pm[...,None]*sigmoid(proj('rg'))
        if stage=='tmo':product=np.einsum('ikc,jkc->ijc',left,right)
        else:product=np.einsum('kjc,kic->ijc',left,right)
        inspect(product,i,stage+'_accumulation_center_norm')
        # Equal complete contractions after operand rounding, with float32
        # accumulation. This separates operand range from native accumulator
        # precision; it does not claim to emulate the ANE accumulator.
        lh=left.astype(np.float16).astype(np.float32)
        rh=right.astype(np.float16).astype(np.float32)
        rounded=(np.einsum('ikc,jkc->ijc',lh,rh) if stage=='tmo' else
                 np.einsum('kjc,kic->ijc',lh,rh))
        report['records'][-1]['rounded_operands_fp32_accumulator_parity']=parity_metrics(product,rounded)
      for stage,x in [('tas_input_norm',pairs[1]),('tae_input_norm',pairs[2]),('pair_transition_norm',pairs[3])]:inspect(x,i,stage)
    report['status']='OBSERVED_NOT_ACCEPTED'
  finally:
    ticker.stop()
    (work/'report.json').write_text(json.dumps(report,indent=2))
    print(work/'report.json')
if __name__=='__main__':main()
