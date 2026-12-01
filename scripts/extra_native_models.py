"""One-block Extra native diagnostic model builders; no production dispatch."""
from collections import OrderedDict
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import Program,Function,types
from alphafold.model import macos_coreml as cm
from alphafold.model.macos_coreml_heterogeneous import emit_hwc

def build(weights,stage):
  # The fused control retains the production manual LN + transition + partial
  # OPM algebra; fp16 public I/O and native scheduling are the new control.
  keys=[k for k in weights if k.startswith(('mt_',) if stage=='transition' else ('op_',) if stage=='partial_opm' else ('mt_','op_')) and k!='op_ob']
  if stage=='transition':keys=[k for k in keys if k not in ('mt_ln_s','mt_ln_b')]
  ins=OrderedDict(msa_act=mb.placeholder(shape=(512,238,64),dtype=types.fp16))
  if stage!='transition':ins['msa_mask']=mb.placeholder(shape=(512,238),dtype=types.fp32)
  for k in keys:ins[k]=mb.placeholder(shape=weights[k].shape,dtype=types.fp16)
  prog=Program()
  with Function(ins,opset_version=ct.target.macOS15) as f:
    m=mb.cast(x=f.inputs['msa_act'],dtype='fp32');mask=f.inputs.get('msa_mask')
    w={k:mb.cast(x=f.inputs[k],dtype='fp32') for k in keys}
    if stage=='transition':
      a=mb.layer_norm(x=m,axes=[-1],epsilon=np.float32(1e-5))
      a=mb.relu(x=cm._mil_linear_param(a,w['mt_t1_w'],w['mt_t1_b']))
      out=[mb.add(x=m,y=cm._mil_linear_param(a,w['mt_t2_w'],w['mt_t2_b']))];names=['out']
    elif stage=='partial_opm':
      out=[emit_hwc(m,mask,None,None,(w,{}),'opm',partial_opm=True,extra=True)];names=['out']
    else:
      m=emit_hwc(m,mask,None,None,(w,{}),'msa',extra=True)
      out=[m,emit_hwc(m,mask,None,None,(w,{}),'opm',partial_opm=True,extra=True)];names=['msa_out','opm_partial']
    f.set_outputs([mb.identity(x=mb.cast(x=v,dtype='fp16'),name=n) for v,n in zip(out,names)])
  prog.add_function('main',f)
  return ct.convert(prog,convert_to='mlprogram',minimum_deployment_target=ct.target.macOS15,
    inputs=[ct.TensorType(name=k,dtype=np.float32 if k=='msa_mask' else np.float16) for k in ins],
    outputs=[ct.TensorType(name=n,dtype=np.float16) for n in names],compute_precision=ct.precision.FLOAT16,
    compute_units=ct.ComputeUnit.CPU_AND_NE if stage=='transition' else ct.ComputeUnit.CPU_AND_GPU,skip_model_load=True)
