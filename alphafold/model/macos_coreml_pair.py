"""Experimental complete Pair stack in NCHW; never enabled by default.

The five residual updates retain their order. Channel-last linear projections
become identical 1x1 convolutions (W[in,out] -> W[out,in,1,1]); channel
normalization and triangle contractions preserve their original axes. Attention
is split by head, without changing the key set or dropping masked activations.
Constant weights cover one complete Pair stack, not consecutive Evoformer
layers: MSA/OPM operations must still intervene between Pair stacks.
"""
from collections import OrderedDict

import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import Program, Function
import numpy as np

from alphafold.model import macos_coreml as cm


STAGES = ('tmo', 'tmi', 'tas', 'tae', 'pt')


def nchw_weights(weights):
  """Owned writable fp32 buffers; no modification of pretrained parameters."""
  result = {}
  for name, value in weights.items():
    value = np.asarray(value, dtype=np.float32)
    if name.endswith('_w'):
      value = value.T[:, :, None, None]
    elif name.endswith('_s') or name.endswith('_b'):
      # Convolution bias must be a vector; normalization broadcasts in NCHW.
      value = value.reshape(-1) if name.endswith('_b') and not any(
          token in name for token in ('_ln_', '_cln_', '_qn_', '_fn_')) else value.reshape(1, -1, 1, 1)
    result[name] = np.array(value, dtype=np.float32, order='C', copy=True)
  return result


def build_pair_stack_nchw(num_res, weights, *, runtime_weights=False,
                          num_head=4, precision=ct.precision.FLOAT16,
                          compute_units=ct.ComputeUnit.CPU_AND_GPU,
                          skip_model_load=False, expose_stages=False,
                          stages=STAGES):
  """One full Pair stack, reusable runtime weights or one layer's constants."""
  stages = tuple(stages)
  if not stages or stages not in tuple(STAGES[i:j] for i in range(5) for j in range(i+1,6)):
    raise ValueError('Pair partition must be a nonempty contiguous stage sequence')
  values = nchw_weights(weights)
  mask_value = np.float32(-1e9 if precision == ct.precision.FLOAT32 else cm.SOFTMAX_MASK_VALUE)
  channels = values['pt_ln_s'].shape[1]
  inputs = OrderedDict(pair_act=mb.placeholder(shape=(1, channels, num_res, num_res)),
                       pair_mask=mb.placeholder(shape=(1, 1, num_res, num_res)))
  if runtime_weights:
    inputs.update((name, mb.placeholder(shape=value.shape)) for name, value in values.items())
  program = Program()
  with Function(inputs, opset_version=ct.target.macOS15) as function:
    w = {name: function.inputs[name] for name in values} if runtime_weights else values
    def ln(x, prefix):
      return cm._layer_norm_nchw(x, w[prefix + '_s'], w[prefix + '_b'])
    def proj(x, prefix, bias=True):
      kwargs = dict(x=x, weight=w[prefix + '_w'])
      if bias:
        kwargs['bias'] = w[prefix + '_b']
      return mb.conv(**kwargs)
    z, mask = function.inputs['pair_act'], function.inputs['pair_mask']
    outputs = []
    for stage in ('tmo', 'tmi'):
      if stage not in stages:
        continue
      a = ln(z, stage + '_ln')
      left = mb.mul(x=mb.mul(x=proj(a, stage + '_lp'), y=mask),
                    y=mb.sigmoid(x=proj(a, stage + '_lg')))
      right = mb.mul(x=mb.mul(x=proj(a, stage + '_rp'), y=mask),
                     y=mb.sigmoid(x=proj(a, stage + '_rg')))
      if stage == 'tmo':
        product = mb.matmul(x=left, y=right, transpose_y=True)
      else:
        product = mb.matmul(x=right, y=left, transpose_x=True)
      update = proj(ln(product, stage + '_cln'), stage + '_op')
      z = mb.add(x=z, y=mb.mul(x=update, y=mb.sigmoid(x=proj(a, stage + '_gb'))), name=stage)
      outputs.append(z)
    for stage in ('tas', 'tae'):
      if stage not in stages:
        continue
      a = mb.transpose(x=z, perm=[0, 1, 3, 2]) if stage == 'tae' else z
      key_mask = mb.transpose(x=mask, perm=[0, 1, 3, 2]) if stage == 'tae' else mask
      a = ln(a, stage + '_qn')
      biases = mb.split(x=proj(a, stage + '_fb', False), num_splits=num_head, axis=1)
      q, k, v = [mb.split(x=proj(a, stage + '_' + key, False),
                          num_splits=num_head, axis=1) for key in ('q', 'k', 'v')]
      contexts = []
      d = values[stage + '_q_w'].shape[0] // num_head
      # [1, i, j, d] @ [1, i, d, k], with pair bias [1,1,j,k].
      valid = mb.greater(x=mb.transpose(x=key_mask, perm=[0, 2, 1, 3]), y=np.float32(0))
      for head in range(num_head):
        qq, kk, vv = [mb.transpose(x=t[head], perm=[0, 2, 3, 1]) for t in (q, k, v)]
        logits = mb.add(x=mb.mul(x=mb.matmul(x=qq, y=kk, transpose_y=True),
                                y=np.float32(d ** -0.5)), y=biases[head])
        # Replace every invalid logit, including pair bias. Empty key rows
        # become a uniform distribution over all V, matching the JAX path.
        logits = mb.select(cond=valid, a=logits, b=mask_value)
        context = mb.matmul(x=mb.softmax(x=logits, axis=-1), y=vv)
        contexts.append(mb.transpose(x=context, perm=[0, 3, 1, 2]))
      context = mb.concat(values=contexts, axis=1)
      update = proj(mb.mul(x=context, y=mb.sigmoid(x=proj(a, stage + '_g'))), stage + '_o')
      if stage == 'tae':
        update = mb.transpose(x=update, perm=[0, 1, 3, 2])
      z = mb.add(x=z, y=update, name=stage)
      outputs.append(z)
    if 'pt' in stages:
      a = mb.relu(x=proj(ln(z, 'pt_ln'), 'pt_t1'))
      z = mb.add(x=z, y=proj(a, 'pt_t2'), name='out')
      outputs.append(z)
    function.set_outputs(outputs if expose_stages else [z])
  program.add_function('main', function)
  return ct.convert(program, convert_to='mlprogram', minimum_deployment_target=ct.target.macOS15,
                    compute_precision=precision, compute_units=compute_units,
                    skip_model_load=skip_model_load)
