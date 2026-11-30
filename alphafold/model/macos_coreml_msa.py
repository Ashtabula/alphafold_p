"""Experimental complete NCHW MSA+OPM graph, with ordinary/global columns.

No row compaction or production dispatch. All keys, query rows, residuals,
normalization, masks and OPM biases are retained. The Pair stack still follows
this graph; this module alone is not a complete Evoformer iteration.
"""
from collections import OrderedDict

import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import Program, Function
import numpy as np

from alphafold.model import macos_coreml as cm, macos_coreml_pair as cp


def flat_weights(layer_params, prefix, *, extra=False):
  if extra:
    extracted = cm.extract_extra_msa_weights(layer_params, prefix)
    weights = {k: v for group in ('row', 'pair_bias', 'col', 'trans_opm')
               for k, v in extracted[group].items()}
    weights['op_ob'] = extracted['op_ob']
  else:
    weights = cm.extract_msa_opm_weights(layer_params, prefix)
  weights['op_o_w'] = weights.pop('op_ow')
  weights['op_o_b'] = weights.pop('op_ob')
  return weights


def build_msa_opm_nchw(num_seq, num_res, weights, *, extra=False,
                        num_head=8, runtime_weights=False,
                        row_chunk=None,
                        precision=ct.precision.FLOAT16,
                        compute_units=ct.ComputeUnit.CPU_AND_GPU,
                        skip_model_load=False):
  values = cp.nchw_weights(weights)
  mask_value = np.float32(-1e9 if precision == ct.precision.FLOAT32 else cm.SOFTMAX_MASK_VALUE)
  c_m = values['mr_qn_s'].shape[1]
  c_z = values['mr_fn_s'].shape[1]
  co = values['op_lp_w'].shape[0]
  inputs = OrderedDict(msa_act=mb.placeholder(shape=(1, c_m, num_seq, num_res)),
                       msa_mask=mb.placeholder(shape=(1, 1, num_seq, num_res)),
                       pair_act=mb.placeholder(shape=(1, c_z, num_res, num_res)))
  if runtime_weights:
    inputs.update((name, mb.placeholder(shape=value.shape)) for name, value in values.items())
  program = Program()
  with Function(inputs, opset_version=ct.target.macOS15) as function:
    w = {name: function.inputs[name] for name in values} if runtime_weights else values
    def ln(x, prefix):
      return cm._layer_norm_nchw(x, w[prefix + '_s'], w[prefix + '_b'])
    def proj(x, prefix, bias=True):
      args = dict(x=x, weight=w[prefix + '_w'])
      if bias:
        args['bias'] = w[prefix + '_b']
      return mb.conv(**args)
    def attention(a, mask, prefix, biases=None):
      q, k, v = [mb.split(x=proj(a, prefix + '_' + key, False), num_splits=num_head, axis=1)
                 for key in ('q', 'k', 'v')]
      valid = mb.greater(x=mb.transpose(x=mask, perm=[0, 2, 1, 3]), y=np.float32(0))
      dim = values[prefix + '_q_w'].shape[0] // num_head
      contexts = []
      for h in range(num_head):
        qq, kk, vv = [mb.transpose(x=t[h], perm=[0, 2, 3, 1]) for t in (q, k, v)]
        logits = mb.mul(x=mb.matmul(x=qq, y=kk, transpose_y=True), y=np.float32(dim ** -0.5))
        if biases is not None:
          logits = mb.add(x=logits, y=biases[h])
        logits = mb.select(cond=valid, a=logits, b=mask_value)
        context = mb.matmul(x=mb.softmax(x=logits, axis=-1), y=vv)
        contexts.append(mb.transpose(x=context, perm=[0, 3, 1, 2]))
      return proj(mb.mul(x=mb.concat(values=contexts, axis=1),
                         y=mb.sigmoid(x=proj(a, prefix + '_g'))), prefix + '_o')
    msa, mask, pair = [function.inputs[name] for name in ('msa_act', 'msa_mask', 'pair_act')]
    biases = mb.split(x=proj(ln(pair, 'mr_fn'), 'mr_fb', False), num_splits=num_head, axis=1)
    row_norm = ln(msa, 'mr_qn')
    if row_chunk is not None and row_chunk < num_seq:
      if row_chunk < 1:
        raise ValueError('row_chunk must be positive')
      updates = []
      for start in range(0, num_seq, row_chunk):
        stop = min(start + row_chunk, num_seq)
        a_chunk = mb.slice_by_index(x=row_norm, begin=[0, 0, start, 0], end=[1, c_m, stop, num_res])
        m_chunk = mb.slice_by_index(x=mask, begin=[0, 0, start, 0], end=[1, 1, stop, num_res])
        updates.append(attention(a_chunk, m_chunk, 'mr', biases))
      row_update = mb.concat(values=updates, axis=2)
    else:
      row_update = attention(row_norm, mask, 'mr', biases)
    msa = mb.add(x=msa, y=row_update, name='row_out')
    row_out = msa
    transposed = mb.transpose(x=msa, perm=[0, 1, 3, 2])
    col_mask = mb.transpose(x=mask, perm=[0, 1, 3, 2])
    a = ln(transposed, 'mc_qn')
    if extra:
      # Shared K/V for GlobalAttention; q_w already contains the original scale.
      denom = mb.maximum(x=mb.reduce_sum(x=col_mask, axes=[3], keep_dims=True), y=np.float32(1e-5))
      average = mb.real_div(x=mb.reduce_sum(x=mb.mul(x=a, y=col_mask), axes=[3], keep_dims=True), y=denom)
      queries = mb.split(x=proj(average, 'mc_q', False), num_splits=num_head, axis=1)
      keys, vals = [mb.transpose(x=proj(a, 'mc_' + key, False), perm=[0, 2, 3, 1]) for key in ('k', 'v')]
      valid = mb.greater(x=mb.transpose(x=col_mask, perm=[0, 2, 1, 3]), y=np.float32(0))
      contexts = []
      for q in queries:
        q = mb.transpose(x=q, perm=[0, 2, 3, 1])
        logits = mb.matmul(x=q, y=keys, transpose_y=True)
        logits = mb.select(cond=valid, a=logits, b=mask_value)
        context = mb.matmul(x=mb.softmax(x=logits, axis=-1), y=vals)
        contexts.append(mb.transpose(x=context, perm=[0, 3, 1, 2]))
      update = proj(mb.mul(x=mb.concat(values=contexts, axis=1), y=mb.sigmoid(x=proj(a, 'mc_g'))), 'mc_o')
    else:
      update = attention(a, col_mask, 'mc')
    msa = mb.add(x=msa, y=mb.transpose(x=update, perm=[0, 1, 3, 2]), name='col_out')
    col_out = msa
    msa = mb.add(x=msa, y=proj(mb.relu(x=proj(ln(msa, 'mt_ln'), 'mt_t1')), 'mt_t2'), name='msa_out')
    normalized = ln(msa, 'op_ln')
    left = mb.mul(x=proj(normalized, 'op_lp'), y=mask)
    right = mb.mul(x=proj(normalized, 'op_rp'), y=mask)
    left = mb.reshape(x=mb.transpose(x=left, perm=[0, 3, 1, 2]), shape=[1, num_res * co, num_seq])
    right = mb.reshape(x=mb.transpose(x=right, perm=[0, 2, 3, 1]), shape=[1, num_seq, num_res * co])
    outer = mb.reshape(x=mb.matmul(x=left, y=right), shape=[1, num_res, co, num_res, co])
    outer = mb.reshape(x=mb.transpose(x=outer, perm=[0, 2, 4, 1, 3]), shape=[1, co * co, num_res, num_res])
    mask_matrix = mb.squeeze(x=mask, axes=[1])
    norm = mb.expand_dims(x=mb.matmul(x=mask_matrix, y=mask_matrix, transpose_x=True), axes=[1])
    norm = mb.add(x=norm, y=np.float32(1e-3))
    # Output bias precedes normalization, including all-masked input cases.
    pair = mb.add(x=pair, y=mb.real_div(x=proj(outer, 'op_o'), y=norm), name='pair_out')
    function.set_outputs([row_out, col_out, msa, pair])
  program.add_function('main', function)
  return ct.convert(program, convert_to='mlprogram', minimum_deployment_target=ct.target.macOS15,
                    compute_precision=precision, compute_units=compute_units,
                    skip_model_load=skip_model_load)
