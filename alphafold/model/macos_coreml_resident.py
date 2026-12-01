"""Opt-in constant resident Evoformer experiment. No production dispatch.

Kernels preserve complete MSA/OPM and five Pair residual updates. OPM supports
channel-loop and opt-in residue-blocked lowerings with real-arithmetic
equivalence. Unscaled blocked OPM has a retained native range failure; its
opt-in power-of-two preconditioning must be validated on each accepted path.
SDPA uses explicit empty-key handling to retain uniform attention.
"""
from collections import OrderedDict
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import Program, Function
from alphafold.model import macos_coreml as cm, macos_coreml_pair as cp

def normalize(x, scale, offset, mode):
  if mode == 'legacy':
    return cm._layer_norm_nchw(x, scale, offset)
  if mode == 'native':
    normalized = mb.layer_norm(x=x, axes=[1], epsilon=np.float32(1e-5))
    return mb.add(x=mb.mul(x=normalized, y=scale), y=offset)
  raise ValueError('Unknown normalization mode')

def attend(q, k, v, valid, bias, mode, mask_value):
  if mode == 'sdpa':
    # A completely masked key row has uniform attention in Haiku. Set Q=0
    # and every additive mask entry=0 for that row, including pair bias.
    count = mb.reduce_sum(x=mb.cast(x=valid, dtype='fp32'), axes=[-1], keep_dims=True)
    nonempty = mb.greater(x=count, y=np.float32(0))
    q = mb.select(cond=nonempty, a=q, b=np.float32(0))
    zero = mb.mul(x=mb.cast(x=valid, dtype='fp32'), y=np.float32(0))
    additive = mb.select(cond=valid, a=zero if bias is None else bias,
                         b=mb.add(x=zero, y=np.float32(-np.inf)))
    additive = mb.select(cond=nonempty, a=additive, b=np.float32(0))
    return mb.scaled_dot_product_attention(query=q, key=k, value=v, attn_mask=additive)
  if mode != 'explicit':
    raise ValueError('Unknown attention mode')
  logits = mb.mul(x=mb.matmul(x=q, y=k, transpose_y=True), y=np.float32(q.shape[-1] ** -0.5))
  if bias is not None:
    logits = mb.add(x=logits, y=bias)
  logits = mb.select(cond=valid, a=logits, b=mask_value)
  return mb.matmul(x=mb.softmax(x=logits, axis=-1), y=v)

def batched_attention(a, mask, prefix, heads, values, proj, bias=None, mode='sdpa'):
  """NCHW -> [batch,heads,length,dim] with rank-4 reshapes only."""
  _,_,batch,length=a.shape
  dim=values[prefix+'_q_w'].shape[0]//heads
  q,k,v=[mb.transpose(x=mb.reshape(x=proj(a,prefix+'_'+key,False),
      shape=[heads,dim,batch,length]),perm=[2,0,3,1]) for key in ('q','k','v')]
  valid=mb.greater(x=mb.transpose(x=mask,perm=[2,0,1,3]),y=np.float32(0))
  if mode == 'explicit_prescale':
    q=mb.mul(x=q,y=np.float32(dim**-0.5))
    logits=mb.matmul(x=q,y=k,transpose_y=True)
    if bias is not None:
      logits=mb.add(x=logits,y=bias)
    logits=mb.select(cond=valid,a=logits,b=np.float32(cm.SOFTMAX_MASK_VALUE))
    context=mb.matmul(x=mb.softmax(x=logits,axis=-1),y=v)
  else:
    context=attend(q,k,v,valid,bias,mode,np.float32(cm.SOFTMAX_MASK_VALUE))
  context=mb.reshape(x=mb.transpose(x=context,perm=[1,3,0,2]),
                     shape=[1,heads*dim,batch,length])
  return proj(mb.mul(x=context,y=mb.sigmoid(x=proj(a,prefix+'_g'))),prefix+'_o')

def emit_msa(msa, mask, pair, values, *, norm='native', attention='explicit', row_chunk=None,
             col_chunk=None, extra=False,
             stages=('row','col','msa','opm'), opm_tile=None, opm_scale=1, partial_opm=False):
  w=values
  num_head=8
  c_m, num_seq, num_res=msa.shape[1:]
  co=values['op_lp_w'].shape[0]
  mask_value=np.float32(cm.SOFTMAX_MASK_VALUE)
  def ln(x, prefix):
    return normalize(x, w[prefix + '_s'], w[prefix + '_b'], norm)
  def proj(x, prefix, bias=True):
    args = dict(x=x, weight=w[prefix + '_w'])
    if bias:
      args['bias'] = w[prefix + '_b']
    return mb.conv(**args)
  def attention_update(a, mask, prefix, biases=None):
    if attention in ('sdpa_batched','explicit_batched','explicit_prescale'):
      bias=None if biases is None else mb.concat(values=biases,axis=1)
      mode={'sdpa_batched':'sdpa','explicit_batched':'explicit','explicit_prescale':'explicit_prescale'}[attention]
      return batched_attention(a,mask,prefix,num_head,values,proj,bias,mode)
    q, k, v = [mb.split(x=proj(a, prefix + '_' + key, False), num_splits=num_head, axis=1)
               for key in ('q', 'k', 'v')]
    valid = mb.greater(x=mb.transpose(x=mask, perm=[0, 2, 1, 3]), y=np.float32(0))
    dim = values[prefix + '_q_w'].shape[0] // num_head
    contexts = []
    for h in range(num_head):
      qq, kk, vv = [mb.transpose(x=t[h], perm=[0, 2, 3, 1]) for t in (q, k, v)]
      context = attend(qq, kk, vv, valid, None if biases is None else biases[h], attention, mask_value)
      contexts.append(mb.transpose(x=context, perm=[0, 3, 1, 2]))
    return proj(mb.mul(x=mb.concat(values=contexts, axis=1),
                       y=mb.sigmoid(x=proj(a, prefix + '_g'))), prefix + '_o')
  if 'row' in stages:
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
        updates.append(attention_update(a_chunk, m_chunk, 'mr', biases))
      row_update = mb.concat(values=updates, axis=2)
    else:
      row_update = attention_update(row_norm, mask, 'mr', biases)
    msa = mb.add(x=msa, y=row_update)
  row_out = msa
  if 'col' in stages:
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
      if col_chunk is not None and col_chunk < num_res:
        if col_chunk < 1:raise ValueError('col_chunk must be positive')
        updates=[]
        for start in range(0,num_res,col_chunk):
          stop=min(start+col_chunk,num_res)
          ac=mb.slice_by_index(x=a,begin=[0,0,start,0],end=[1,c_m,stop,num_seq])
          mc=mb.slice_by_index(x=col_mask,begin=[0,0,start,0],end=[1,1,stop,num_seq])
          updates.append(attention_update(ac,mc,'mc'))
        update=mb.concat(values=updates,axis=2)
      else:
        update = attention_update(a, col_mask, 'mc')
    msa = mb.add(x=msa, y=mb.transpose(x=update, perm=[0, 1, 3, 2]))
  col_out = msa
  if 'msa' in stages:
    msa = mb.add(x=msa, y=proj(mb.relu(x=proj(ln(msa, 'mt_ln'), 'mt_t1')), 'mt_t2'))
  if 'opm' in stages:
    normalized = ln(msa, 'op_ln')
    left = mb.mul(x=proj(normalized, 'op_lp'), y=mask)
    right = mb.mul(x=proj(normalized, 'op_rp'), y=mask)
    if opm_scale not in (1,16):
      raise ValueError('Experimental OPM range scale must be 1 or 16')
    if opm_scale != 1:
      # Power-of-two range preconditioning. (P+b)/D equals
      # ((P/16+b/16)/D)*16. Bias remains before the original denominator,
      # including its unchanged 1e-3 epsilon and all-masked behavior.
      left=mb.mul(x=left,y=np.float32(1/opm_scale))
    output_bias=(w['op_o_b']/opm_scale if isinstance(w['op_o_b'],np.ndarray)
                 else mb.mul(x=w['op_o_b'],y=np.float32(1/opm_scale)))
    # Contract one left projection channel at a time. Largest product is
    # [1, co, N, N], never [1, N*co, N*co] or a rank-5 tensor.
    if opm_tile is None:
      pieces = mb.split(x=left, num_splits=co, axis=1)
      projected = None
      for channel in range(co):
        product = mb.matmul(x=mb.transpose(x=pieces[channel], perm=[0, 1, 3, 2]), y=right)
        weight = w['op_o_w'][:, channel*co:(channel+1)*co, :, :]
        term = mb.conv(x=product, weight=weight)
        projected = term if projected is None else mb.add(x=projected, y=term)
      if not partial_opm:
        projected = mb.add(x=projected, y=mb.reshape(x=output_bias,shape=[1,-1,1,1]))
    else:
      if opm_tile < 1:
        raise ValueError('opm_tile must be positive')
      # Left [Q,co,S] and right [1,S,N*co]. Product axis order
      # [Q,left_co,N,right_co] -> [left_co,right_co,Q,N].
      r=mb.reshape(x=mb.transpose(x=right,perm=[0,2,3,1]),shape=[1,num_seq,num_res*co])
      tiles=[]
      for start in range(0,num_res,opm_tile):
        stop=min(start+opm_tile,num_res);qsize=stop-start
        l=mb.slice_by_index(x=left,begin=[0,0,0,start],end=[1,co,num_seq,stop])
        l=mb.reshape(x=mb.transpose(x=l,perm=[3,1,2,0]),shape=[qsize,co,num_seq])
        product=mb.matmul(x=l,y=r)
        product=mb.reshape(x=product,shape=[qsize,co,num_res,co])
        product=mb.reshape(x=mb.transpose(x=product,perm=[1,3,0,2]),shape=[1,co*co,qsize,num_res])
        kwargs={} if partial_opm else dict(bias=output_bias)
        tiles.append(mb.conv(x=product,weight=w['op_o_w'],**kwargs))
      projected=mb.concat(values=tiles,axis=2)
    if partial_opm:
      if opm_scale != 1:projected=mb.mul(x=projected,y=np.float32(opm_scale))
      return row_out,col_out,msa,projected
    mask_matrix = mb.squeeze(x=mask, axes=[1])
    norm = mb.expand_dims(x=mb.matmul(x=mask_matrix, y=mask_matrix, transpose_x=True), axes=[1])
    norm = mb.add(x=norm, y=np.float32(1e-3))
    # Output bias precedes normalization, including all-masked input cases.
    update=mb.real_div(x=projected,y=norm)
    if opm_scale != 1:
      update=mb.mul(x=update,y=np.float32(opm_scale))
    pair = mb.add(x=pair, y=update)
  return row_out, col_out, msa, pair

def emit_pair(z, mask, values, *, norm='native', attention='explicit', stages=None):
  w=values
  num_head=4
  stages=cp.STAGES if stages is None else stages
  mask_value=np.float32(cm.SOFTMAX_MASK_VALUE)
  def ln(x, prefix):
    return normalize(x, w[prefix + '_s'], w[prefix + '_b'], norm)
  def proj(x, prefix, bias=True):
    kwargs = dict(x=x, weight=w[prefix + '_w'])
    if bias:
      kwargs['bias'] = w[prefix + '_b']
    return mb.conv(**kwargs)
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
    z = mb.add(x=z, y=mb.mul(x=update, y=mb.sigmoid(x=proj(a, stage + '_gb'))))
    outputs.append(z)
  for stage in ('tas', 'tae'):
    if stage not in stages:
      continue
    a = mb.transpose(x=z, perm=[0, 1, 3, 2]) if stage == 'tae' else z
    key_mask = mb.transpose(x=mask, perm=[0, 1, 3, 2]) if stage == 'tae' else mask
    a = ln(a, stage + '_qn')
    if attention in ('sdpa_batched','explicit_batched','explicit_prescale'):
      mode={'sdpa_batched':'sdpa','explicit_batched':'explicit','explicit_prescale':'explicit_prescale'}[attention]
      update=batched_attention(a,key_mask,stage,num_head,values,proj,
                               proj(a,stage+'_fb',False),mode)
      if stage == 'tae':
        update=mb.transpose(x=update,perm=[0,1,3,2])
      z=mb.add(x=z,y=update)
      outputs.append(z)
      continue
    biases = mb.split(x=proj(a, stage + '_fb', False), num_splits=num_head, axis=1)
    q, k, v = [mb.split(x=proj(a, stage + '_' + key, False),
                        num_splits=num_head, axis=1) for key in ('q', 'k', 'v')]
    contexts = []
    d = values[stage + '_q_w'].shape[0] // num_head
    # [1, i, j, d] @ [1, i, d, k], with pair bias [1,1,j,k].
    valid = mb.greater(x=mb.transpose(x=key_mask, perm=[0, 2, 1, 3]), y=np.float32(0))
    for head in range(num_head):
      qq, kk, vv = [mb.transpose(x=t[head], perm=[0, 2, 3, 1]) for t in (q, k, v)]
      context = attend(qq, kk, vv, valid, biases[head], attention, mask_value)
      contexts.append(mb.transpose(x=context, perm=[0, 3, 1, 2]))
    context = mb.concat(values=contexts, axis=1)
    update = proj(mb.mul(x=context, y=mb.sigmoid(x=proj(a, stage + '_g'))), stage + '_o')
    if stage == 'tae':
      update = mb.transpose(x=update, perm=[0, 1, 3, 2])
    z = mb.add(x=z, y=update)
    outputs.append(z)
  if 'pt' in stages:
    a = mb.relu(x=proj(ln(z, 'pt_ln'), 'pt_t1'))
    z = mb.add(x=z, y=proj(a, 'pt_t2'))
    outputs.append(z)
  return outputs

def build_resident(num_seq, num_res, layers, *, norm='native', attention='explicit',
                   precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_GPU,
                   skip_model_load=True, expose_stages=False, opm_tile=None, opm_scale=1):
  if not 1 <= len(layers) <= 4:
    raise ValueError('Bounded resident experiment supports one to four layers')
  requested_norm=norm
  # On this native CPU backend, final-only fp32 graphs with layer_norm can
  # differ materially from Haiku while stage-export graphs match. The explicit
  # variance lowering passes the same final-only test without changing axes,
  # epsilon or output contract. GPU/ANE experiments keep the requested lowering.
  if compute_units == ct.ComputeUnit.CPU_ONLY and precision == ct.precision.FLOAT32 and norm == 'native':
    norm='legacy'
  values=[(cp.nchw_weights(m), cp.nchw_weights(p)) for m,p in layers]
  cm_=values[0][0]['mr_qn_s'].shape[1]
  cz=values[0][0]['mr_fn_s'].shape[1]
  inputs=OrderedDict(msa_act=mb.placeholder(shape=(1,cm_,num_seq,num_res)),
      msa_mask=mb.placeholder(shape=(1,1,num_seq,num_res)),
      pair_act=mb.placeholder(shape=(1,cz,num_res,num_res)),
      pair_mask=mb.placeholder(shape=(1,1,num_res,num_res)))
  program=Program()
  with Function(inputs, opset_version=ct.target.macOS15) as f:
    msa, mask, pair, pmask=[f.inputs[k] for k in inputs]
    outputs=[]
    for mw,pw in values:
      row,col,msa,pair=emit_msa(msa,mask,pair,mw,norm=norm,attention=attention,opm_tile=opm_tile,opm_scale=opm_scale)
      opm=pair
      pairs=emit_pair(pair,pmask,pw,norm=norm,attention=attention)
      pair=pairs[-1]
      if expose_stages:
        outputs.extend([row,col,msa,opm,*pairs])
    msa=mb.identity(x=msa,name='msa_out')
    pair=mb.identity(x=pair,name='pair_out')
    f.set_outputs(outputs+[msa,pair] if expose_stages else [msa,pair])
  program.add_function('main',f)
  model=ct.convert(program,convert_to='mlprogram',minimum_deployment_target=ct.target.macOS15,
      compute_precision=precision,compute_units=compute_units,skip_model_load=skip_model_load)
  model.user_defined_metadata['requested_normalization']=requested_norm
  model.user_defined_metadata['effective_normalization']=norm
  return model

def run_guarded_group(model, msa, mask, pair, pair_mask, fallback):
  """Exact padding restoration; unsupported shapes/masks use caller's full path."""
  from alphafold.model.msa_compaction import main_msa_plan
  plan,_=main_msa_plan(msa,mask)
  if plan is None:
    return fallback(msa,mask,pair,pair_mask)
  kept,inverse=plan
  try:
    def pack(x):
      return np.ascontiguousarray(x.transpose(2,0,1)[None],dtype=np.float32)
    out=model.predict(dict(msa_act=pack(msa[kept]),msa_mask=mask[kept][None,None],
                           pair_act=pack(pair),pair_mask=pair_mask[None,None]))
    return out['msa_out'][0].transpose(1,2,0)[inverse],out['pair_out'][0].transpose(1,2,0)
  except Exception:
    return fallback(msa,mask,pair,pair_mask)


STAGE_GROUPS = {'row': ('row',), 'col': ('col',), 'msa': ('msa',),
                'opm': ('opm',), 'tri_mul': ('tmo','tmi'),
                'tri_attn': ('tas','tae'), 'pt': ('pt',)}


def build_stage(num_seq, num_res, weights, stage, *, attention='explicit',
                opm_tile=None, opm_scale=1, precision=ct.precision.FLOAT16,
                compute_units=ct.ComputeUnit.CPU_AND_GPU, skip_model_load=True):
  """Isolated residual stage; inputs are the exact preceding Haiku stage.

  For column shards num_res is the shard width; pair is unused. For row
  shards num_seq is the shard height and the entire pair bias is retained.
  """
  mw,pw=[cp.nchw_weights(w) for w in weights]
  cm_=mw['mr_qn_s'].shape[1];cz=mw['mr_fn_s'].shape[1]
  inputs=OrderedDict(msa_act=mb.placeholder(shape=(1,cm_,num_seq,num_res)),
      msa_mask=mb.placeholder(shape=(1,1,num_seq,num_res)),
      pair_act=mb.placeholder(shape=(1,cz,num_res,num_res)),
      pair_mask=mb.placeholder(shape=(1,1,num_res,num_res)))
  program=Program()
  with Function(inputs,opset_version=ct.target.macOS15) as f:
    m,mask,z,pmask=[f.inputs[k] for k in inputs]
    norm='legacy' if precision==ct.precision.FLOAT32 and compute_units==ct.ComputeUnit.CPU_ONLY else 'native'
    if stage in ('row','col','msa','opm'):
      _,_,m,z=emit_msa(m,mask,z,mw,norm=norm,attention=attention,
                       opm_tile=opm_tile,opm_scale=opm_scale,stages=STAGE_GROUPS[stage])
      out=z if stage=='opm' else m
    else:
      out=emit_pair(z,pmask,pw,norm=norm,attention=attention,stages=STAGE_GROUPS[stage])[-1]
    f.set_outputs([mb.identity(x=out,name='out')])
  program.add_function('main',f)
  return ct.convert(program,convert_to='mlprogram',minimum_deployment_target=ct.target.macOS15,
      compute_precision=precision,compute_units=compute_units,skip_model_load=skip_model_load)


def predict_split(models, feed, stage, cut, executor, fallback):
  """Concurrent predictions on independent rows/columns; fallback is explicit.

  Only row, column and transition batches are independent. Attention keys
  stay complete. No approximation or change to OPM's sequence contraction.
  """
  if stage not in ('row','col','msa'):
    return fallback(feed)
  axis=3 if stage=='col' else 2
  size=feed['msa_act'].shape[axis]
  if not 0<cut<size or len(models)!=2:
    return fallback(feed)
  feeds=[]
  for lo,hi in ((0,cut),(cut,size)):
    sl=[slice(None)]*4;sl[axis]=slice(lo,hi)
    part=dict(feed)
    for name in ('msa_act','msa_mask'):
      part[name]=np.ascontiguousarray(feed[name][tuple(sl)])
    if stage=='col':
      # Pair inputs are unused, but model input shapes must still agree.
      for name in ('pair_act','pair_mask'):
        part[name]=np.ascontiguousarray(feed[name][:,:,lo:hi,lo:hi])
    feeds.append(part)
  futures=[executor.submit(model.predict,part) for model,part in zip(models,feeds)]
  try:
    outputs=[future.result()['out'] for future in futures]
    return {'out':np.concatenate(outputs,axis=axis)}
  except Exception:
    # Reap both calls before fallback; no worker prediction remains live.
    for future in futures:
      try:future.result()
      except Exception:pass
    return fallback(feed)
