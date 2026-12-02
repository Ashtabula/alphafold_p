"""Opt-in HWC-boundary heterogeneous experiments; no production dispatch.

HWC stages use the same matmul/SDPA lowering as the parameterized GPU builders.
NE stages transpose inside MIL, retaining the NCHW convolution lowering.
"""
from collections import OrderedDict
import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import Program, Function
from coremltools.converters.mil.mil import types
from alphafold.model import macos_coreml as cm, macos_coreml_pair as cp
from alphafold.model import macos_coreml_resident as r


def _triangle_center_norm(left, right, scale, offset, tag):
  """Keep the contraction and its normalization together in FP32.

  A representable normalized update can have an unrepresentable FP16 raw
  contraction (and its variance squares can overflow even earlier). Do not
  round that intermediate to half before normalizing it. Only this island
  is excluded from the FP16 transform; projections and attention stay half.
  """
  prefix = 'stable_triangle_' + tag
  product = mb.transpose(x=mb.matmul(x=left, y=right, name=prefix+'_product'),
                         perm=[1, 2, 0], name=prefix+'_layout')
  mean = mb.reduce_mean(x=product, axes=[-1], keep_dims=True, name=prefix+'_mean')
  diff = mb.sub(x=product, y=mean, name=prefix+'_diff')
  square = mb.mul(x=diff, y=diff, name=prefix+'_square')
  var = mb.reduce_mean(x=square, axes=[-1], keep_dims=True, name=prefix+'_variance')
  inv = mb.rsqrt(x=mb.add(x=var, y=np.float32(cm.LAYER_NORM_EPS),
                        name=prefix+'_epsilon'), name=prefix+'_rsqrt')
  normalized = mb.mul(x=diff, y=inv, name=prefix+'_normalized')
  return mb.add(x=mb.mul(x=normalized, y=scale, name=prefix+'_scale'),
                y=offset, name=prefix+'_offset')


def emit_hwc(m, mask, z, pmask, weights, stage, *, partial_opm=False, extra=False, head_counts=None,
             row_attn_tile=None, tri_attn_tile=None, opm_tile=None):
  mw, pw = weights
  S, N, C = m.shape
  heads = dict(row=mw['mr_fb_w'].shape[-1] if 'mr_fb_w' in mw else 8,
               col=mw['mr_fb_w'].shape[-1] if 'mr_fb_w' in mw else 8,
               tri_start=pw['tas_fb_w'].shape[-1] if 'tas_fb_w' in pw else 4,
               tri_end=pw['tae_fb_w'].shape[-1] if 'tae_fb_w' in pw else 4)
  heads.update(head_counts or {})
  def ln(a, w, tag):
    return cm._mil_layer_norm_last(a, w[tag+'_s'], w[tag+'_b'])
  def linear(a, w, tag, bias=True):
    return (cm._mil_linear_param(a,w[tag+'_w'],w[tag+'_b']) if bias
            else mb.matmul(x=a,y=w[tag+'_w']))
  def att(a, mask, w, tag, heads, bias=None, tile_size=None):
    B,L,_=a.shape;D=w[tag+'_q_w'].shape[-1]//heads
    q,k,v=[mb.transpose(x=mb.reshape(x=linear(a,w,tag+'_'+key,False),
        shape=[B,L,heads,D]),perm=[0,2,1,3]) for key in ('q','k','v')]
    m_bias=mb.expand_dims(x=mb.mul(x=mb.sub(x=mask,y=np.float32(1)),
        y=np.float32(-cm.SOFTMAX_MASK_VALUE)),axes=[1,2])
    out=cm._mil_tiled_sdpa_with_all_masked_mean(
        q,k,v,m_bias,bias,mb.expand_dims(x=mask,axes=[1,2]),tile_size=tile_size)
    out=mb.reshape(x=mb.transpose(x=out,perm=[0,2,1,3]),shape=[B,L,heads*D])
    return linear(mb.mul(x=out,y=mb.sigmoid(x=linear(a,w,tag+'_g'))),w,tag+'_o')
  if stage=='row':
    a=ln(m,mw,'mr_qn');p=ln(z,mw,'mr_fn')
    bias=mb.expand_dims(x=mb.transpose(x=linear(p,mw,'mr_fb',False),perm=[2,0,1]),axes=[0])
    return mb.add(x=m,y=att(a,mask,mw,'mr',heads['row'],bias,tile_size=row_attn_tile))
  if stage=='col':
    a=ln(mb.transpose(x=m,perm=[1,0,2]),mw,'mc_qn')
    if extra:
      maskt=mb.expand_dims(x=mb.transpose(x=mask,perm=[1,0]),axes=[-1])
      denom=mb.maximum(x=mb.reduce_sum(x=maskt,axes=[1],keep_dims=False),y=np.float32(1e-5))
      avg=mb.real_div(x=mb.reduce_sum(x=mb.mul(x=a,y=maskt),axes=[1],keep_dims=False),y=denom)
      dim=mw['mc_k_w'].shape[-1]
      q=mb.reshape(x=linear(avg,mw,'mc_q',False),shape=[N,heads['col'],dim])
      k=linear(a,mw,'mc_k',False);v=linear(a,mw,'mc_v',False)
      logits=mb.matmul(x=q,y=k,transpose_y=True)
      valid=mb.not_equal(x=mb.transpose(x=maskt,perm=[0,2,1]),y=np.float32(0))
      prob=mb.softmax(x=mb.select(cond=valid,a=logits,b=np.float32(cm.SOFTMAX_MASK_VALUE)),axis=-1)
      context=mb.reshape(x=mb.matmul(x=prob,y=v),shape=[N,1,heads['col']*dim])
      update=linear(mb.mul(x=context,y=mb.sigmoid(x=linear(a,mw,'mc_g'))),mw,'mc_o')
      return mb.add(x=m,y=mb.transpose(x=update,perm=[1,0,2]))
    update=att(a,mb.transpose(x=mask,perm=[1,0]),mw,'mc',heads['col'])
    return mb.add(x=m,y=mb.transpose(x=update,perm=[1,0,2]))
  if stage=='msa':
    a=mb.relu(x=linear(ln(m,mw,'mt_ln'),mw,'mt_t1'))
    return mb.add(x=m,y=linear(a,mw,'mt_t2'))
  if stage=='opm':
    a=ln(m,mw,'op_ln');mask3=mb.expand_dims(x=mask,axes=[-1])
    left=mb.mul(x=linear(a,mw,'op_lp'),y=mask3);right=mb.mul(x=linear(a,mw,'op_rp'),y=mask3)
    proj=cm._mil_tiled_opm_projection(left,right,mw['op_ow'],tile_size=opm_tile)
    if partial_opm:return proj
    out=mb.add(x=proj,y=mw['op_ob'],name='stable_opm_bias')
    denom=mb.matmul(x=mask,y=mask,transpose_x=True,name='stable_opm_norm')
    denom=mb.expand_dims(x=mb.add(x=denom,y=np.float32(1e-3),name='stable_opm_eps'),axes=[-1],name='stable_opm_norm3')
    return mb.add(x=z,y=mb.real_div(x=out,y=denom,name='stable_opm_div'))
  if stage=='tri_mul':
    for tag in ('tmo','tmi'):
      a=ln(z,pw,tag+'_ln');mask3=mb.expand_dims(x=pmask,axes=[-1])
      l=mb.mul(x=mb.mul(x=linear(a,pw,tag+'_lp'),y=mask3),y=mb.sigmoid(x=linear(a,pw,tag+'_lg')))
      rr=mb.mul(x=mb.mul(x=linear(a,pw,tag+'_rp'),y=mask3),y=mb.sigmoid(x=linear(a,pw,tag+'_rg')))
      l,rr=(mb.transpose(x=l,perm=[2,0,1]),mb.transpose(x=rr,perm=[2,1,0])) if tag=='tmo' else (mb.transpose(x=rr,perm=[2,1,0]),mb.transpose(x=l,perm=[2,0,1]))
      center=_triangle_center_norm(l,rr,pw[tag+'_cln_s'],pw[tag+'_cln_b'],tag)
      update=linear(center,pw,tag+'_op')
      z=mb.add(x=z,y=mb.mul(x=update,y=mb.sigmoid(x=linear(a,pw,tag+'_gb'))))
    return z
  if stage=='tri_attn':
    for tag in ('tas','tae'):
      pa=mb.transpose(x=z,perm=[1,0,2]) if tag=='tae' else z
      pm=mb.transpose(x=pmask,perm=[1,0]) if tag=='tae' else pmask
      a=ln(pa,pw,tag+'_qn')
      bias=mb.expand_dims(x=mb.transpose(x=linear(a,pw,tag+'_fb',False),perm=[2,0,1]),axes=[0])
      update=att(a,pm,pw,tag,heads['tri_end' if tag=='tae' else 'tri_start'],bias,tile_size=tri_attn_tile)
      if tag=='tae':update=mb.transpose(x=update,perm=[1,0,2])
      z=mb.add(x=z,y=update)
    return z
  if stage=='pt':
    return mb.add(x=z,y=linear(mb.relu(x=linear(ln(z,pw,'pt_ln'),pw,'pt_t1')),pw,'pt_t2'))
  raise ValueError(stage)


def build_stage(num_seq,num_res,weights,stage,*,backend='hwc',row_chunk=None,col_chunk=None,
                runtime_weights=False,extra=False,precision=ct.precision.FLOAT16,
                io_dtype=np.float32, weight_dtype=np.float32, pair_io_dtype=None,
                compute_units=ct.ComputeUnit.CPU_AND_GPU, strip_unused_inputs=False,
                msa_lowering='manual', head_counts=None,
                row_attn_tile=None, tri_attn_tile=None, opm_tile=None):
  if io_dtype not in (np.float16,np.float32):raise ValueError('Unsupported I/O dtype')
  pair_io_dtype=io_dtype if pair_io_dtype is None else pair_io_dtype
  if pair_io_dtype not in (np.float16,np.float32):raise ValueError('Unsupported Pair I/O dtype')
  mw,pw=weights;C=mw['mr_qn_s'].shape[-1];Z=mw['mr_fn_s'].shape[-1]
  if min(num_seq,num_res,C,Z)<1:raise ValueError('Nonpositive graph shape')
  inputs=OrderedDict(msa_act=mb.placeholder(shape=(num_seq,num_res,C)),
      msa_mask=mb.placeholder(shape=(num_seq,num_res)),
      pair_act=mb.placeholder(shape=(num_res,num_res,Z)),
      pair_mask=mb.placeholder(shape=(num_res,num_res)))
  for key,shape,dtype in [('msa_act',(num_seq,num_res,C),io_dtype),('pair_act',(num_res,num_res,Z),pair_io_dtype)]:
    if dtype==np.float16:inputs[key]=mb.placeholder(shape=shape,dtype=types.fp16)
  if strip_unused_inputs:
    if backend!='hwc' or stage not in ('msa','row_col','opm_pair'):
      raise ValueError('Stripped inputs require HWC Main3 stages')
    for key in (('msa_mask','pair_act','pair_mask') if stage=='msa' else
                ('pair_mask',) if stage=='row_col' else ()):
      del inputs[key]
  if msa_lowering not in ('manual','native','folded','folded_2d','folded_transpose'):
    raise ValueError('Unsupported MSA lowering')
  if msa_lowering!='manual' and (backend!='hwc' or stage!='msa'):
    raise ValueError('MSA lowering requires HWC msa')
  if backend=='nchw':
    # flat_weights uses op_o_w/op_o_b; HWC production uses op_ow/op_ob.
    mw=dict(mw);mw['op_o_w']=mw.pop('op_ow');mw['op_o_b']=mw.pop('op_ob')
    mw,pw=cp.nchw_weights(mw),cp.nchw_weights(pw)
  elif backend!='hwc':raise ValueError('Unsupported HWC option')
  if runtime_weights:
    tags=dict(row=('mr_',),col=('mc_',),row_col=('mr_','mc_'),msa=('mt_',),opm=('op_',),
        msa_opm=('mt_','op_'),msa_opm_tri_mul=('mt_','op_','tmo_','tmi_'),
        msa_partial_opm=('mt_','op_'),opm_partial=('op_',),tri_mul=('tmo_','tmi_'),tri_attn=('tas_','tae_'),pt=('pt_',),
        opm_pair=('op_','tmo_','tmi_','tas_','tae_','pt_'),
        opm_tri=('op_','tmo_','tmi_','tas_','tae_'))[stage]
    for k,v in {**mw,**pw}.items():
      if msa_lowering.startswith('folded') and k in ('mt_ln_s','mt_ln_b'):continue
      if k.startswith(tags):inputs[k]=mb.placeholder(shape=v.shape,dtype=types.fp16 if weight_dtype==np.float16 else types.fp32)
  program=Program()
  with Function(inputs,opset_version=ct.target.macOS15) as f:
    m,mask,z,pmask=[f.inputs.get(k) for k in ('msa_act','msa_mask','pair_act','pair_mask')]
    if io_dtype==np.float16:m=mb.cast(x=m,dtype='fp32')
    if pair_io_dtype==np.float16 and z is not None:z=mb.cast(x=z,dtype='fp32')
    if runtime_weights:
      weight_input=lambda k,v: mb.cast(x=f.inputs[k],dtype='fp32') if k in f.inputs and weight_dtype==np.float16 else f.inputs[k] if k in f.inputs else v
      mw={k:weight_input(k,v) for k,v in mw.items()}
      pw={k:weight_input(k,v) for k,v in pw.items()}
    if backend=='hwc':
      if stage=='msa' and msa_lowering!='manual':
        a=mb.layer_norm(x=m,axes=[-1],epsilon=np.float32(1e-5))
        if msa_lowering=='native':
          a=mb.add(x=mb.mul(x=a,y=mw['mt_ln_s']),y=mw['mt_ln_b'])
        # Folded variants expect staged W'=diag(scale)W, b'=offset W+b.
        if msa_lowering=='folded_2d':a=mb.reshape(x=a,shape=[num_seq*num_res,C])
        w=mw['mt_t1_w']
        if msa_lowering=='folded_transpose':w=mb.transpose(x=w,perm=[1,0])
        a=mb.relu(x=mb.add(x=mb.matmul(x=a,y=w,transpose_y=msa_lowering=='folded_transpose'),y=mw['mt_t1_b']))
        if msa_lowering=='folded_2d':a=mb.reshape(x=a,shape=[num_seq,num_res,-1])
        out=[mb.add(x=m,y=cm._mil_linear_param(a,mw['mt_t2_w'],mw['mt_t2_b']))]
      elif stage in ('opm_pair','opm_tri'):
        for sub in ('opm','tri_mul','tri_attn')+ (('pt',) if stage=='opm_pair' else ()):
          z=emit_hwc(m,mask,z,pmask,(mw,pw),sub,head_counts=head_counts,
                     row_attn_tile=row_attn_tile,tri_attn_tile=tri_attn_tile,opm_tile=opm_tile)
        out=[z]
      elif stage=='opm_partial':
        out=[emit_hwc(m,mask,z,pmask,(mw,pw),'opm',partial_opm=True,opm_tile=opm_tile)]
      elif stage=='row_col':
        m=emit_hwc(m,mask,z,pmask,(mw,pw),'row',head_counts=head_counts,row_attn_tile=row_attn_tile)
        out=[emit_hwc(m,mask,z,pmask,(mw,pw),'col',head_counts=head_counts)]
      elif stage in ('msa_opm','msa_partial_opm','msa_opm_tri_mul'):
        m=emit_hwc(m,mask,z,pmask,(mw,pw),'msa')
        z=emit_hwc(m,mask,z,pmask,(mw,pw),'opm',partial_opm=stage=='msa_partial_opm',opm_tile=opm_tile)
        if stage=='msa_opm_tri_mul':z=emit_hwc(m,mask,z,pmask,(mw,pw),'tri_mul')
        out=[m,z]
      else:
        out=[emit_hwc(m,mask,z,pmask,(mw,pw),stage,extra=extra,head_counts=head_counts,
                      row_attn_tile=row_attn_tile,tri_attn_tile=tri_attn_tile,opm_tile=opm_tile)]
    else:
      norm='legacy' if precision==ct.precision.FLOAT32 and compute_units==ct.ComputeUnit.CPU_ONLY else 'native'
      pack=lambda a:mb.expand_dims(x=mb.transpose(x=a,perm=[2,0,1]),axes=[0])
      m,z=pack(m),pack(z)
      mask=mb.expand_dims(x=mask,axes=[0,1]);pmask=mb.expand_dims(x=pmask,axes=[0,1])
      if stage in ('row','col','msa','opm','msa_opm','msa_partial_opm','msa_opm_tri_mul'):
        _,_,m,z=r.emit_msa(m,mask,z,mw,norm=norm,attention='explicit_prescale',row_chunk=row_chunk,
            col_chunk=col_chunk,extra=extra,stages=('msa','opm') if stage in ('msa_opm','msa_partial_opm','msa_opm_tri_mul') else (stage,),
            opm_tile=32,opm_scale=16,partial_opm=stage=='msa_partial_opm')
        if stage=='msa_opm_tri_mul':z=r.emit_pair(z,pmask,pw,norm=norm,attention='explicit_prescale',stages=('tmo','tmi'))[-1]
        out=[m,z] if stage in ('msa_opm','msa_partial_opm','msa_opm_tri_mul') else [z if stage=='opm' else m]
      else:out=[r.emit_pair(z,pmask,pw,norm=norm,attention='explicit_prescale',stages=r.STAGE_GROUPS[stage])[-1]]
      out=[mb.transpose(x=mb.squeeze(x=a,axes=[0]),perm=[1,2,0]) for a in out]
    names=['msa_out','opm_partial'] if stage=='msa_partial_opm' else ['msa_out','pair_out'] if stage in ('msa_opm','msa_opm_tri_mul') else ['out']
    output_dtypes=[io_dtype,pair_io_dtype] if len(out)==2 else [io_dtype if stage in ('row','col','row_col','msa') else pair_io_dtype]
    f.set_outputs([mb.identity(x=mb.cast(x=a,dtype='fp16') if dtype==np.float16 else a,name=name) for a,name,dtype in zip(out,names,output_dtypes)])
  program.add_function('main',f)
  if precision == ct.precision.FLOAT16:
    precision = ct.transform.FP16ComputePrecision(
        op_selector=lambda op: not op.name.startswith(('stable_triangle_', 'stable_opm_')))
  return ct.convert(program,convert_to='mlprogram',minimum_deployment_target=ct.target.macOS15,
      inputs=[ct.TensorType(name=k,dtype=io_dtype if k=='msa_act' else pair_io_dtype if k=='pair_act' else np.float32 if k in ('msa_mask','pair_mask') else weight_dtype)
              for k in inputs],outputs=[ct.TensorType(name=n,dtype=dtype) for n,dtype in zip(names,output_dtypes)],
      compute_precision=precision,compute_units=compute_units,skip_model_load=True)


def predict_chunks(models, feed, stage, chunk_size, executor, output_bias=None, fallback=None):
  """Two reusable worker models; every row/key is retained, bias applied once.

  Row/transition shards split sequence; global columns split residue queries
  with all sequence keys. Futures are drained before any fallback.
  """
  if stage not in ('row','col','msa_partial_opm') or chunk_size<1 or not 1<=len(models)<=2:
    if fallback:return fallback(feed)
    raise ValueError('Unsupported chunk contract')
  axis=1 if stage=='col' else 0;size=feed['msa_act'].shape[axis]
  chunks=[]
  for lo in range(0,size,chunk_size):
    hi=min(lo+chunk_size,size);sl=[slice(None)]*3;sl[axis]=slice(lo,hi)
    part=dict(feed)
    for name in ('msa_act','msa_mask'):
      value=np.array(feed[name][tuple(sl[:feed[name].ndim])],copy=True)
      pads=[(0,0)]*value.ndim;pads[axis]=(0,chunk_size-(hi-lo))
      part[name]=np.pad(value,pads) if hi-lo<chunk_size else value
    if stage=='col':
      # Pair inputs are unused in GlobalAttention; shape must match the chunk.
      for name in ('pair_act','pair_mask'):
        value=np.array(feed[name][lo:hi,lo:hi],copy=True)
        pads=[(0,chunk_size-(hi-lo))]*2+([(0,0)] if value.ndim==3 else [])
        part[name]=np.pad(value,pads)
    chunks.append((hi-lo,part))
  # One ordered queue per model prevents concurrent calls to the same instance.
  def worker(index):
    return [(i,models[index].predict(part)) for i,(_,part) in enumerate(chunks) if i%len(models)==index]
  futures=[executor.submit(worker,j) for j in range(len(models))]
  results=[];error=None
  for future in futures:
    try:results.extend(future.result())
    except Exception as exc:error=exc
  if error is not None:
    if fallback:return fallback(feed)
    raise error
  results.sort(key=lambda x:x[0]);msa=[];partial=[]
  for i,out in results:
    sl=[slice(None)]*3;sl[axis]=slice(0,chunks[i][0])
    msa.append(out['msa_out' if stage=='msa_partial_opm' else 'out'][tuple(sl)])
    if stage=='msa_partial_opm':partial.append(out['opm_partial'])
  result={'msa_out':np.concatenate(msa,axis=axis)}
  if partial:
    if output_bias is None:raise ValueError('Partial OPM requires original output bias')
    # Keep the full original mask contraction, epsilon and bias-before-division.
    mask=feed['msa_mask'];denom=mask.T@mask+np.float32(1e-3)
    total=np.sum(np.stack(partial),axis=0,dtype=np.float32)
    result['pair_out']=feed['pair_act']+(total+output_bias)/denom[:,:,None]
  return result
