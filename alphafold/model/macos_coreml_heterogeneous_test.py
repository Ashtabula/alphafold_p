"""HWC residual contracts and tiled attention against real Haiku modules."""
import sys
import numpy as np
import pytest
from alphafold.model.macos_coreml_resident_test import oracle_layers


@pytest.mark.skipif(sys.platform!='darwin',reason='Core ML requires macOS')
@pytest.mark.parametrize('backend',['hwc','nchw'])
@pytest.mark.parametrize('stage',['row','col','msa','opm','msa_opm','tri_mul','tri_attn','pt','msa_opm_tri_mul'])
def test_hwc_io_stages_haiku_masks_biases(backend,stage):
  import coremltools as ct
  from alphafold.model.macos_coreml_heterogeneous import build_stage
  rng=np.random.default_rng(401)
  m=rng.normal(size=(5,4,16)).astype(np.float32);z=rng.normal(size=(4,4,8)).astype(np.float32)
  mask=np.ones((5,4),np.float32);pmask=np.ones((4,4),np.float32)
  mf,pf,layers=oracle_layers(m,mask,z,pmask,count=1)
  pa,mw,pw=layers[0];mw=dict(mw);mw['op_ow']=mw.pop('op_o_w');mw['op_ob']=mw.pop('op_o_b')
  model=build_stage(5,4,(mw,pw),stage,backend=backend,row_chunk=2,col_chunk=3,
      precision=ct.precision.FLOAT32,compute_units=ct.ComputeUnit.CPU_ONLY)
  # Rehydrate only for this CPU numerical test. Benchmarks use explicit compile/load.
  model=ct.models.MLModel(model.get_spec(),weights_dir=model.weights_dir,compute_units=ct.ComputeUnit.CPU_ONLY)
  assert all(v.rank<=4 for op in model._mil_program.functions['main'].operations for v in op.outputs) if model._mil_program else True
  for mm,pm in [(mask,pmask),(np.array([[1,0,1,1],[0,0,0,0],[1,0,0,1],
      [0,0,1,0],[1,0,0,0]],np.float32),np.tril(pmask)),(mask*0,pmask*0)]:
    row,col,mt,op=map(np.asarray,mf.apply(pa,m,mm,z));pairs=list(map(np.asarray,pf.apply(pa,op,pm)))
    contracts=dict(row=(m,z,[row]),col=(row,z,[col]),msa=(col,z,[mt]),opm=(mt,z,[op]),
        msa_opm=(col,z,[mt,op]),msa_opm_tri_mul=(col,z,[mt,pairs[1]]),tri_mul=(mt,op,[pairs[1]]),
        tri_attn=(mt,pairs[1],[pairs[3]]),pt=(mt,pairs[3],[pairs[4]]))
    mi,zi,expected=contracts[stage]
    out=model.predict({k:np.array(v,dtype=np.float32,copy=True) for k,v in
        dict(msa_act=mi,msa_mask=mm,pair_act=zi,pair_mask=pm).items()})
    names=['msa_out','pair_out'] if stage in ('msa_opm','msa_opm_tri_mul') else ['out']
    for name,ref in zip(names,expected):
      actual=out[name]
      np.testing.assert_allclose(actual,ref,rtol=1e-3,atol=1e-3)


@pytest.mark.skipif(sys.platform!='darwin',reason='Core ML requires macOS')
@pytest.mark.parametrize('stage',['row','opm','tri_attn','opm_pair'])
def test_tiled_hwc_odd_sizes_partial_tiles_nonzero_opm_bias_and_empty_masks(stage):
  """Verify exact tiling on odd sizes (S=7, N=7), partial tiles, both tri orientations, nonzero OPM bias, and empty masks."""
  import coremltools as ct
  from alphafold.model.macos_coreml_heterogeneous import build_stage
  rng=np.random.default_rng(707)
  S,N,Cm,Cz=7,7,16,8
  m=rng.normal(size=(S,N,Cm)).astype(np.float32)
  z=rng.normal(size=(N,N,Cz)).astype(np.float32)
  mask=np.ones((S,N),np.float32);pmask=np.ones((N,N),np.float32)
  mf,pf,layers=oracle_layers(m,mask,z,pmask,count=1)
  pa,mw,pw=layers[0];mw=dict(mw);mw['op_ow']=mw.pop('op_o_w');mw['op_ob']=mw.pop('op_o_b')
  # Explicitly ensure nonzero OPM output bias in both Haiku params and Core ML weights.
  op_bias=rng.normal(0.0,0.25,size=mw['op_ob'].shape).astype(np.float32)
  mw['op_ob']=op_bias
  for k,v in pa.items():
    if 'outer_product_mean' in k and 'output_b' in v:
      v['output_b']=op_bias.reshape(-1)
  model=build_stage(S,N,(mw,pw),stage,backend='hwc',
      row_attn_tile=3,tri_attn_tile=3,opm_tile=3,
      precision=ct.precision.FLOAT32,compute_units=ct.ComputeUnit.CPU_ONLY)
  model=ct.models.MLModel(model.get_spec(),weights_dir=model.weights_dir,compute_units=ct.ComputeUnit.CPU_ONLY)
  partial_mm=np.array([[1,1,0,1,1,0,1],[0,0,0,0,0,0,0],[1,0,1,0,1,1,0],
      [1,1,1,1,1,1,1],[0,1,0,1,0,0,0],[0,0,0,0,0,0,0],[1,0,0,0,0,1,1]],np.float32)
  partial_pm=np.tril(pmask); partial_pm[3,:]=0  # include an all-masked row in partial mask
  for mm,pm in [(mask,pmask),(partial_mm,partial_pm),(mask*0,pmask*0)]:
    row,col,mt,op=map(np.asarray,mf.apply(pa,m,mm,z))
    pairs=list(map(np.asarray,pf.apply(pa,op,pm)))
    if stage=='row':
      mi,zi,ref=m,z,row
    elif stage=='opm':
      mi,zi,ref=mt,z,op
    elif stage=='tri_attn':
      mi,zi,ref=mt,pairs[1],pairs[3]
    else:
      mi,zi,ref=mt,z,pairs[4]
    out=model.predict({k:np.array(v,dtype=np.float32,copy=True) for k,v in
        dict(msa_act=mi,msa_mask=mm,pair_act=zi,pair_mask=pm).items()})['out']
    np.testing.assert_allclose(out,ref,rtol=1e-3,atol=1e-3)


@pytest.mark.skipif(sys.platform!='darwin',reason='Core ML requires macOS')
def test_base_gpu_builders_tiled_matches_untiled_odd_sizes(monkeypatch):
  """Verify base GPU pair_stack, msa_opm, extra_row, and extra_trans_opm builders actually emit multiple tiles and match untiled on odd N=7."""
  import coremltools as ct
  from alphafold.model import macos_coreml as cm
  rng=np.random.default_rng(709)
  S,N,Cm,Cz=7,7,16,8
  m=rng.normal(size=(S,N,Cm)).astype(np.float32)
  z=rng.normal(size=(N,N,Cz)).astype(np.float32)
  mask=np.ones((S,N),np.float32);mask[5:]=0
  pmask=np.tril(np.ones((N,N),np.float32))
  _,_,layers=oracle_layers(m,mask,z,pmask,count=1)
  _,mw,pw=layers[0];mw=dict(mw);mw['op_ow']=mw.pop('op_o_w');mw['op_ob']=mw.pop('op_o_b')
  mw['op_ob']=rng.normal(0.0,0.2,size=mw['op_ob'].shape).astype(np.float32)

  # Verify dynamic default tile selectors honor module thresholds at call time.
  monkeypatch.setattr(cm,'DEFAULT_ATTN_MASK_MAX_ELEMENTS',200)
  monkeypatch.setattr(cm,'DEFAULT_OPM_OUTER_MAX_ELEMENTS',200)
  assert cm.default_attention_tile_size(N,pw['tas_fb_w'].shape[-1],N) < N
  assert cm.default_opm_tile_size(N,mw['op_lp_w'].shape[-1]) < N

  def _op_counts(model):
    ops=model._mil_program.functions['main'].operations
    sdpa=sum(1 for op in ops if op.op_type=='scaled_dot_product_attention')
    names={op.name for op in ops}
    return sdpa,names

  c_tri_mul=pw['tmo_lp_w'].shape[-1]
  n_head_tri=pw['tas_fb_w'].shape[-1]
  c_tri_att=pw['tas_q_w'].shape[-1]//n_head_tri
  c_trans_p=pw['pt_t1_w'].shape[-1]
  n_head_m=mw['mr_fb_w'].shape[-1]
  c_head_m=mw['mr_q_w'].shape[-1]//n_head_m
  c_trans_m=mw['mt_t1_w'].shape[-1]
  c_outer=mw['op_lp_w'].shape[-1]

  # Build untiled (tile=N/S) vs explicitly forced-tiled (tile=3 -> 3 tiles: 3+3+1) base GPU/Extra builders.
  pair_untiled=cm.build_parameterized_pair_stack_coreml(
      N,c_z=Cz,c_hidden_tri_mul=c_tri_mul,c_hidden_tri_att=c_tri_att,
      num_head=n_head_tri,c_hidden_trans=c_trans_p,
      compute_precision=ct.precision.FLOAT32,compute_units=ct.ComputeUnit.CPU_ONLY,
      tri_attn_tile=N)
  pair_tiled=cm.build_parameterized_pair_stack_coreml(
      N,c_z=Cz,c_hidden_tri_mul=c_tri_mul,c_hidden_tri_att=c_tri_att,
      num_head=n_head_tri,c_hidden_trans=c_trans_p,
      compute_precision=ct.precision.FLOAT32,compute_units=ct.ComputeUnit.CPU_ONLY,
      tri_attn_tile=3)
  assert _op_counts(pair_untiled)[0]==2
  assert _op_counts(pair_tiled)[0]==6  # 2 triangle orientations x 3 tiles (3+3+1)

  msa_untiled=cm.build_parameterized_msa_opm_coreml(
      S,N,c_m=Cm,c_z=Cz,num_head=n_head_m,c_head=c_head_m,
      c_trans=c_trans_m,c_outer=c_outer,
      compute_precision=ct.precision.FLOAT32,compute_units=ct.ComputeUnit.CPU_ONLY,
      row_attn_tile=S,opm_tile=N)
  msa_tiled=cm.build_parameterized_msa_opm_coreml(
      S,N,c_m=Cm,c_z=Cz,num_head=n_head_m,c_head=c_head_m,
      c_trans=c_trans_m,c_outer=c_outer,
      compute_precision=ct.precision.FLOAT32,compute_units=ct.ComputeUnit.CPU_ONLY,
      row_attn_tile=3,opm_tile=3)
  msa_u_sdpa,msa_u_names=_op_counts(msa_untiled)
  msa_t_sdpa,msa_t_names=_op_counts(msa_tiled)
  assert msa_u_sdpa==2 and 'stable_opm_outer' in msa_u_names
  assert msa_t_sdpa==4  # 3 row tiles + 1 col attention
  assert {'stable_opm_outer_0','stable_opm_outer_1','stable_opm_outer_2','stable_opm_concat'} <= msa_t_names

  extra_row_untiled=cm.build_parameterized_extra_msa_row_attn_coreml(
      S,N,c_m=Cm,num_head=n_head_m,c_head=c_head_m,
      compute_precision=ct.precision.FLOAT32,compute_units=ct.ComputeUnit.CPU_ONLY,
      row_attn_tile=S)
  extra_row_tiled=cm.build_parameterized_extra_msa_row_attn_coreml(
      S,N,c_m=Cm,num_head=n_head_m,c_head=c_head_m,
      compute_precision=ct.precision.FLOAT32,compute_units=ct.ComputeUnit.CPU_ONLY,
      row_attn_tile=3)
  assert _op_counts(extra_row_untiled)[0]==1
  assert _op_counts(extra_row_tiled)[0]==3

  extra_opm_untiled=cm.build_parameterized_extra_msa_trans_opm_coreml(
      S,N,c_m=Cm,c_z=Cz,c_trans=c_trans_m,c_outer=c_outer,
      compute_precision=ct.precision.FLOAT32,compute_units=ct.ComputeUnit.CPU_ONLY,
      opm_tile=N)
  extra_opm_tiled=cm.build_parameterized_extra_msa_trans_opm_coreml(
      S,N,c_m=Cm,c_z=Cz,c_trans=c_trans_m,c_outer=c_outer,
      compute_precision=ct.precision.FLOAT32,compute_units=ct.ComputeUnit.CPU_ONLY,
      opm_tile=3)
  assert 'stable_opm_outer' in _op_counts(extra_opm_untiled)[1]
  assert {'stable_opm_outer_0','stable_opm_outer_1','stable_opm_outer_2','stable_opm_concat'} <= _op_counts(extra_opm_tiled)[1]

  pair_bias=rng.normal(0.0,0.3,size=(1,n_head_m,N,N)).astype(np.float32)
  er_keys=('mr_qn_s','mr_qn_b','mr_q_w','mr_k_w','mr_v_w','mr_g_w','mr_g_b','mr_o_w','mr_o_b')
  eo_keys=('mt_ln_s','mt_ln_b','mt_t1_w','mt_t1_b','mt_t2_w','mt_t2_b',
           'op_ln_s','op_ln_b','op_lp_w','op_lp_b','op_rp_w','op_rp_b','op_ow')
  for mm,pm in [(mask,pmask),(mask*0,pmask*0)]:
    fp={**pw,'pair_act':z,'pair_mask':pm}
    np.testing.assert_allclose(pair_tiled.predict(fp)['out'],pair_untiled.predict(fp)['out'],rtol=1e-4,atol=1e-4)
    fm={**mw,'msa_act':m,'msa_mask':mm,'pair_act':z}
    u=msa_untiled.predict(fm); t=msa_tiled.predict(fm)
    np.testing.assert_allclose(t['msa_out'],u['msa_out'],rtol=1e-4,atol=1e-4)
    np.testing.assert_allclose(t['pair_out'],u['pair_out'],rtol=1e-4,atol=1e-4)
    fer={k:mw[k] for k in er_keys}; fer.update(msa_act=m,msa_mask=mm,pair_bias=pair_bias)
    np.testing.assert_allclose(extra_row_tiled.predict(fer)['msa_out'],extra_row_untiled.predict(fer)['msa_out'],rtol=1e-4,atol=1e-4)
    feo={k:mw[k] for k in eo_keys}; feo.update(msa_act=m,msa_mask=mm)
    eu=extra_opm_untiled.predict(feo); et=extra_opm_tiled.predict(feo)
    np.testing.assert_allclose(et['msa_out'],eu['msa_out'],rtol=1e-4,atol=1e-4)
    np.testing.assert_allclose(et['opm_partial'],eu['opm_partial'],rtol=1e-4,atol=1e-4)


@pytest.mark.skipif(sys.platform!='darwin',reason='Core ML requires macOS')
def test_selective_fp32_opm_and_triangle_prevent_fp16_overflow():
  """Exercise production FP16+selective-FP32 lowering on Extra partial-OPM and Pair stack where pure FP16 overflows (>65504)."""
  import coremltools as ct
  from alphafold.model import macos_coreml as cm
  rng=np.random.default_rng(711)
  S,N,Cm,Cz=32,7,16,8
  m=rng.normal(size=(S,N,Cm)).astype(np.float32)
  # Large-magnitude pair activations (|diff| > 300 -> diff^2 > 90000 > FP16 max 65504).
  z=(rng.normal(size=(N,N,Cz))*320.0).astype(np.float32)
  z_diff=z-z.mean(axis=-1,keepdims=True)
  assert float(np.max(z_diff*z_diff)) > 65504.0
  mask=np.ones((S,N),np.float32)
  pmask=np.ones((N,N),np.float32)
  _,_,layers=oracle_layers(m[:7],mask[:7],z,pmask,count=1)
  _,mw,pw=layers[0];mw=dict(mw);mw['op_ow']=mw.pop('op_o_w');mw['op_ob']=mw.pop('op_o_b')
  # Use deterministic non-uniform weights and positive biases so left/right stay within FP16
  # while their unnormalized outer contraction over S=32 demonstrably exceeds FP16 max (65504).
  alt=np.where(np.arange(Cm)%2==0,1.0,-1.0).astype(np.float32)[:,None]
  mw['op_lp_w']=(alt*np.ones((1,mw['op_lp_w'].shape[1]),np.float32)*5.0).astype(np.float32)
  mw['op_rp_w']=(alt*np.ones((1,mw['op_rp_w'].shape[1]),np.float32)*5.0).astype(np.float32)
  mw['op_lp_b']=np.full_like(mw['op_lp_b'],55.0)
  mw['op_rp_b']=np.full_like(mw['op_rp_b'],55.0)
  mw['op_ow']=mw['op_ow']*1e-3

  c_tri_mul=pw['tmo_lp_w'].shape[-1]
  n_head_tri=pw['tas_fb_w'].shape[-1]
  c_tri_att=pw['tas_q_w'].shape[-1]//n_head_tri
  c_trans_p=pw['pt_t1_w'].shape[-1]
  c_trans_m=mw['mt_t1_w'].shape[-1]
  c_outer=mw['op_lp_w'].shape[-1]

  extra_fp32=cm.build_parameterized_extra_msa_trans_opm_coreml(
      S,N,c_m=Cm,c_z=Cz,c_trans=c_trans_m,c_outer=c_outer,
      compute_precision=ct.precision.FLOAT32,compute_units=ct.ComputeUnit.CPU_ONLY,opm_tile=3)
  extra_fp16=cm.build_parameterized_extra_msa_trans_opm_coreml(
      S,N,c_m=Cm,c_z=Cz,c_trans=c_trans_m,c_outer=c_outer,
      compute_precision=ct.precision.FLOAT16,compute_units=ct.ComputeUnit.CPU_ONLY,opm_tile=3)
  eo_keys=('mt_ln_s','mt_ln_b','mt_t1_w','mt_t1_b','mt_t2_w','mt_t2_b',
           'op_ln_s','op_ln_b','op_lp_w','op_lp_b','op_rp_w','op_rp_b','op_ow')
  feo={k:mw[k] for k in eo_keys}; feo.update(msa_act=m,msa_mask=mask)
  res_e32=extra_fp32.predict(feo)
  out_e32=res_e32['opm_partial']
  # Explicitly verify the overflow precondition in FP32 on the actual pre-OPM MSA activations.
  msa_post=res_e32['msa_out'].astype(np.float32)
  act_o=(msa_post-msa_post.mean(axis=-1,keepdims=True))/np.sqrt(
      np.mean((msa_post-msa_post.mean(axis=-1,keepdims=True))**2,axis=-1,keepdims=True)+cm.LAYER_NORM_EPS)
  act_o=act_o*mw['op_ln_s']+mw['op_ln_b']
  left_ref=mask[...,None]*(act_o@mw['op_lp_w']+mw['op_lp_b'])
  right_ref=mask[...,None]*(act_o@mw['op_rp_w']+mw['op_rp_b'])
  unnorm_outer=np.einsum('sia,sjb->ijab',left_ref,right_ref)
  assert float(np.max(np.abs(left_ref))) < 65504.0 and float(np.max(np.abs(right_ref))) < 65504.0
  assert float(np.max(np.abs(unnorm_outer))) > 65504.0
  assert float(np.max(np.abs(out_e32))) < 65504.0
  out_e16=extra_fp16.predict(feo)['opm_partial']
  assert np.isfinite(out_e16).all()
  np.testing.assert_allclose(out_e16,out_e32,rtol=2e-2,atol=2e-2)

  pair_fp32=cm.build_parameterized_pair_stack_coreml(
      N,c_z=Cz,c_hidden_tri_mul=c_tri_mul,c_hidden_tri_att=c_tri_att,
      num_head=n_head_tri,c_hidden_trans=c_trans_p,
      compute_precision=ct.precision.FLOAT32,compute_units=ct.ComputeUnit.CPU_ONLY,tri_attn_tile=3)
  pair_fp16=cm.build_parameterized_pair_stack_coreml(
      N,c_z=Cz,c_hidden_tri_mul=c_tri_mul,c_hidden_tri_att=c_tri_att,
      num_head=n_head_tri,c_hidden_trans=c_trans_p,
      compute_precision=ct.precision.FLOAT16,compute_units=ct.ComputeUnit.CPU_ONLY,tri_attn_tile=3)
  fp={**pw,'pair_act':z,'pair_mask':pmask}
  out_p32=pair_fp32.predict(fp)['out']
  out_p16=pair_fp16.predict(fp)['out']
  assert np.isfinite(out_p16).all()
  # At |z| ~ 320 (diff^2 > FP16 max), FP16 residual ULP is ~0.5; check accuracy relative to output scale.
  scale=float(np.std(out_p32))
  assert float(np.max(np.abs(out_p16-out_p32))) < 0.02*scale


@pytest.mark.skipif(sys.platform!='darwin',reason='Core ML requires macOS')
def test_streaming_extra_opm_matches_reference_odd_tiles_empty_mask_and_overflow():
  """Verify exact streaming Extra-OPM (trans_lr + opm_tile_proj) on odd tiles, empty masks, and >65504 overflow."""
  import coremltools as ct
  from alphafold.model import macos_coreml as cm
  rng=np.random.default_rng(819)
  S,N,Cm,Cz=19,7,16,8
  m=rng.normal(size=(S,N,Cm)).astype(np.float32)
  z=rng.normal(size=(N,N,Cz)).astype(np.float32)
  mask=np.ones((S,N),np.float32)
  mask[5:9,:]=0.0  # inactive rows in middle
  mask[17:,:]=0.0  # inactive rows at tail
  pmask=np.ones((N,N),np.float32)
  _,_,layers=oracle_layers(m[:7],mask[:7],z,pmask,count=1)
  _,mw,_=layers[0];mw=dict(mw);mw['op_ow']=mw.pop('op_o_w');mw['op_ob']=mw.pop('op_o_b')
  c_trans=mw['mt_t1_w'].shape[-1]; c_outer=mw['op_lp_w'].shape[-1]

  ref_model=cm.build_parameterized_extra_msa_trans_opm_coreml(
      S,N,c_m=Cm,c_z=Cz,c_trans=c_trans,c_outer=c_outer,
      compute_precision=ct.precision.FLOAT32,compute_units=ct.ComputeUnit.CPU_ONLY,opm_tile=3)
  lr_model=cm.build_parameterized_extra_msa_trans_lr_coreml(
      6,N,c_m=Cm,c_trans=c_trans,c_outer=c_outer,
      compute_precision=ct.precision.FLOAT32,compute_units=ct.ComputeUnit.CPU_ONLY)
  tile_model=cm.build_parameterized_opm_tile_proj_coreml(
      11,3,N,c_outer=c_outer,c_z=Cz,
      compute_precision=ct.precision.FLOAT32,compute_units=ct.ComputeUnit.CPU_ONLY)

  eo_keys=('mt_ln_s','mt_ln_b','mt_t1_w','mt_t1_b','mt_t2_w','mt_t2_b',
           'op_ln_s','op_ln_b','op_lp_w','op_lp_b','op_rp_w','op_rp_b','op_ow')
  lr_keys=tuple(k for k in eo_keys if k!='op_ow')

  for cur_mask in (mask, mask*0.0):
    ref_out=ref_model.predict({**{k:mw[k] for k in eo_keys},'msa_act':m,'msa_mask':cur_mask})
    msa_got=np.empty_like(m)
    opm_got=np.zeros((N,N,Cz),np.float32)
    l_buf=np.zeros((11,N,c_outer),np.float32); r_buf=np.zeros((11,N,c_outer),np.float32); cnt=0
    def flush():
      nonlocal cnt
      if cnt==0: return
      if cnt<11: l_buf[cnt:]=0.0; r_buf[cnt:]=0.0
      rmat=np.ascontiguousarray(r_buf.reshape(11,N*c_outer))
      for i0 in range(0,N,3):
        i1=min(i0+3,N); v=i1-i0
        lm=np.zeros((3*c_outer,11),np.float32)
        lm[:v*c_outer]=np.transpose(l_buf[:,i0:i1,:],(1,2,0)).reshape(v*c_outer,11)
        pt=tile_model.predict({'left_mat':lm,'right_mat':rmat,'op_ow':mw['op_ow']})['opm_tile_proj']
        opm_got[i0:i1]+=pt[:v]
      cnt=0
    for s0 in range(0,S,6):
      s1=min(s0+6,S); v=s1-s0
      mc=np.zeros((6,N,Cm),np.float32); mk=np.zeros((6,N),np.float32)
      mc[:v]=m[s0:s1]; mk[:v]=cur_mask[s0:s1]
      out=lr_model.predict({**{k:mw[k] for k in lr_keys},'msa_act':mc,'msa_mask':mk})
      msa_got[s0:s1]=out['msa_out'][:v]
      act=np.flatnonzero(np.any(mk[:v]!=0.0,axis=1))
      for idx in act:
        l_buf[cnt]=out['left'][idx]; r_buf[cnt]=out['right'][idx]; cnt+=1
        if cnt==11: flush()
    flush()
    np.testing.assert_allclose(msa_got,ref_out['msa_out'],rtol=1e-4,atol=1e-4)
    np.testing.assert_allclose(opm_got,ref_out['opm_partial'],rtol=1e-4,atol=1e-4)

  # Selective-FP32 overflow stress (>65504 unnormalized contraction) on opm_tile_proj in FLOAT16 mode
  tile_fp16=cm.build_parameterized_opm_tile_proj_coreml(
      32,3,N,c_outer=c_outer,c_z=Cz,
      compute_precision=ct.precision.FLOAT16,compute_units=ct.ComputeUnit.CPU_ONLY)
  l_ov=np.full((3*c_outer,32),55.0,np.float32)
  r_ov=np.full((32,N*c_outer),55.0,np.float32)
  outer_ov=l_ov@r_ov
  assert float(np.max(np.abs(outer_ov))) > 65504.0
  ow_small=(mw['op_ow']*1e-3).astype(np.float32)
  ref_ov=np.transpose(outer_ov.reshape(3,c_outer,N,c_outer),(0,2,1,3)).reshape(3,N,c_outer*c_outer)@ow_small
  got_ov=tile_fp16.predict({'left_mat':l_ov,'right_mat':r_ov,'op_ow':ow_small})['opm_tile_proj']
  assert np.isfinite(got_ov).all()
  np.testing.assert_allclose(got_ov,ref_ov,rtol=2e-2,atol=2e-2)
