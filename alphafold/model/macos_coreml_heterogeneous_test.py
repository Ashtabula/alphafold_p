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
  """Verify base GPU pair_stack, msa_opm, and extra_trans_opm builders match untiled on odd N=7."""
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

  # Build untiled vs forced-tiled pair stack (tri_attn) and msa_opm (row + opm).
  pair_untiled=cm.build_parameterized_pair_stack_coreml(
      N,c_z=Cz,c_hidden_tri_mul=pw['tmo_lp_w'].shape[-1],c_hidden_tri_att=pw['tas_q_w'].shape[-1]//pw['tas_fb_w'].shape[-1],
      num_head=pw['tas_fb_w'].shape[-1],c_hidden_trans=pw['pt_t1_w'].shape[-1],
      compute_precision=ct.precision.FLOAT32,compute_units=ct.ComputeUnit.CPU_ONLY)
  msa_untiled=cm.build_parameterized_msa_opm_coreml(
      S,N,c_m=Cm,c_z=Cz,num_head=mw['mr_fb_w'].shape[-1],c_head=mw['mr_q_w'].shape[-1]//mw['mr_fb_w'].shape[-1],
      c_trans=mw['mt_t1_w'].shape[-1],c_outer=mw['op_lp_w'].shape[-1],
      compute_precision=ct.precision.FLOAT32,compute_units=ct.ComputeUnit.CPU_ONLY)

  monkeypatch.setattr(cm,'DEFAULT_ATTN_MASK_MAX_ELEMENTS',200)
  monkeypatch.setattr(cm,'DEFAULT_OPM_OUTER_MAX_ELEMENTS',200)
  pair_tiled=cm.build_parameterized_pair_stack_coreml(
      N,c_z=Cz,c_hidden_tri_mul=pw['tmo_lp_w'].shape[-1],c_hidden_tri_att=pw['tas_q_w'].shape[-1]//pw['tas_fb_w'].shape[-1],
      num_head=pw['tas_fb_w'].shape[-1],c_hidden_trans=pw['pt_t1_w'].shape[-1],
      compute_precision=ct.precision.FLOAT32,compute_units=ct.ComputeUnit.CPU_ONLY)
  msa_tiled=cm.build_parameterized_msa_opm_coreml(
      S,N,c_m=Cm,c_z=Cz,num_head=mw['mr_fb_w'].shape[-1],c_head=mw['mr_q_w'].shape[-1]//mw['mr_fb_w'].shape[-1],
      c_trans=mw['mt_t1_w'].shape[-1],c_outer=mw['op_lp_w'].shape[-1],
      compute_precision=ct.precision.FLOAT32,compute_units=ct.ComputeUnit.CPU_ONLY)

  for mm,pm in [(mask,pmask),(mask*0,pmask*0)]:
    fp={**pw,'pair_act':z,'pair_mask':pm}
    np.testing.assert_allclose(pair_tiled.predict(fp)['out'],pair_untiled.predict(fp)['out'],rtol=1e-4,atol=1e-4)
    fm={**mw,'msa_act':m,'msa_mask':mm,'pair_act':z}
    u=msa_untiled.predict(fm); t=msa_tiled.predict(fm)
    np.testing.assert_allclose(t['msa_out'],u['msa_out'],rtol=1e-4,atol=1e-4)
    np.testing.assert_allclose(t['pair_out'],u['pair_out'],rtol=1e-4,atol=1e-4)
