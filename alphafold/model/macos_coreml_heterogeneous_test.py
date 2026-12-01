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
