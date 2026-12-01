"""Haiku-verified full-key Extra MSA and partial OPM chunk contracts."""
from concurrent.futures import ThreadPoolExecutor
import sys
import numpy as np
import pytest


@pytest.mark.skipif(sys.platform!='darwin',reason='Core ML requires macOS')
@pytest.mark.parametrize('extra',[False,True])
@pytest.mark.parametrize('backend',['hwc','nchw'])
def test_chunked_transition_partial_opm_haiku_bias_once_and_fallback(extra,backend):
  import coremltools as ct
  import jax
  from scripts.probe_complete_msa import jax_msa_function
  from alphafold.model import macos_coreml as cm,macos_coreml_msa as mm
  from alphafold.model.macos_coreml_heterogeneous import build_stage,predict_chunks
  rng=np.random.default_rng(405)
  m=rng.normal(size=(5,4,16)).astype(np.float32);z=rng.normal(size=(4,4,8)).astype(np.float32)
  mask=np.ones((5,4),np.float32);pmask=np.ones((4,4),np.float32)
  mf=jax_msa_function(extra=extra,transformed=True)
  pa=mf.init(jax.random.PRNGKey(4),m,mask,z)
  pa={k:{n:np.asarray(v).copy() for n,v in d.items()} for k,d in pa.items()}
  for d in pa.values():
    for n,v in d.items():
      if np.all(v==0):d[n]=rng.normal(0,.05,v.shape).astype(np.float32)
  full={'test/'+k:v for k,v in pa.items()};mw=mm.flat_weights(full,'test',extra=extra)
  mw['op_ow']=mw.pop('op_o_w');mw['op_ob']=mw.pop('op_o_b')
  # Pair weights are unused by these stages; reuse a genuine Haiku fixture.
  from alphafold.model.macos_coreml_resident_test import oracle_layers
  _,_,layers=oracle_layers(m,mask,z,pmask,count=1);pw=layers[0][2]
  stages=['msa_partial_opm']+(['row','col'] if extra else [])
  models={}
  for stage in stages:
    model=build_stage(5 if stage=='col' else 3,3 if stage=='col' else 4,(mw,pw),stage,
        backend=backend,extra=extra,precision=ct.precision.FLOAT32,compute_units=ct.ComputeUnit.CPU_ONLY)
    models[stage]=ct.models.MLModel(model.get_spec(),weights_dir=model.weights_dir,compute_units=ct.ComputeUnit.CPU_ONLY)
  calls=[]
  def fallback(feed):calls.append(True);return 'fallback'
  with ThreadPoolExecutor(max_workers=2) as pool:
    for ma in [mask,np.array([[1,0,1,1],[0,0,0,0],[1,0,0,1],[0,0,1,0],[1,0,0,0]],np.float32),mask*0]:
      row,col,mt,op=map(np.asarray,mf.apply(pa,m,ma,z))
      for stage in stages:
        mi=m if stage=='row' else row if stage=='col' else col
        feed={k:np.array(v,dtype=np.float32,copy=True) for k,v in dict(msa_act=mi,msa_mask=ma,pair_act=z,pair_mask=pmask).items()}
        result=predict_chunks([models[stage],models[stage]],feed,stage,3,pool,mw['op_ob'],fallback)
        expected=row if stage=='row' else col if stage=='col' else mt
        np.testing.assert_allclose(result['msa_out'],expected,rtol=1e-3,atol=1e-3)
        if stage=='msa_partial_opm':np.testing.assert_allclose(result['pair_out'],op,rtol=1e-3,atol=1e-3)
    assert not calls
    assert predict_chunks([],feed,'msa_partial_opm',3,pool,mw['op_ob'],fallback)=='fallback'
    class Broken:
      def predict(self,feed):raise RuntimeError('native failed')
    assert predict_chunks([Broken(),Broken()],feed,'msa_partial_opm',3,pool,mw['op_ob'],fallback)=='fallback'
    assert len(calls)==2
