"""Complete resident graph against actual Haiku, including masked biases."""
import sys
import numpy as np
import pytest


def oracle_layers(msa, mask, pair, pmask, count=2):
  import jax
  from scripts.probe_complete_msa import jax_msa_function
  from scripts.probe_complete_pair import jax_pair_function
  from alphafold.model import macos_coreml as cm, macos_coreml_msa as mm
  mf=jax_msa_function(transformed=True)
  pf=jax_pair_function(transformed=True)
  rng=np.random.default_rng(91)
  layers=[]
  for i in range(count):
    params=dict(mf.init(jax.random.PRNGKey(i),msa,mask,pair))
    params.update(pf.init(jax.random.PRNGKey(10+i),pair,pmask))
    params={k:{n:np.asarray(v).copy() for n,v in d.items()} for k,d in params.items()}
    for d in params.values():
      for n,v in d.items():
        if np.all(v==0):
          d[n]=rng.normal(0,.05,v.shape).astype(np.float32)
    full={'test/'+k:v for k,v in params.items()}
    layers.append((params,mm.flat_weights(full,'test'),cm.extract_pair_stack_weights(full,'test')))
  return mf,pf,layers


@pytest.mark.skipif(sys.platform!='darwin',reason='Core ML requires macOS')
@pytest.mark.parametrize('attention',['explicit','sdpa','sdpa_batched'])
@pytest.mark.parametrize('count',[1,2])
@pytest.mark.parametrize('final_only',[False,True])
def test_resident_complete_masks_biases_and_two_layers(attention,count,final_only):
  import coremltools as ct
  from alphafold.model.macos_coreml_resident import build_resident
  rng=np.random.default_rng(71)
  msa=rng.normal(size=(5,4,16)).astype(np.float32)
  pair=rng.normal(size=(4,4,8)).astype(np.float32)
  mask=np.ones((5,4),np.float32)
  pmask=np.ones((4,4),np.float32)
  mf,pf,layers=oracle_layers(msa,mask,pair,pmask,count=count)
  model=build_resident(5,4,[(m,p) for _,m,p in layers],attention=attention,
      precision=ct.precision.FLOAT32,compute_units=ct.ComputeUnit.CPU_ONLY,skip_model_load=False,
      expose_stages=not final_only)
  # Inspect lowered graph, rather than assuming the source algebra stays 4D.
  for op in model._mil_program.functions['main'].operations:
    for out in op.outputs:
      assert out.rank<=4
  for mm,pm in [(mask,pmask),(np.array([[1,0,1,1],[0,0,0,0],[1,0,0,1],
      [0,0,1,0],[1,0,0,0]],np.float32),np.tril(pmask)),(mask*0,pmask*0)]:
    m,z=msa,pair
    stages=[]
    for params,_,_ in layers:
      row,col,m,z=mf.apply(params,m,mm,z)
      opm=z
      pairs=pf.apply(params,z,pm)
      z=pairs[-1]
      stages.extend([row,col,m,opm,*pairs])
    pack=lambda x:np.ascontiguousarray(x.transpose(2,0,1)[None])
    out=model.predict(dict(msa_act=pack(msa),msa_mask=mm[None,None],
                           pair_act=pack(pair),pair_mask=pm[None,None]))
    expected=[m,z] if final_only else stages+[m,z]
    for name,ref in zip([v.name for v in model.get_spec().description.output],expected):
      np.testing.assert_allclose(out[name][0].transpose(1,2,0),ref,rtol=1e-3,atol=1e-3,
                                err_msg=f'{name} mask={mm}')


def test_resident_guard_restoration_and_fallback():
  from alphafold.model.macos_coreml_resident import run_guarded_group
  msa=np.ones((5,3,8),np.float32); mask=np.ones((5,3),np.float32); mask[2:]=0
  pair=np.ones((3,3,4),np.float32); pmask=np.ones((3,3),np.float32)
  class Model:
    def predict(self,feed):
      return dict(msa_out=feed['msa_act']+2,pair_out=feed['pair_act']+3)
  calls=[]
  def fallback(*args):
    calls.append(True)
    return 'full'
  m,z=run_guarded_group(Model(),msa,mask,pair,pmask,fallback)
  np.testing.assert_array_equal(m,msa+2)
  np.testing.assert_array_equal(z,pair+3)
  assert not calls
  mask[:,1]=0
  assert run_guarded_group(Model(),msa,mask,pair,pmask,fallback)=='full'
  mask[:,1]=1
  class Broken:
    def predict(self,feed): raise RuntimeError('native failed')
  assert run_guarded_group(Broken(),msa,mask,pair,pmask,fallback)=='full'
  assert len(calls)==2


@pytest.mark.skipif(sys.platform!='darwin',reason='Core ML requires macOS')
def test_two_layer_compact_restoration_against_full_haiku():
  import coremltools as ct
  from alphafold.model.macos_coreml_resident import build_resident,run_guarded_group
  rng=np.random.default_rng(106)
  msa=rng.normal(size=(5,4,16)).astype(np.float32)
  msa[3:]=msa[2]
  mask=np.ones((5,4),np.float32);mask[2:]=0
  pair=rng.normal(size=(4,4,8)).astype(np.float32)
  pmask=np.ones((4,4),np.float32)
  mf,pf,layers=oracle_layers(msa,mask,pair,pmask)
  m,z=msa,pair
  for pa,_,_ in layers:
    _,_,m,z=mf.apply(pa,m,mask,z)
    z=pf.apply(pa,z,pmask)[-1]
  model=build_resident(3,4,[(mw,pw) for _,mw,pw in layers],
      precision=ct.precision.FLOAT32,compute_units=ct.ComputeUnit.CPU_ONLY,skip_model_load=False)
  def forbidden(*args):raise AssertionError('Eligible two-layer compact path fell back')
  got=run_guarded_group(model,msa,mask,pair,pmask,forbidden)
  for a,b in zip(got,(m,z)):
    np.testing.assert_allclose(a,b,rtol=1e-3,atol=1e-3)
