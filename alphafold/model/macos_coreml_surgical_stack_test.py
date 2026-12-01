"""Single stack callback contracts against real multilevel Haiku operators."""
import numpy as np
import pytest
from alphafold.model.macos_coreml_surgical import SurgicalMainStack

@pytest.mark.parametrize('half',[False,True])
@pytest.mark.parametrize('failure',[None,0,4,'empty'])
def test_stack_haiku_templates_masks_and_transactional_fallback(half,failure):
  from alphafold.model.macos_coreml_resident_test import oracle_layers
  rng=np.random.default_rng(621);dtype=np.float16 if half else np.float32
  # Two active template-like appended rows, plus identical masked padding.
  m=rng.normal(size=(8,4,16)).astype(dtype);m[5:]=m[4]
  z=rng.normal(size=(4,4,8)).astype(dtype)
  mask=np.ones((8,4),np.float32);mask[4:]=0;mask[1,1:3]=0
  if failure=='empty':mask[:,1]=0
  pm=np.tril(np.ones((4,4),np.float32))
  mf,pf,layers=oracle_layers(m.astype(np.float32),mask,z.astype(np.float32),pm)
  class Runtime:
    _msa_opm_weights={('main',i):{'layer':np.array(i,np.float32)} for i in range(2)}
    _pair_weights={('main',i):{} for i in range(2)}
    def __init__(self):self.inputs=[]
    def has_fused_evoformer_block(self,*a,**kw):return True
    def run_evoformer_block_fused(self,path,i,m,mask,z,pm):
      self.inputs.append((i,m.copy(),z.copy()))
      _,_,m,z=mf.apply(layers[i][0],m.astype(np.float32),mask,z.astype(np.float32))
      return np.asarray(m,np.float32),np.asarray(pf.apply(layers[i][0],z,pm)[-1],np.float32)
  runtime=Runtime();counter=[0]
  class Model:
    def __init__(self,stage):self.stage=stage
    def predict(self,f):
      n=counter[0];counter[0]+=1
      if n==failure:
        f['pair_act'][:]=123  # Native staging must not alias original state.
        raise RuntimeError('injected native error')
      i=int(f['layer']);pa=layers[i][0]
      row,col,mt,op=mf.apply(pa,f['msa_act'].astype(np.float32),f['msa_mask'],f['pair_act'].astype(np.float32))
      out=col if self.stage=='row_col' else mt if self.stage=='msa' else pf.apply(pa,op,f['pair_mask'])[-1]
      # MSA/OPM fixture includes all stages, so for transition-only and
      # opm_pair use their actual entry stage via direct modules below.
      if self.stage!='row_col':out=stage_apply(pa,self.stage,f)
      return {'out':np.asarray(out,dtype)}
  import haiku as hk
  import jax
  from alphafold.model import config,modules
  cfg=config.model_config('model_3_ptm');ec=cfg.model.embeddings_and_evoformer.evoformer
  def stage_apply(pa,stage,f):
    def forward(m,mask,z,pm):
      if stage=='msa':return m+modules.Transition(ec.msa_transition,cfg.model.global_config,name='msa_transition')(m,mask,is_training=False)
      z=z+modules.OuterProductMean(ec.outer_product_mean,cfg.model.global_config,num_output_channel=8,name='outer_product_mean')(m,mask,is_training=False)
      return z
    fn=hk.without_apply_rng(hk.transform(forward))
    result=fn.apply(pa,f['msa_act'].astype(np.float32),f['msa_mask'],f['pair_act'].astype(np.float32),f['pair_mask'])
    return pf.apply(pa,result,f['pair_mask'])[-1] if stage=='opm_pair' else result
  names={s:{'msa_act','msa_mask','pair_act','pair_mask','layer'} for s in SurgicalMainStack.stages}
  stack=SurgicalMainStack(runtime,{s:Model(s) for s in names},names,dtype=dtype,layers=2)
  stack.compact_shape=(5,4,16)
  assert stack.eligible('main',m.shape,z.shape,2)
  before=m.copy(),z.copy();out=stack('main',m,mask,z,pm)
  np.testing.assert_array_equal(m,before[0]);np.testing.assert_array_equal(z,before[1])
  assert all(v.dtype==dtype for v in out)
  om,oz=m,z
  for i in range(2):om,oz=runtime.run_evoformer_block_fused('main',i,om,mask,oz,pm)
  for got,want in zip(out,(om,oz)):
    np.testing.assert_allclose(got,want,rtol=.03 if half else .001,atol=.03 if half else .001)
  assert bool(stack.fallbacks)==(failure is not None)
  if failure in (0,4):
    np.testing.assert_array_equal(runtime.inputs[0][1],m)
    np.testing.assert_array_equal(runtime.inputs[0][2],z)
    assert stack.disabled
  assert set(stack.weights[('main',0)])==set(stack.stages)


@pytest.mark.parametrize('half',[False,True])
def test_native_gpu_stack_ablation_against_full_haiku(half):
  import coremltools as ct
  from alphafold.model.macos_coreml_heterogeneous import build_stage
  from alphafold.model.macos_coreml_resident_test import oracle_layers
  rng=np.random.default_rng(622);dtype=np.float16 if half else np.float32
  m=rng.normal(size=(8,4,16)).astype(dtype);m[5:]=m[4]
  z=rng.normal(size=(4,4,8)).astype(dtype);mask=np.ones((8,4),np.float32);mask[4:]=0
  pm=np.tril(np.ones((4,4),np.float32))
  mf,pf,layers=oracle_layers(m.astype(np.float32),mask,z.astype(np.float32),pm)
  class Runtime:
    _msa_opm_weights={};_pair_weights={}
    def has_fused_evoformer_block(self,*a,**kw):return True
    def run_evoformer_block_fused(self,*args):raise AssertionError('Unexpected native fallback')
  runtime=Runtime()
  for i,(_,mw,pw) in enumerate(layers):
    mw=dict(mw);mw['op_ow']=mw.pop('op_o_w');mw['op_ob']=mw.pop('op_o_b')
    runtime._msa_opm_weights[('main',i)]=mw;runtime._pair_weights[('main',i)]=pw
  models={};names={}
  for stage in SurgicalMainStack.stages:
    model=build_stage(5,4,(runtime._msa_opm_weights[('main',0)],layers[0][2]),stage,
        runtime_weights=True,io_dtype=dtype,compute_units=ct.ComputeUnit.CPU_AND_GPU)
    names[stage]={v.name for v in model.get_spec().description.input}
    models[stage]=ct.models.MLModel(model.get_spec(),weights_dir=model.weights_dir,compute_units=ct.ComputeUnit.CPU_AND_GPU)
  # Stock bridge promotes half outputs: adapt only this test's model wrapper;
  # native contract itself is verified by the separate explicit bridge suite.
  class Contract:
    def __init__(self,model):self.model=model
    def predict(self,feed):return {'out':self.model.predict(feed)['out'].astype(dtype)}
  stack=SurgicalMainStack(runtime,{s:Contract(v) for s,v in models.items()},names,dtype=dtype,layers=2)
  stack.compact_shape=(5,4,16)
  # Cached slices own their dtype conversion and do not reference dict merges.
  assert set(stack.weights[('main',0)]['msa'])=={k for k in names['msa'] if k.startswith('mt_')}
  om,oz=m.astype(np.float32),z.astype(np.float32)
  for pa,_,_ in layers:
    _,_,om,oz=mf.apply(pa,om,mask,oz);oz=pf.apply(pa,oz,pm)[-1]
  got=stack('main',m,mask,z,pm)
  for a,b in zip(got,(om,oz)):np.testing.assert_allclose(a,b,rtol=.02,atol=.03)
  assert stack.executed_layers==2 and not stack.fallbacks


def test_stack_loader_gpu_switch_and_automatic_stock_fp32(monkeypatch):
  import coremltools as ct
  from types import SimpleNamespace
  monkeypatch.setattr(ct,'__file__','/stock/coremltools/__init__.py')
  calls=[]
  monkeypatch.setattr(ct.models,'CompiledMLModel',lambda path,compute_units:calls.append((path,compute_units)))
  monkeypatch.setattr(ct.models.utils,'load_spec',lambda path:SimpleNamespace(description=SimpleNamespace(input=[])))
  class Runtime:
    _msa_opm_weights={};_pair_weights={}
    def run_evoformer_block_fused(self,*a):raise AssertionError('Unexpected call')
  report=dict(status='OBSERVED_NOT_ACCEPTED',ANECCompile_FAILED_count=0,
      arguments=dict(fp16_io=False,fp16_weights=False),models=[dict(stage=s,runtime_weights=True,compiled_path='/task/'+s+'.mlmodelc') for s in SurgicalMainStack.stages])
  stack=SurgicalMainStack.load(Runtime(),report)
  ne=list(calls);calls.clear()
  SurgicalMainStack.load(Runtime(),report,gpu=True)
  assert all(a[0]==b[0] for a,b in zip(ne,calls))
  assert [i for i,(a,b) in enumerate(zip(ne,calls)) if a[1]!=b[1]]==[1]
  half=dict(report,arguments=dict(fp16_io=True,fp16_weights=True))
  fallback=SurgicalMainStack.load(Runtime(),half,fp32_report=report)
  assert fallback.dtype==np.float32
  with pytest.raises(ValueError,match='bridge unavailable'):SurgicalMainStack.load(Runtime(),half)
