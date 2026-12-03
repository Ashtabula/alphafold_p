"""Haiku contracts for surgical fusion, fp16 boundaries and partial OPM."""
from concurrent.futures import ThreadPoolExecutor
import sys
import numpy as np
import pytest


@pytest.mark.skipif(sys.platform!='darwin',reason='Core ML requires macOS')
@pytest.mark.parametrize('stage,device',[(s,u) for u in ('CPU_ONLY','CPU_AND_GPU')
    for s in ('opm_pair','opm_tri','msa','pt')]+[(s,'CPU_AND_NE') for s in ('msa','pt')])
@pytest.mark.parametrize('half',[False,True])
def test_surgical_haiku(stage,half,device):
  if device=='CPU_AND_NE':return native_transition_contract(stage,half)
  import coremltools as ct
  from alphafold.model.macos_coreml_resident_test import oracle_layers
  from alphafold.model.macos_coreml_heterogeneous import build_stage
  rng=np.random.default_rng(511)
  m=rng.normal(size=(6,4,16)).astype(np.float32);z=rng.normal(size=(4,4,8)).astype(np.float32)
  mask=np.ones((6,4),np.float32);pmask=np.ones((4,4),np.float32)
  mf,pf,layers=oracle_layers(m,mask,z,pmask,count=1);pa,mw,pw=layers[0]
  mw=dict(mw);mw['op_ow']=mw.pop('op_o_w');mw['op_ob']=mw.pop('op_o_b')
  dtype=np.float16 if half else np.float32
  low_precision=half or device!='CPU_ONLY';unit=getattr(ct.ComputeUnit,device)
  model=build_stage(6,4,(mw,pw),stage,runtime_weights=True,io_dtype=dtype,
      precision=ct.precision.FLOAT16 if low_precision else ct.precision.FLOAT32,
      compute_units=unit)
  names={v.name for v in model.get_spec().description.input}
  assert model.get_spec().description.output[0].type.multiArrayType.dataType==(
      ct.proto.FeatureTypes_pb2.ArrayFeatureType.FLOAT16 if half else ct.proto.FeatureTypes_pb2.ArrayFeatureType.FLOAT32)
  model=ct.models.MLModel(model.get_spec(),weights_dir=model.weights_dir,compute_units=unit)
  if device=='CPU_AND_NE':
    from coremltools.models.compute_plan import MLComputePlan
    plan=MLComputePlan.load_from_path(model.get_compiled_model_path(),compute_units=unit)
    for op in plan.model_structure.program.functions['main'].block.operations:
      if op.operator_name in ('const','identity'):continue
      usage=plan.get_compute_device_usage_for_mlprogram_operation(op)
      assert usage and type(usage.preferred_compute_device).__name__=='MLNeuralEngineComputeDevice'
  for ma,pm in [(mask,pmask),(np.tril(mask),np.tril(pmask)),(mask*0,pmask*0)]:
    _,col,mt,op=map(np.asarray,mf.apply(pa,m,ma,z));pairs=list(map(np.asarray,pf.apply(pa,op,pm)))
    mi,zi,ref=(mt,z,pairs[-1 if stage=='opm_pair' else 3]) if stage.startswith('opm_') else (col,z,mt) if stage=='msa' else (mt,pairs[3],pairs[-1])
    feed=dict(msa_act=np.array(mi,dtype=dtype,copy=True),pair_act=np.array(zi,dtype=dtype,copy=True),
        msa_mask=ma.copy(),pair_mask=pm.copy(),**mw,**pw)
    out=model.predict({k:v for k,v in feed.items() if k in names})['out']
    # Verified native bridges preserve fp16 output. Stock promotes it to fp32.
    from alphafold.model.macos_coreml_stack_builder import native_fp16_available, native_main_available
    native = native_main_available(ct) or native_fp16_available(ct)
    assert out.dtype==(dtype if native else np.float32)
    np.testing.assert_allclose(out,ref,rtol=.02 if low_precision else .001,atol=.025 if low_precision else .001)


@pytest.mark.skipif(sys.platform!='darwin',reason='Core ML requires macOS')
@pytest.mark.parametrize('native_ne',[False,True])
def test_extra_mlp_pipeline_haiku_and_drained_fallback(native_ne):
  if native_ne:return native_extra_pipeline_contract()
  import coremltools as ct
  import jax
  from scripts.probe_complete_msa import jax_msa_function
  from alphafold.model import macos_coreml_msa as mm
  from alphafold.model.macos_coreml_resident_test import oracle_layers
  from alphafold.model.macos_coreml_heterogeneous import build_stage
  from alphafold.model.macos_coreml_surgical import pipeline_extra
  rng=np.random.default_rng(512)
  m=rng.normal(size=(6,4,16)).astype(np.float32);z=rng.normal(size=(4,4,8)).astype(np.float32)
  mask=np.ones((6,4),np.float32);pmask=np.ones((4,4),np.float32)
  mf=jax_msa_function(extra=True,transformed=True);pa=mf.init(jax.random.PRNGKey(7),m,mask,z)
  pa={k:{n:np.asarray(v).copy() for n,v in d.items()} for k,d in pa.items()}
  for d in pa.values():
    for n,v in d.items():
      if np.all(v==0):d[n]=rng.normal(0,.05,v.shape).astype(np.float32)
  mw=mm.flat_weights({'test/'+k:v for k,v in pa.items()},'test',extra=True)
  mw['op_ow']=mw.pop('op_o_w');mw['op_ob']=mw.pop('op_o_b')
  _,_,layers=oracle_layers(m,mask,z,pmask,count=1);pw=layers[0][2]
  for half in (False,True):
    dtype=np.float16 if half else np.float32;models=[]
    for stage in ('msa','opm_partial'):
      model=build_stage(3,4,(mw,pw),stage,extra=True,io_dtype=dtype,
          backend='nchw' if native_ne and stage=='msa' else 'hwc',
          precision=ct.precision.FLOAT16 if half or native_ne else ct.precision.FLOAT32,
          compute_units=ct.ComputeUnit.CPU_AND_NE if native_ne and stage=='msa' else ct.ComputeUnit.CPU_AND_GPU if native_ne else ct.ComputeUnit.CPU_ONLY)
      names={v.name for v in model.get_spec().description.input}
      model=ct.models.MLModel(model.get_spec(),weights_dir=model.weights_dir,
          compute_units=ct.ComputeUnit.CPU_AND_NE if native_ne and stage=='msa' else ct.ComputeUnit.CPU_AND_GPU if native_ne else ct.ComputeUnit.CPU_ONLY)
      models.append((model,names))
    def call(index,feed):
      model,names=models[index];return model.predict({k:v for k,v in feed.items() if k in names})
    with ThreadPoolExecutor(max_workers=1) as pool:
      for ma in (mask,np.tril(mask),mask*0):
        _,col,mt,op=map(np.asarray,mf.apply(pa,m,ma,z))
        feed=dict(msa_act=np.array(col,dtype=dtype,copy=True),msa_mask=ma.copy(),
            pair_act=np.array(z,dtype=dtype,copy=True),pair_mask=pmask.copy())
        out=pipeline_extra(lambda f:call(0,f),lambda f:call(1,f),feed,3,pool,mw['op_ob'])
        np.testing.assert_allclose(out['msa_out'],mt,rtol=.02 if half or native_ne else .001,atol=.025 if half or native_ne else .001)
        np.testing.assert_allclose(out['pair_out'],op,rtol=.02 if half or native_ne else .001,atol=.025 if half or native_ne else .001)
      events=[]
      def broken(f):events.append('opm');raise RuntimeError('native error')
      assert pipeline_extra(lambda f:call(0,f),broken,feed,3,pool,mw['op_ob'],
          lambda f:events.append('fallback')) is None
      assert events==['opm','fallback']


def test_surgical_full_shape_guard_and_native_failure_fallback():
  from alphafold.model.macos_coreml_surgical import SurgicalMain
  class Runtime:
    _msa_opm_weights={('main',0):{}};_pair_weights={('main',0):{}}
    compaction_counts={}
    def __init__(self):self.original_calls=0
    def run_evoformer_block_fused(self,*args):self.original_calls+=1;return 'full-gpu'
  class Broken:
    def predict(self,feed):
      assert all(v.flags.writeable and v.flags.c_contiguous for v in feed.values())
      raise RuntimeError('retained native failure')
  rt=Runtime();probe=SurgicalMain(rt,dict(row_col=Broken()),dict(row_col={'msa_act','pair_act','msa_mask','pair_mask'}))
  small=np.ones((5,4,16),np.float32);sm=np.ones((5,4),np.float32)
  z=np.zeros((4,4,8),np.float32);pm=np.ones((4,4),np.float32)
  assert probe('main',0,small,sm,z,pm)=='full-gpu'
  assert not probe.disabled and rt.original_calls==1
  probe.compact_shape=(342,238,256)
  m=np.broadcast_to(np.zeros((1,1,256),np.float32),(512,238,256))
  mask=np.zeros((512,238),np.float32);mask[:341]=1
  pair=np.broadcast_to(np.zeros((1,1,128),np.float32),(238,238,128));pm=np.ones((238,238),np.float32)
  assert probe('main',0,m,mask,pair,pm)=='full-gpu'
  assert probe.disabled and rt.original_calls==2
  assert 'retained native failure' in probe.fallbacks[-1]['reason']
  assert probe('main',0,m,mask,pair,pm)=='full-gpu'
  assert rt.original_calls==3 and probe.fallbacks[-1]['reason']=='disabled_after_native_error'


def transition_weights(pa,name,tag):
  norm=pa[name+'/input_layer_norm'];one=pa[name+'/transition1'];two=pa[name+'/transition2']
  return {tag+'_ln_s':norm['scale'][None,None],tag+'_ln_b':norm['offset'][None,None],
          tag+'_t1_w':one['weights'],tag+'_t1_b':one['bias'][None,None],
          tag+'_t2_w':two['weights'],tag+'_t2_b':two['bias'][None,None]}


def writable_params(pa,rng):
  return {k:{n:(rng.normal(0,.05,v.shape).astype(np.float32) if np.all(v==0)
                 else np.array(v,copy=True)) for n,v in d.items()} for k,d in pa.items()}


def native_transition_contract(stage,half):
  """Actual target shape, standalone real Haiku module, not an attention fixture."""
  import coremltools as ct
  import haiku as hk
  import jax
  from alphafold.model import config,modules
  from alphafold.model.macos_coreml_heterogeneous import build_stage
  from coremltools.models.compute_plan import MLComputePlan
  rng=np.random.default_rng(515);cfg=config.model_config('model_3_ptm')
  ec=cfg.model.embeddings_and_evoformer.evoformer;name='msa_transition' if stage=='msa' else 'pair_transition'
  m=rng.normal(size=(342,238,256)).astype(np.float32);z=rng.normal(size=(238,238,128)).astype(np.float32)
  mask=np.ones((342,238),np.float32);pmask=np.ones((238,238),np.float32)
  act=z if stage=='pt' else m;ma=pmask if stage=='pt' else mask
  def forward(x,mask):return x+modules.Transition(ec[name],cfg.model.global_config,name=name)(x,mask,is_training=False)
  fn=hk.without_apply_rng(hk.transform(forward));pa=writable_params(fn.init(jax.random.PRNGKey(5),act,ma),rng)
  mw=dict(mr_qn_s=np.ones((1,1,256),np.float32),mr_fn_s=np.ones((1,1,128),np.float32))
  values=transition_weights(pa,name,'mt' if stage=='msa' else 'pt');pw={}
  (mw if stage=='msa' else pw).update(values)
  dtype=np.float16 if half else np.float32
  model=build_stage(342,238,(mw,pw),stage,runtime_weights=True,io_dtype=dtype,compute_units=ct.ComputeUnit.CPU_AND_NE)
  names={v.name for v in model.get_spec().description.input}
  model=ct.models.MLModel(model.get_spec(),weights_dir=model.weights_dir,compute_units=ct.ComputeUnit.CPU_AND_NE)
  plan=MLComputePlan.load_from_path(model.get_compiled_model_path(),compute_units=ct.ComputeUnit.CPU_AND_NE)
  for op in plan.model_structure.program.functions['main'].block.operations:
    if op.operator_name in ('const','identity'):continue
    usage=plan.get_compute_device_usage_for_mlprogram_operation(op)
    assert usage and type(usage.preferred_compute_device).__name__=='MLNeuralEngineComputeDevice'
  apply=jax.jit(fn.apply)
  for testmask in (ma,np.tril(ma),ma*0):
    expected=np.asarray(apply(pa,act,testmask))
    feed=dict(msa_act=np.array(m,dtype=dtype,copy=True),pair_act=np.array(z,dtype=dtype,copy=True),
        msa_mask=mask.copy(),pair_mask=pmask.copy(),**values)
    feed['pair_mask' if stage=='pt' else 'msa_mask']=testmask.copy()
    observed=model.predict({k:v for k,v in feed.items() if k in names})['out']
    np.testing.assert_allclose(observed,expected,rtol=.02,atol=.025)
    assert np.linalg.norm(observed.astype(float)-expected)/np.linalg.norm(expected)<.001
  # Conversion is now shape-general. Actual placement and numerical validity
  # are distinct measurements, never inferred from CPU_AND_NE selection.
  tiny=build_stage(6,4,(mw,pw),stage,runtime_weights=True,compute_units=ct.ComputeUnit.CPU_AND_NE)
  spec=tiny.get_spec()
  shapes={v.name:tuple(v.type.multiArrayType.shape) for v in spec.description.input}
  assert shapes['msa_act']==(6,4,256)
  assert shapes['pair_act']==(4,4,128)


def native_extra_pipeline_contract():
  """Two full 512-row chunks, real Haiku Transition + OPM, three masks."""
  import coremltools as ct
  import haiku as hk
  import jax
  from alphafold.model import config,modules
  from alphafold.model.macos_coreml_heterogeneous import build_stage
  from alphafold.model.macos_coreml_surgical import pipeline_extra
  rng=np.random.default_rng(516);cfg=config.model_config('model_3_ptm');ec=cfg.model.embeddings_and_evoformer.evoformer
  m=rng.normal(size=(1024,238,64)).astype(np.float32);z=rng.normal(size=(238,238,128)).astype(np.float32)
  mask=np.ones((1024,238),np.float32);pmask=np.ones((238,238),np.float32)
  def forward(m,mask,z):
    m=m+modules.Transition(ec.msa_transition,cfg.model.global_config,name='msa_transition')(m,mask,is_training=False)
    z=z+modules.OuterProductMean(ec.outer_product_mean,cfg.model.global_config,num_output_channel=128,name='outer_product_mean')(m,mask,is_training=False)
    return m,z
  fn=hk.without_apply_rng(hk.transform(forward));pa=writable_params(fn.init(jax.random.PRNGKey(6),m,mask,z),rng)
  mw=dict(mr_qn_s=np.ones((1,1,64),np.float32),mr_fn_s=np.ones((1,1,128),np.float32),**transition_weights(pa,'msa_transition','mt'))
  norm=pa['outer_product_mean/layer_norm_input'];op=pa['outer_product_mean']
  mw.update(op_ln_s=norm['scale'][None,None],op_ln_b=norm['offset'][None,None],
      op_ow=op['output_w'].reshape(-1,128),op_ob=op['output_b'])
  for tag,name in [('lp','left_projection'),('rp','right_projection')]:
    value=pa['outer_product_mean/'+name];mw['op_'+tag+'_w']=value['weights'];mw['op_'+tag+'_b']=value['bias'][None,None]
  apply=jax.jit(fn.apply)
  for half in (False,True):
    dtype=np.float16 if half else np.float32;models=[]
    for stage,unit,backend in [('msa',ct.ComputeUnit.CPU_AND_NE,'nchw'),('opm_partial',ct.ComputeUnit.CPU_AND_GPU,'hwc')]:
      model=build_stage(512,238,(mw,{}),stage,extra=True,backend=backend,io_dtype=dtype,compute_units=unit)
      names={v.name for v in model.get_spec().description.input}
      models.append((ct.models.MLModel(model.get_spec(),weights_dir=model.weights_dir,compute_units=unit),names))
    def call(i,f):
      model,names=models[i];return model.predict({k:v for k,v in f.items() if k in names})
    with ThreadPoolExecutor(max_workers=1) as pool:
      for ma in (mask,np.tril(mask),mask*0):
        mt,op=map(np.asarray,apply(pa,m,ma,z))
        feed=dict(msa_act=np.array(m,dtype=dtype,copy=True),msa_mask=ma.copy(),
            pair_act=np.array(z,dtype=dtype,copy=True),pair_mask=pmask.copy())
        out=pipeline_extra(lambda f:call(0,f),lambda f:call(1,f),feed,512,pool,mw['op_ob'])
        for actual,expected in [(out['msa_out'],mt),(out['pair_out'],op)]:
          np.testing.assert_allclose(actual,expected,rtol=.02,atol=.025)
          assert np.linalg.norm(actual.astype(float)-expected)/np.linalg.norm(expected)<.001
