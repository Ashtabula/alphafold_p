"""Synthetic contract tests; these are not biological benchmark evidence."""
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
import numpy as np
import pytest

from alphafold.model.macos_coreml_shapes import (
    ShapeStackCache, allocation_estimate, admit, cache_identity, identity_digest)
from alphafold.model.macos_coreml_surgical import SurgicalMainStack, execution_plan


def fixture_runtime(compact=True):
  rt=SimpleNamespace(compact_main_msa=compact,compute_precision='fp16',compile_stats={},
      _msa_opm_weights={('main',0):{'w':np.ones((2,2),np.float32)}},
      _pair_weights={('main',0):{}},seen=[])
  rt.has_fused_evoformer_block=lambda *a,**kw:True
  def original(path,i,m,mask,z,pmask):
    rt.seen.append((m.copy(),z.copy(),mask.copy(),pmask.copy()))
    return m+1,z+2
  rt.run_evoformer_block_fused=original
  return rt


def inputs(n,m=7):
  a=np.zeros((m,n,3),np.float32)
  mask=np.ones((m,n),np.float32)
  return a,mask,np.zeros((n,n,2),np.float32),np.ones((n,n),np.float32)


@pytest.mark.parametrize('n',[17,37,65,129])
@pytest.mark.parametrize('case',['compact','off','all_active','nonuniform','empty_column','all_masked'])
def test_masks_keep_full_semantics(n,case):
  m,mask,z,pm=inputs(n)
  compact=case!='off'
  if case not in ('off','all_active'):
    mask[3:]=0
  if case=='nonuniform':m[-1]=2
  if case=='empty_column':mask[:,3]=0
  if case=='all_masked':mask[:]=0
  kept,inverse=execution_plan(m,mask,z,pm,compact=compact)
  assert len(kept)==(4 if case=='compact' else len(m))
  np.testing.assert_array_equal(m[kept][inverse],m)


@pytest.mark.parametrize('which',['m','z','mask','pm'])
def test_invalid_inputs_reject(which):
  values=list(inputs(17))
  a=values[['m','mask','z','pm'].index(which)]
  a.flat[0]=np.nan if which in ('m','z') else .5
  with pytest.raises(ValueError,match='nonfinite'):execution_plan(*values,compact=False)


def test_cache_shape_switching_compaction_lru_and_close():
  rt=fixture_runtime();rt.main_stack_cache_entries=2
  made=[]
  class Stack:
    fallbacks=[]
    def __init__(self,shape):self.shape=shape;self.closed=False
    def __call__(self,path,m,mask,z,pmask,**kw):return m+1,z+2
    def close(self):self.closed=True
    def report(self):return dict(shape=self.shape)
  def resolve(shape,identity):
    result=Stack(shape);made.append(result);return result
  ident=lambda shape:cache_identity(rt,shape,bridge_sha256='abc',half=True,native=True)
  cache=ShapeStackCache(rt,1,resolve,ident)
  for n,active in [(17,3),(37,3),(17,3),(17,4),(65,7),(129,7)]:
    m,mask,z,pm=inputs(n);mask[active:]=0
    got=cache('main',m,mask,z,pm)
    np.testing.assert_array_equal(got[0],m+1)
    assert len(cache.entries)<=2
  assert len(made)==5
  assert any(e['event']=='hit' for e in cache.events)
  assert made[0].closed
  cache.close();assert not cache.entries and all(s.closed for s in made)


def test_cache_identity_separates_weights_precision_dtype_bridge_and_lowering():
  rt=fixture_runtime()
  identity=lambda **kw:cache_identity(rt,(7,17,3,2,1),**dict(dict(bridge_sha256='abc',half=True,native=True),**kw))
  first=identity();keys={identity_digest(first)}
  for update in (dict(half=False),dict(native=False),dict(bridge_sha256='changed')):
    keys.add(identity_digest(identity(**update)))
  rt._msa_opm_weights[('main',0)]['w'][0,0]=2
  keys.add(identity_digest(identity()))
  rt.compute_precision='fp32';keys.add(identity_digest(identity()))
  rt.main_stack_backings=False;keys.add(identity_digest(identity()))
  rt.main_stack_tri_attn_tile=5;keys.add(identity_digest(identity()))
  rt.main_stack_opm_tile=4;keys.add(identity_digest(identity()))
  rt.main_stack_row_attn_tile=3;keys.add(identity_digest(identity()))
  assert len(keys)==10


def test_source_allocation_admission_no_residue_cutoff():
  heads=dict(row=8,col=8,tri_start=4,tri_end=4)
  estimates=[allocation_estimate((512,n,256,128,48),heads=heads,outer_channels=32)
             for n in (17,505,949,2180)]
  assert all(a['estimated_bytes']<b['estimated_bytes'] for a,b in zip(estimates,estimates[1:]))
  for estimate in estimates:
    assert admit(estimate,dict(total=10**15,available=10**15))['estimate_within_budget']
    result=admit(estimate,dict(total=100,available=100))
    assert not result['estimate_within_budget'] and not result['blocks_execution']
    assert 'admitted' not in result


@pytest.mark.parametrize('query_failure',[False,True])
def test_prepare_admits_actual_compact_depth_before_base_compilation(monkeypatch,tmp_path,query_failure):
  from alphafold.model import macos_coreml as cm,macos_coreml_shapes as shapes
  from alphafold.model.macos_coreml_resources import CoreMLResourceError
  from alphafold.model import macos_coreml_stack_builder as builder
  params={}
  for tag in ('msa_row_attention_with_pair_bias','msa_column_attention',
              'triangle_attention_starting_node','triangle_attention_ending_node'):
    params['evo/'+tag+'/attention']={'query_w':np.ones((1,3,2,2),np.float32)}
  params['evo/pair_transition/input_layer_norm']={'scale':np.ones((1,2),np.float32)}
  params['evo/outer_product_mean']={'output_w':np.ones((1,2,2,2),np.float32)}
  observed=[]
  def estimate(shape,**kwargs):
    observed.append(shape)
    return dict(estimated_bytes=shape[0]*100)
  monkeypatch.setattr(shapes,'allocation_estimate',estimate)
  from alphafold.model import macos_coreml_resources as resources
  def memory():
    if query_failure:raise RuntimeError('memory telemetry unavailable')
    return dict(total=100,available=1)
  monkeypatch.setattr(resources,'live_memory',memory)
  made=[]
  monkeypatch.setattr(cm,'build_transition_coreml',lambda *a,**kw:made.append(True))
  monkeypatch.setattr(builder,'build_stack',lambda *a,**kw:None)
  rt=cm.CoreMLHybridRuntime(enabled_subgraphs=('pair_transition',),work_dir=tmp_path,
      inspect_first_layer_plan=False,experimental_ane_main_stack=True)
  try:
    rt.prepare(params,num_res=17,num_seq=7,evoformer_prefix='evo',num_evoformer_blocks=1)
    assert made
    rt.prepare(params,num_res=17,num_seq=7,expected_main_seq=4,evoformer_prefix='evo',num_evoformer_blocks=1)
    assert made and [s[0] for s in observed]==[7,4]
  finally:rt.close()


def test_memory_query_error_is_diagnostic(monkeypatch):
  from alphafold.model import macos_coreml_resources as resources
  def fail():raise resources.CoreMLResourceError(dict(stage='memory_query'))
  monkeypatch.setattr(resources,'live_memory',fail)
  result=admit(dict(estimated_bytes=123))
  assert result['memory_observation'] is None and result['memory_query_error']
  assert not result['blocks_execution'] and 'admitted' not in result
  assert 'available_bytes' not in result


def test_prepare_actual_allocation_failure_is_typed(monkeypatch,tmp_path):
  from alphafold.model import macos_coreml as cm,macos_coreml_stack_builder as builder
  from alphafold.model.macos_coreml_resources import CoreMLResourceError
  def fail(*a,**kw):raise MemoryError('deterministic actual allocation failure')
  monkeypatch.setattr(builder,'build_stack',fail)
  rt=cm.CoreMLHybridRuntime(enabled_subgraphs=(),work_dir=tmp_path,
      experimental_ane_main_stack=True)
  try:
    with pytest.raises(CoreMLResourceError) as error:
      rt.prepare({},num_res=17,num_seq=7,num_evoformer_blocks=1)
    assert error.value.exit_code==75
    assert not rt.fallback_counts
  finally:rt.close()


def test_predict_actual_allocation_failure_never_replays(monkeypatch):
  from alphafold.model import model,config
  from alphafold.model.macos_coreml_resources import CoreMLResourceError
  runner=object.__new__(model.RunModel);runner.config=config.model_config('model_3_ptm')
  runner.params={};runner.multimer_mode=False;runner.init_params=lambda feat:None
  def fail(*a,**kw):raise MemoryError('deterministic actual allocation failure')
  runner._coreml_runtime=SimpleNamespace(prepare=fail,last_runtime_error=None,fallback_counts={})
  runner._apply_coreml=lambda *a:pytest.fail('prepare must stop inference')
  runner._apply_jax=lambda *a:pytest.fail('actual resource error must not replay')
  with pytest.raises(CoreMLResourceError) as error:
    runner.predict(dict(seq_mask=np.ones((1,17)),msa_feat=np.ones((1,7,17,49))),42)
  assert error.value.exit_code==75 and not runner._coreml_runtime.fallback_counts


def test_preparation_failure_gpu_replay():
  rt=fixture_runtime()
  def resolve(*a):raise RuntimeError('compiler unsupported')
  cache=ShapeStackCache(rt,1,resolve,lambda shape:dict(shape=shape))
  m,mask,z,pm=inputs(17)
  a,b=cache('main',m,mask,z,pm)
  np.testing.assert_array_equal(a,m+1);np.testing.assert_array_equal(b,z+2)
  np.testing.assert_array_equal(rt.seen[0][0],m)
  assert cache.fallbacks and rt.compact_main_msa


def test_missing_gpu_fallback_is_ineligible():
  rt=fixture_runtime();rt.has_fused_evoformer_block=lambda *a,**kw:False
  cache=ShapeStackCache(rt,1,None,None)
  assert not cache.eligible('main',(7,17,3),(17,17,2),1)


def test_resource_failure_never_replays_another_route():
  from alphafold.model.macos_coreml_resources import CoreMLResourceError
  rt=fixture_runtime()
  def resolve(*a):raise MemoryError('allocation')
  cache=ShapeStackCache(rt,1,resolve,lambda shape:dict(shape=shape))
  with pytest.raises(CoreMLResourceError) as error:cache('main',*inputs(17))
  assert error.value.exit_code==75
  assert error.value.diagnostic['shape']==[7,17,3,2,1]
  assert not rt.seen


def test_predict_resource_error_does_not_leak_into_next_shape_prepare(monkeypatch):
  from alphafold.model import model, config
  from alphafold.model.macos_coreml_resources import CoreMLResourceError
  runner=object.__new__(model.RunModel)
  runner.config=config.model_config('model_3_ptm')
  runner.params={};runner.multimer_mode=False
  runner.init_params=lambda feat:None
  seen=[]
  def prepare(*args,**kwargs):
    seen.append(kwargs['num_res'])
    if len(seen)==1:
      raise CoreMLResourceError(dict(stage='prepare',shape=[7,17],reason='test'))
    assert runner._coreml_runtime.last_runtime_error is None
    raise ValueError('shape B non-resource preparation failure')
  rt=SimpleNamespace(prepare=prepare,last_runtime_error=None,
      fallback_counts={},close=lambda:None)
  runner._coreml_runtime=rt
  runner._apply_coreml=lambda *args:pytest.fail('prepare must fail first')
  fallback=[]
  runner._apply_jax=lambda *args:(fallback.append(True) or {})
  monkeypatch.setattr(model,'get_confidence_metrics',lambda *args,**kwargs:{})
  def features(n):
    return dict(seq_mask=np.ones((1,n)),msa_feat=np.ones((1,7,n,49)))
  with pytest.raises(CoreMLResourceError):runner.predict(features(17),42)
  assert rt.last_runtime_error is None and not fallback
  assert runner.predict(features(37),42)=={}
  assert seen==[17,37] and fallback==[True]
  assert rt.fallback_counts['predict_runtime_fallback']==1


def test_template_rows_do_not_reshape_the_main_only_mask(monkeypatch):
  from alphafold.model import model,config
  from alphafold.model.macos_coreml_numerics import CoreMLNumericalRangeError
  runner=object.__new__(model.RunModel);runner.config=config.model_config('model_3_ptm')
  evo=runner.config.model.embeddings_and_evoformer
  evo.template.enabled=True;evo.template.embed_torsion_angles=True
  runner.params={};runner.multimer_mode=False;runner.init_params=lambda feat:None
  seen=[]
  def prepare(*args,**kwargs):
    seen.append(kwargs)
    raise CoreMLNumericalRangeError(dict(stage='test_stop_before_compilation'))
  runner._coreml_runtime=SimpleNamespace(prepare=prepare,last_runtime_error=None,compact_main_msa=True)
  runner._apply_coreml=lambda *a:pytest.fail('test stops before inference')
  feat=dict(seq_mask=np.ones((1,17)),msa_feat=np.ones((1,7,17,49)),
      msa_mask=np.ones((1,7,17)),template_aatype=np.zeros((1,4,17)))
  with pytest.raises(CoreMLNumericalRangeError):runner.predict(feat,42)
  assert seen[0]['num_seq']==seen[0]['expected_main_seq']==11


def test_native_allocation_failure_never_replays_gpu():
  from alphafold.model.macos_coreml_resources import CoreMLResourceError
  rt=fixture_runtime(False)
  class Broken:
    def predict(self,feed):raise RuntimeError('std::bad_alloc')
  stack=SurgicalMainStack(rt,{}, {},layers=1,native_runner=Broken())
  with pytest.raises(CoreMLResourceError) as error:stack('main',*inputs(17))
  assert error.value.diagnostic['stage']=='main_inference'
  assert not rt.seen and not stack.fallbacks


def test_nonfinite_native_output_is_typed_and_never_replayed():
  from alphafold.model.macos_coreml_numerics import CoreMLNumericalRangeError
  rt=fixture_runtime(False)
  class Broken:
    def predict(self,feed):
      return dict(msa_out=feed['msa_act'],pair_out=np.full_like(feed['pair_act'],np.inf))
  stack=SurgicalMainStack(rt,{}, {},layers=1,native_runner=Broken())
  with pytest.raises(CoreMLNumericalRangeError) as error:stack('main',*inputs(17))
  assert error.value.diagnostic['stage']=='native_main_output'
  assert error.value.diagnostic['nonfinite_count']==17*17*2
  assert not rt.seen and not stack.fallbacks
  cache=ShapeStackCache(rt,1,lambda *args:stack,lambda shape:dict(shape=shape))
  with pytest.raises(CoreMLNumericalRangeError):cache('main',*inputs(17))
  assert not rt.seen and not cache.fallbacks


@pytest.fixture
def cli_for_diagnostics():
  # These tests inject app.run failures without invoking relaxation.
  relax = ModuleType('alphafold.relax.relax')
  relax.AmberRelaxation = object
  with patch.dict(sys.modules, {relax.__name__: relax}):
    import run_alphafold
    yield run_alphafold


def test_numerical_range_cli_diagnostic(monkeypatch,capsys,cli_for_diagnostics):
  import json
  cli = cli_for_diagnostics
  from alphafold.model.macos_coreml_numerics import CoreMLNumericalRangeError
  def fail(*args,**kwargs):
    raise CoreMLNumericalRangeError(dict(stage='native_input_cast',shape=[7,17,3]))
  monkeypatch.setattr(cli.app,'run',fail)
  with pytest.raises(SystemExit) as error:cli.run_cli()
  assert error.value.code==65
  assert json.loads(capsys.readouterr().err)['error']=='NUMERICAL_RANGE'


def test_resource_cli_diagnostic_and_stable_nonzero(monkeypatch,capsys,cli_for_diagnostics):
  import json
  cli = cli_for_diagnostics
  from alphafold.model.macos_coreml_resources import CoreMLResourceError
  def fail(*a,**kw):
    raise CoreMLResourceError(dict(shape=[7,17,3,2,1],stage='main_specialization',
        required_bytes=1000,available_bytes=100))
  monkeypatch.setattr(cli.app,'run',fail)
  with pytest.raises(SystemExit) as error:cli.run_cli()
  assert error.value.code==75
  diagnostic=json.loads(capsys.readouterr().err)
  assert diagnostic['error']=='INSUFFICIENT_RESOURCES'
  assert diagnostic['required_bytes']==1000


def test_native_live_memory_fallback(monkeypatch):
  from alphafold.model import macos_coreml_resources as resources
  def fail():
    raise RuntimeError('host_statistics64')
  psutil = ModuleType('psutil')
  psutil.virtual_memory = fail
  monkeypatch.setitem(sys.modules, 'psutil', psutil)
  monkeypatch.setattr(resources.platform,'system',lambda:'Darwin')
  def run(argv,**kw):
    return SimpleNamespace(stdout=('Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: 10.\nPages inactive: 20.\n'
        if argv[0]=='/usr/bin/vm_stat' else '1048576\n'),stderr='')
  monkeypatch.setattr(resources.subprocess,'run',run)
  mem=resources.live_memory()
  assert mem['available']==30*16384 and mem['total']==1048576
  assert mem['source']=='vm_stat+hw.memsize'
  monkeypatch.setattr(resources.subprocess,'run',lambda *a,**kw:(_ for _ in ()).throw(OSError('unavailable')))
  with pytest.raises(resources.CoreMLResourceError):resources.live_memory()


def test_live_memory_missing_psutil_falls_back_to_macos_native(monkeypatch):
  import builtins
  from alphafold.model import macos_coreml_resources as resources
  if sys.platform != 'darwin':
    pytest.skip('macOS native vm_stat+hw.memsize fallback requires Darwin')
  real_import=builtins.__import__
  def fake_import(name,*args,**kwargs):
    if name=='psutil':
      raise ModuleNotFoundError("No module named 'psutil'")
    return real_import(name,*args,**kwargs)
  monkeypatch.setattr(builtins,'__import__',fake_import)
  monkeypatch.delitem(sys.modules,'psutil',raising=False)
  info=resources.live_memory()
  assert info['source']=='vm_stat+hw.memsize'
  assert 0 <= info['available'] <= info['total'] and info['total'] > 0
  assert 'ModuleNotFoundError' in info['psutil_error']


def test_native_error_does_not_alias_any_input_and_replays_original_entry():
  rt=fixture_runtime(False)
  m,mask,z,pm=inputs(17)
  snapshots=[v.copy() for v in (m,mask,z,pm)]
  class Broken:
    def predict(self,feed):
      for value in feed.values():value[:]=123
      raise RuntimeError('drained mid-stack error')
  stack=SurgicalMainStack(rt,{}, {},layers=1,native_runner=Broken())
  got=stack('main',m,mask,z,pm)
  for a,b in zip((m,mask,z,pm),snapshots):np.testing.assert_array_equal(a,b)
  np.testing.assert_array_equal(got[0],m+1)
  assert stack.disabled and stack.fallbacks


@pytest.mark.parametrize('n,k',[(17,3),(37,5),(65,3),(129,3)])
def test_generalized_full_stages_against_haiku(n,k):
  """Real Haiku operators on synthetic tensors, CPU fp32 mathematical oracle."""
  import coremltools as ct
  from alphafold.model.macos_coreml_resident_test import oracle_layers
  from alphafold.model.macos_coreml_heterogeneous import build_stage
  rng=np.random.default_rng(n)
  m=rng.normal(size=(k,n,16)).astype(np.float32)
  z=rng.normal(size=(n,n,8)).astype(np.float32)
  mask=np.ones((k,n),np.float32);mask[-1,::3]=0
  pm=np.tril(np.ones((n,n),np.float32))
  mf,pf,layers=oracle_layers(m,mask,z,pm,count=1)
  pa,mw,pw=layers[0];mw=dict(mw);mw['op_ow']=mw.pop('op_o_w');mw['op_ob']=mw.pop('op_o_b')
  _,_,om,oz=mf.apply(pa,m,mask,z)
  oz=pf.apply(pa,oz,pm)[-1]
  rt=fixture_runtime(False)
  rt._msa_opm_weights={('main',0):mw};rt._pair_weights={('main',0):pw}
  models={};names={}
  for stage in SurgicalMainStack.stages:
    graph=build_stage(k,n,(mw,pw),stage,runtime_weights=True,
        precision=ct.precision.FLOAT32,compute_units=ct.ComputeUnit.CPU_ONLY)
    names[stage]={v.name for v in graph.get_spec().description.input}
    models[stage]=ct.models.MLModel(graph.get_spec(),weights_dir=graph.weights_dir,
                                  compute_units=ct.ComputeUnit.CPU_ONLY)
  stack=SurgicalMainStack(rt,models,names,layers=1)
  stack.compact_shape=m.shape
  got=stack('main',m,mask,z,pm)
  assert not stack.fallbacks
  for actual,want in zip(got,(om,oz)):
    np.testing.assert_allclose(actual,want,rtol=1e-3,atol=1e-3)
