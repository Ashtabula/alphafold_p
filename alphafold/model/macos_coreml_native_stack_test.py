"""Opt-in native handoff: unchanged default interfaces and atomic full fallback."""
import inspect
import numpy as np
import pytest
from alphafold.model.macos_coreml_surgical import SurgicalMainStack

def test_folded_weight_staging_preserves_original_float32():
  from alphafold.model.macos_coreml_stack_builder import folded_weights
  rng=np.random.default_rng(42)
  raw={k:rng.normal(size=shape).astype(np.float32) for k,shape in (
      ('mt_t1_w',(4,8)),('mt_t1_b',(8,)),('mt_ln_s',(4,)),('mt_ln_b',(4,)))}
  saved={k:v.copy() for k,v in raw.items()}
  folded=folded_weights(raw,{})
  x=rng.normal(size=(5,4)).astype(np.float32)
  np.testing.assert_allclose(x@folded['mt_t1_w']+folded['mt_t1_b'],
      (x*raw['mt_ln_s']+raw['mt_ln_b'])@raw['mt_t1_w']+raw['mt_t1_b'],rtol=2e-6,atol=2e-6)
  for k in raw:np.testing.assert_array_equal(raw[k],saved[k])
  assert folded['mt_t1_w'].dtype==folded['mt_t1_b'].dtype==np.float32

def test_rank1_bridge_missing_and_hash_rejection(tmp_path,monkeypatch):
  from types import SimpleNamespace
  from alphafold.model import macos_coreml_stack_builder as b
  monkeypatch.setenv('ALPHAFOLD_BRIDGE_BUILD_ROOT',str(tmp_path))
  ct=SimpleNamespace(__file__=str(tmp_path/'native-main/site/coremltools/__init__.py'))
  assert not b.native_main_available(ct)
  binary=tmp_path/'native-main/site/coremltools/libcoremlpython.so'
  binary.parent.mkdir(parents=True);binary.write_bytes(b'not the verified binary')
  with pytest.raises(ValueError,match='SHA256 mismatch'):b.native_main_available(ct)

def test_native_builder_wires_rank1_and_missing_bridge_fp32(tmp_path,monkeypatch):
  import coremltools as ct
  from types import SimpleNamespace
  from alphafold.model import macos_coreml_stack_builder as b,macos_coreml_heterogeneous as h
  from alphafold.model import macos_coreml_shapes as shapes
  original_admit=shapes.admit
  monkeypatch.setattr(shapes,'admit',lambda estimate:original_admit(
      estimate,memory=dict(total=16*1024**3,available=8*1024**3)))
  from coremltools.models.compute_plan import MLComputePlan
  import coremltools.libcoremlpython as lib
  raw={k:np.ones(shape,np.float32) for k,shape in (
      ('mt_t1_w',(2,4)),('mt_t1_b',(4,)),('mt_ln_s',(2,)),('mt_ln_b',(2,)),
      ('mr_qn_s',(1,1,2)),('mr_fn_s',(1,1,2)),('mr_fb_w',(2,1)),('op_lp_w',(2,1)))}
  runtime=SimpleNamespace(experimental_native_main=True,work_dir=tmp_path,compile_stats={},
      compute_precision=ct.precision.FLOAT16,_msa_opm_weights={('main',i):raw for i in range(48)},
      _pair_weights={('main',i):{'tas_fb_w':np.ones((2,1)), 'tae_fb_w':np.ones((2,1))} for i in range(48)},run_evoformer_block_fused=lambda *a:None)
  calls=[]
  class Graph:
    def save(self,path):pass
    def get_compiled_model_path(self):raise RuntimeError('Graph was not loaded or compiled')
    def get_spec(self):return SimpleNamespace(description=SimpleNamespace(input=[SimpleNamespace(name='mt_t1_w'),SimpleNamespace(name='mt_t1_b')]))
  monkeypatch.setattr(h,'build_stage',lambda *a,**kw:(calls.append(kw) or Graph()))
  def compile_model(path,destination_path):
    from pathlib import Path
    directory=Path(destination_path);directory.mkdir();(directory/'model.bin').write_bytes(b'compiled fixture')
    return destination_path
  monkeypatch.setattr(ct.models.utils,'compile_model',compile_model)
  monkeypatch.setattr(ct.models,'CompiledMLModel',lambda *a,**kw:object())
  ops=[SimpleNamespace(operator_name='matmul') for _ in range(7)]
  plan=SimpleNamespace(model_structure=SimpleNamespace(program=SimpleNamespace(functions={'main':SimpleNamespace(block=SimpleNamespace(operations=ops))})),
      get_compute_device_usage_for_mlprogram_operation=lambda op:SimpleNamespace(preferred_compute_device=type('MLNeuralEngineComputeDevice',(),{})()))
  monkeypatch.setattr(MLComputePlan,'load_from_path',lambda *a,**kw:plan)
  monkeypatch.setattr(b,'native_main_available',lambda ct:False)
  with pytest.raises(ValueError,match='bridge unavailable'):b.build_stack(runtime)
  calls.clear();monkeypatch.setattr(b,'native_main_available',lambda ct:True)
  binary=tmp_path/'libcoremlpython.so';binary.write_bytes(b'test identity mocked separately')
  monkeypatch.setattr(ct,'__file__',str(tmp_path/'__init__.py'))
  native=[]
  monkeypatch.setattr(lib,'_NativeMainStack',lambda *a:(native.append(a) or object()),raising=False)
  cache=b.build_stack(runtime)
  shape=(5,17,2,2,48)
  stack=cache.resolver(shape,cache.identity(shape))
  assert stack.native_runner is not None and stack.native_parameter_path=='main'
  assert native[0][2:]==(False,True,False,True)
  assert len(native[0][1])==48
  np.testing.assert_array_equal(native[0][1][0][1]['mt_t1_b'],np.full(4,3,np.float16))
  assert all(c['strip_unused_inputs'] for c in calls)
  assert [c['msa_lowering'] for c in calls]==['manual','folded','manual']

@pytest.mark.parametrize('failure',['raise','shape','dtype'])
def test_native_failure_restarts_full_stack_from_original_entry(monkeypatch,failure):
  from alphafold.model import msa_compaction
  m=np.arange(6*3*2,dtype=np.float32).reshape(6,3,2)
  z=np.arange(3*3*2,dtype=np.float32).reshape(3,3,2)
  mask=np.ones((6,3),np.float32);pm=np.ones((3,3),np.float32)
  monkeypatch.setattr(msa_compaction,'main_msa_plan',lambda m,mask:((np.array([0,1,2]),np.array([0,1,2,2,2,2])),None))
  class Runtime:
    compact_main_msa=True
    _msa_opm_weights={('main',i):{} for i in range(2)};_pair_weights=_msa_opm_weights
    def __init__(self):self.seen=[]
    def run_evoformer_block_fused(self,path,i,a,mask,b,pm):
      self.seen.append((i,a.copy(),b.copy(),self.compact_main_msa))
      return a+1,b+2
  class Native:
    def predict(self,feed):
      feed['pair_act'][:]=-999
      if failure=='raise':raise RuntimeError('injected after stage 2')
      return dict(msa_out=np.zeros((1,3,2) if failure=='shape' else (3,3,2),dtype=np.float16 if failure=='dtype' else np.float32),pair_out=feed['pair_act'])
  rt=Runtime();stack=SurgicalMainStack(rt,{}, {},layers=2,native_runner=Native());stack.compact_shape=(3,3,2)
  before=m.copy(),z.copy();a,b=stack('main',m,mask,z,pm)
  np.testing.assert_array_equal(a,m+2);np.testing.assert_array_equal(b,z+4)
  np.testing.assert_array_equal(rt.seen[0][1],m);np.testing.assert_array_equal(rt.seen[0][2],z)
  np.testing.assert_array_equal(m,before[0]);np.testing.assert_array_equal(z,before[1])
  assert all(not v[3] for v in rt.seen)
  assert stack.disabled and len(stack.fallbacks)==1 and rt.compact_main_msa
  assert inspect.signature(SurgicalMainStack).parameters['native_runner'].default is None

@pytest.mark.parametrize('stage',['msa','row_col','opm_pair'])
def test_stripped_inputs_preserve_default_contract(stage):
  from alphafold.model.macos_coreml_resident_test import oracle_layers
  from alphafold.model.macos_coreml_heterogeneous import build_stage
  import coremltools as ct
  m=np.ones((5,4,16),np.float32);z=np.ones((4,4,8),np.float32)
  _,_,layers=oracle_layers(m,np.ones((5,4),np.float32),z,np.ones((4,4),np.float32),count=1)
  _,mw,pw=layers[0];mw=dict(mw);mw['op_ow']=mw.pop('op_o_w');mw['op_ob']=mw.pop('op_o_b')
  names=lambda model:{v.name for v in model.get_spec().description.input}
  default=names(build_stage(5,4,(mw,pw),stage,runtime_weights=True,compute_units=ct.ComputeUnit.CPU_ONLY))
  stripped=names(build_stage(5,4,(mw,pw),stage,runtime_weights=True,strip_unused_inputs=True,compute_units=ct.ComputeUnit.CPU_ONLY))
  dead={'msa_mask','pair_act','pair_mask'} if stage=='msa' else {'pair_mask'} if stage=='row_col' else set()
  assert stripped==default-dead
  assert {'msa_act','msa_mask','pair_act','pair_mask'}<=default
  if stage=='msa':assert stripped=={'msa_act'}|{k for k in mw if k.startswith('mt_')}

def test_completed_native_measurement_lifetime_and_failure_contract():
  """Actual extension evidence, distinct from the Python fallback unit tests."""
  import json
  import os
  from pathlib import Path
  path=Path(os.environ['LOOP_BUILD_ROOT'])/'native-main-manual-ne/report.json'
  if not path.exists() and path.parent.parent.name.startswith('validation-'):
    path=path.parent.parent.parent/'native-main-manual-ne/report.json'
  if not path.exists():pytest.skip('Authentic native experiment evidence is task-local')
  r=json.loads(path.read_text())
  assert r['status']=='OBSERVED_NOT_ACCEPTED'
  assert len(r['samples'])==6 and len(r['warm_s']['samples'])==5
  assert all(r[k] for k in ('lifetime_nonaliasing','input_unchanged','injected_error_raised','injection_preserves_entry','post_error_recovery','rss_within_16gib'))
  assert r['python_fallbacks']==0 and r['ANECCompile_FAILED_count']==0
  assert r['parity']['msa_out']['rel_l2_err']<=0.000416
  assert r['parity']['pair_out']['rel_l2_err']<=0.000537
