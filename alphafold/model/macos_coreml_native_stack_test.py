"""Opt-in native handoff: unchanged default interfaces and atomic full fallback."""
import inspect
import numpy as np
import pytest
from alphafold.model.macos_coreml_surgical import SurgicalMainStack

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
  assert stack.disabled and len(stack.fallbacks)==1 and not rt.compact_main_msa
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
