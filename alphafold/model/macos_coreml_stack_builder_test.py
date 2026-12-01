"""Default preservation, opt-in plumbing and on-demand native model contracts."""
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
import sys

import numpy as np
import pytest

if sys.platform != 'darwin':
  pytest.skip('Core ML runtime integration requires macOS', allow_module_level=True)

from alphafold.model import config, model
from alphafold.model import macos_coreml as cm
from alphafold.model import macos_coreml_stack_builder as builder


def test_runmodel_default_and_required_flags(tmp_path):
  cfg = config.model_config('model_3_ptm')
  runner = model.RunModel(cfg, use_coreml=True, coreml_work_dir=str(tmp_path))
  assert not runner._coreml_runtime.experimental_ane_main_stack
  assert not runner._coreml_runtime.experimental_native_main
  assert runner._coreml_runtime.surgical_main_stack is None
  for use, compact in [(False, False), (False, True)]:
    with pytest.raises(ValueError, match='requires'):
      model.RunModel(cfg, use_coreml=use, coreml_compact_main_msa=compact,
                     coreml_experimental_ane_main_stack=True)
  runner = model.RunModel(cfg, use_coreml=True, coreml_compact_main_msa=True,
      coreml_experimental_ane_main_stack=True, coreml_work_dir=str(tmp_path))
  assert runner._coreml_runtime.experimental_ane_main_stack
  runner=model.RunModel(cfg,use_coreml=True,coreml_compact_main_msa=False,
      coreml_experimental_ane_main_stack=True,coreml_work_dir=str(tmp_path))
  assert not runner._coreml_runtime.compact_main_msa


@pytest.mark.parametrize('half', [False, True])
@pytest.mark.parametrize('query_failure', [False, True])
def test_three_dynamic_models_built_from_runtime_weights(tmp_path, monkeypatch, half, query_failure):
  import coremltools as ct
  from alphafold.model import macos_coreml_heterogeneous as h
  from alphafold.model import macos_coreml_shapes as shapes
  from alphafold.model import macos_coreml_resources as resources
  def memory():
    if query_failure: raise RuntimeError('query unavailable')
    return dict(total=100,available=1)
  monkeypatch.setattr(resources,'live_memory',memory)
  monkeypatch.setattr(builder, 'native_fp16_available', lambda ct: half)
  runtime = SimpleNamespace(work_dir=tmp_path, compile_stats={},
      compute_precision=ct.precision.FLOAT16,
      _msa_opm_weights={('main', i): {'mt_w': np.ones((1,)),
          'mr_qn_s':np.ones((1,1,16)), 'mr_fn_s':np.ones((1,1,8)),
          'mr_fb_w':np.ones((8,8)), 'op_lp_w':np.ones((16,4))} for i in range(2)},
      _pair_weights={('main', i): {'tas_fb_w':np.ones((8,4)), 'tae_fb_w':np.ones((8,4))} for i in range(2)},
      run_evoformer_block_fused=lambda *a: None)
  calls = []
  class Graph:
    def save(self, path): calls.append(('save', path))
    def get_spec(self):
      return SimpleNamespace(description=SimpleNamespace(input=[SimpleNamespace(name='mt_w')]))
  def build(n, r, weights, stage, **kw):
    calls.append((stage, n, r, weights, kw))
    return Graph()
  monkeypatch.setattr(h, 'build_stage', build)
  def compile_model(path,destination_path):
    directory=Path(destination_path);directory.mkdir();(directory/'model.bin').write_bytes(b'test compiled model')
    return destination_path
  monkeypatch.setattr(ct.models.utils, 'compile_model', compile_model)
  monkeypatch.setattr(ct.models, 'CompiledMLModel', lambda path, compute_units: (path, compute_units))
  from coremltools.models.compute_plan import MLComputePlan
  monkeypatch.setattr(MLComputePlan, 'load_from_path', lambda *a, **kw: SimpleNamespace(
      model_structure=SimpleNamespace(program=SimpleNamespace(functions={'main': SimpleNamespace(
          block=SimpleNamespace(operations=[]))}))))
  cache = builder.build_stack(runtime)
  shape=(5,17,16,8,2)
  stack=cache.resolver(shape,cache.identity(shape))
  graphs = [c for c in calls if c[0] != 'save']
  assert [c[0] for c in graphs] == ['row_col', 'msa', 'opm_pair']
  for stage, n, r, weights, kw in graphs:
    assert (n, r) == (5,17)
    assert weights[0] is runtime._msa_opm_weights[('main', 0)]
    assert kw['runtime_weights']
    assert kw['io_dtype'] == kw['weight_dtype'] == (np.float16 if half else np.float32)
    assert kw['compute_units'] == (ct.ComputeUnit.CPU_AND_NE if stage == 'msa' else ct.ComputeUnit.CPU_AND_GPU)
  assert len(stack.weights) == 2
  assert all(Path(c[1]).is_relative_to(tmp_path) for c in calls if c[0] == 'save')
  calls.clear()
  reused=cache.resolver(shape,cache.identity(shape))
  assert not calls and reused.preparation['cache_reused']
  # Corrupt output must never be silently reused as a valid compiled graph.
  record=reused.preparation['models'][0]
  next(Path(record['compiled_path']).iterdir()).write_bytes(b'corrupt')
  with pytest.raises(ValueError,match='content mismatch'):
    cache.resolver(shape,cache.identity(shape))
  runtime.main_stack_disk_entries=1
  changed=(6,19,16,8,2)
  with pytest.raises(RuntimeError,match='SPECIALIZATION_CACHE_CAPACITY'):
    cache.resolver(changed,cache.identity(changed))


def test_bridge_missing_and_mismatched_hash(tmp_path, monkeypatch):
  import coremltools as ct
  monkeypatch.setenv('ALPHAFOLD_BRIDGE_BUILD_ROOT', str(tmp_path))
  monkeypatch.setattr(ct, '__file__', str(tmp_path/'stock/coremltools/__init__.py'))
  assert not builder.native_fp16_available(ct)
  binary = tmp_path/'parity-c5-fp16-bridge/site/coremltools/libcoremlpython.so'
  binary.parent.mkdir(parents=True)
  binary.write_bytes(b'invalid bridge')
  monkeypatch.setattr(ct, '__file__', str(binary.parent/'__init__.py'))
  assert not builder.native_fp16_available(ct)


def test_reused_bridge_receipt_integrity(tmp_path):
  import json
  import os
  config_path = Path(os.environ.get('ALPHAFOLD_DIRECT_CONFIG',
      Path(__file__).resolve().parents[2]/'direct_run.json')).expanduser().resolve()
  if config_path.is_file():
    config=json.loads(config_path.read_text())
    assert builder._native_main_bridge_hash(config['dependency_build'])==builder.CLEANROOM_BINARY_SHA256
  receipt=tmp_path/'cleanroom/bridge/activation-gate.json'
  receipt.parent.mkdir(parents=True)
  receipt.write_text('{"status":"PASS","gates":{"ok":true}}')
  with pytest.raises(ValueError,match='receipt SHA256 mismatch'):
    builder._native_main_bridge_hash(tmp_path)


@pytest.mark.parametrize('templates,shape,error', [(True,238,False),(False,239,True),(False,238,True)])
def test_runtime_template_shape_and_build_error_fallback(tmp_path, monkeypatch, templates, shape, error):
  rt = cm.CoreMLHybridRuntime(enabled_subgraphs=(), compact_main_msa=True,
      experimental_ane_main_stack=True, work_dir=tmp_path)
  with mock.patch.object(builder, 'build_stack', side_effect=RuntimeError('native error')) as build:
    rt.prepare({}, num_res=shape, num_seq=512, num_evoformer_blocks=48,
               templates_enabled=templates)
    assert build.call_count == int(error)
  assert rt.surgical_main_stack is None
  assert not rt.compact_main_msa
  if error:
    assert rt.fallback_counts['experimental_main_stack_prepare'] == 1
    assert 'native error' in rt.compile_stats['experimental_main_stack_error']


def test_cli_flags_default_off():
  import run_alphafold
  assert run_alphafold.FLAGS['coreml_experimental_ane_main_stack'].default is False
  assert run_alphafold.FLAGS['coreml_experimental_fp16_bridge'].default is False
  assert run_alphafold.FLAGS['coreml_experimental_native_main'].default is False


def test_architecture_boundary_does_not_become_a_shape_whitelist(tmp_path):
  cfg=config.model_config('model_3_ptm')
  cfg.model.global_config.multimer_mode=True
  with pytest.raises(ValueError,match='monomer architecture'):
    model.RunModel(cfg,use_coreml=True,coreml_experimental_ane_main_stack=True)
  # Ordinary multimer path remains available; it never claims experimental ANE.
  ordinary=model.RunModel(cfg,use_coreml=True)
  assert ordinary._coreml_runtime is None
  rt=cm.CoreMLHybridRuntime(enabled_subgraphs=(),experimental_ane_main_stack=True,work_dir=tmp_path)
  rt.main_stack_architecture_unsupported='outer_product_mean.first'
  result=rt.prepare({},num_res=17,num_seq=7,num_evoformer_blocks=2)
  assert result['experimental_main_stack_unavailable']=='unsupported_templates_or_architecture'
  assert rt.surgical_main_stack is None


@pytest.mark.parametrize('experimental',[False,True])
def test_main_estimate_rejects_ane_before_compile_preserves_ordinary_gpu(tmp_path,monkeypatch,experimental):
  from alphafold.model import macos_coreml_shapes as shapes
  prefix='alphafold/alphafold_iteration/evoformer/evoformer_iteration'
  arrays={}
  for module in ('msa_row_attention_with_pair_bias','msa_column_attention',
                 'triangle_attention_starting_node','triangle_attention_ending_node'):
    arrays[prefix+'/'+module+'/attention']={'query_w':np.ones((1,16,8,2),np.float32)}
  arrays[prefix+'/pair_transition/input_layer_norm']={'scale':np.ones((1,8),np.float32)}
  arrays[prefix+'/outer_product_mean']={'output_w':np.ones((1,4,4,8),np.float32)}
  monkeypatch.setattr(shapes,'admit',lambda estimate:dict(estimate,admitted=False,
      required_bytes=estimate['estimated_bytes'],available_bytes=1))
  rt=cm.CoreMLHybridRuntime(enabled_subgraphs=(),experimental_ane_main_stack=experimental,work_dir=tmp_path)
  with mock.patch.object(builder,'build_stack') as build:
    rt.prepare(arrays,num_res=17,num_seq=7,num_evoformer_blocks=1)
    assert build.call_count == int(experimental)


@pytest.mark.parametrize('enabled', [False, True])
def test_cli_flag_reaches_runmodel(tmp_path, enabled):
  import run_alphafold as cli
  from absl.testing import flagsaver
  with flagsaver.flagsaver(
      fasta_paths=[str(tmp_path/'gfp.fasta')], data_dir=str(tmp_path),
      output_dir=str(tmp_path/'out'), use_precomputed_msas=True, use_templates=False,
      model_preset='monomer_ptm', models_to_run=['model_3_ptm'],
      use_coreml=True, coreml_compact_main_msa=True,
      coreml_experimental_ane_main_stack=enabled, use_gpu_relax=False,
      coreml_experimental_native_main=enabled,
      sequential_model_loading=False, random_seed=42):
    cli.FLAGS.mark_as_parsed()
    with mock.patch.object(cli.data, 'get_model_haiku_params', return_value={}), \
         mock.patch.object(cli.model, 'RunModel') as runmodel, \
         mock.patch.object(cli.pipeline, 'DataPipeline'), \
         mock.patch.object(cli, 'predict_structure'):
      cli.main(['run_alphafold.py'])
    assert runmodel.call_args.kwargs['coreml_experimental_ane_main_stack'] is enabled
    assert runmodel.call_args.kwargs['coreml_experimental_native_main'] is enabled
    assert runmodel.call_args.kwargs['coreml_compact_main_msa'] is True
    assert not runmodel.call_args.args[0].model.embeddings_and_evoformer.template.enabled
