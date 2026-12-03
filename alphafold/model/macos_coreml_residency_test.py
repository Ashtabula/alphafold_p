"""Model lifetime, real callback replay, and raw Extra guard regressions."""
from pathlib import Path
import sys

import numpy as np
import pytest

from alphafold.model import msa_compaction
from alphafold.model.macos_coreml_surgical import SurgicalMainStack


@pytest.mark.parametrize(('case', 'reason', 'rows'), [
    ('dense', 'no_saving', None),
    ('partial', 'no_saving', None),
    ('empty', 'all_masked_uniform', [0]),
    ('compact', 'uniform_padding', [0, 1, 2, 4]),
    ('nonuniform', 'nonuniform_padding', None),
    ('empty_column', 'mixed_empty_column', None),
    ('nonbinary', 'nonbinary_mask', None),
    ('nonfinite', 'nonfinite_activation', None),
    ('overflow', 'nonfinite_activation', None),
])
def test_raw_extra_plan(case, reason, rows):
  msa = np.zeros((6, 7), np.int32)
  has_deletion = np.zeros((6, 7), np.float32)
  deletion = has_deletion.copy()
  mask = np.ones_like(has_deletion)
  weights = np.ones((25, 8), np.float32)
  bias = np.zeros(8, np.float32)
  if case == 'partial':
    mask[::2, 0] = 0
  elif case == 'empty':
    mask.fill(0)
  elif case != 'dense':
    mask[1::2] = 0
  if case == 'nonuniform':
    msa[-1, 0] = 1
  elif case == 'empty_column':
    mask[:, 0] = 0
  elif case == 'nonbinary':
    mask[0, 0] = 0.5
  elif case == 'nonfinite':
    deletion[0, 0] = np.inf
  elif case == 'overflow':
    weights[0, 0] = np.finfo(np.float32).max
  keep, observed = msa_compaction.raw_extra_msa_plan(
      msa, has_deletion, deletion, mask, weights, bias)
  assert observed == reason
  if rows is None:
    assert keep is None
  else:
    np.testing.assert_array_equal(keep, rows)


@pytest.mark.parametrize('owned', [True, False])
def test_dense_main_entry_ownership_and_feed_release(owned):
  from types import SimpleNamespace

  msa = np.zeros((5, 7, 8), np.float16)
  pair = np.zeros((7, 7, 4), np.float16)
  mask = np.ones(msa.shape[:2], np.float32)
  pair_mask = np.ones(pair.shape[:2], np.float32)
  feeds = []

  class Native:
    def predict(self, feed):
      assert (feed['msa_act'] is msa) == owned
      assert (feed['pair_act'] is pair) == owned
      assert not np.shares_memory(feed['msa_mask'], mask)
      feeds.append(feed)
      return dict(msa_out=feed['msa_act'] + 1, pair_out=feed['pair_act'] + 2)

  def unexpected(*_):
    pytest.fail('Unexpected GPU replay')

  runtime = SimpleNamespace(_msa_opm_weights={}, _pair_weights={},
                            run_evoformer_block_fused=unexpected)
  stack = SurgicalMainStack(runtime, {}, {}, dtype=np.float16,
                            layers=1, native_runner=Native())
  result = stack('main', msa, mask, pair, pair_mask, owned_entry=owned)
  np.testing.assert_array_equal(result[0], msa + 1)
  np.testing.assert_array_equal(result[1], pair + 2)
  assert feeds == [{}]


@pytest.mark.skipif(sys.platform != 'darwin', reason='Core ML requires macOS')
def test_disk_model_retries_and_reloads_without_recompilation(tmp_path, monkeypatch):
  from alphafold.model import macos_coreml as cm

  builds, loads, history = [], [], []
  root = tmp_path / 'disk_models' / 'gen_1'

  class Package:
    def save(self, path):
      from pathlib import Path
      Path(path).mkdir()

  def build(**options):
    assert options['skip_model_load'] is True
    builds.append(options)
    if len(builds) == 1:
      raise RuntimeError('conversion failed')
    return Package()

  def compile_model(path):
    assert path.endswith('model.mlpackage')
    product = tmp_path / 'compiler.mlmodelc'
    product.mkdir()
    return str(product)

  class Compiled:
    def __init__(self, path, **options):
      loads.append((path, options))

    def predict(self, feed):
      return feed

  monkeypatch.setattr(cm.ct.models.utils, 'compile_model', compile_model)
  monkeypatch.setattr(cm.ct.models, 'CompiledMLModel', Compiled)
  model = cm._DiskBackedCoreMLModel(build, dict(compute_units='gpu'), root, history)
  assert cm.inspect_compute_plan(model, root, 'unused')['status'].startswith('DEFERRED')
  with pytest.raises(RuntimeError, match='conversion failed'):
    model.build()
  assert model.package is None and model.compiled is None
  assert model.predict({'x': 4}) == {'x': 4}
  assert model.evict()
  assert model.model is None
  assert model.predict({'x': 5}) == {'x': 5}
  assert len(builds) == len(loads) == len(list(root.iterdir())) == 2
  assert loads[0] == loads[1]
  assert 'apple_managed_compiled_path' in history[1]


@pytest.mark.skipif(sys.platform != 'darwin', reason='Core ML requires macOS')
def test_disk_backed_compute_plan_uses_real_package_and_compiled_paths(tmp_path):
  import coremltools as ct
  from coremltools.converters.mil import Builder as mb
  from alphafold.model import macos_coreml as cm

  def build(**options):
    @mb.program(input_specs=[mb.TensorSpec(shape=(4, 16))])
    def program(x):
      return mb.relu(x=mb.matmul(x=x, y=np.eye(16, dtype=np.float32)))

    return ct.convert(program, convert_to='mlprogram',
                      minimum_deployment_target=ct.target.macOS15, **options)

  units = ct.ComputeUnit.CPU_AND_GPU
  model = cm._DiskBackedCoreMLModel(build, dict(compute_units=units), tmp_path, [])
  assert cm.inspect_compute_plan(model, tmp_path, 'relu', units) == {
      'status': 'DEFERRED_UNTIL_FALLBACK_USE'}
  model.build()
  plan = cm.inspect_compute_plan(model, tmp_path, 'relu', units)
  assert plan['mlpackage_path'] == model.package
  assert plan['compiled_path'] == model.compiled
  assert Path(model.package).parent == Path(model.compiled).parent
  assert Path(model.package).is_dir() and Path(model.compiled).is_dir()
  assert plan['total_ops'] == len(plan['ops']) == sum(plan['device_op_counts'].values()) > 0
  assert any(op['preferred_device'] != 'Unknown' for op in plan['ops']), plan
  model.package = None
  with pytest.raises(ValueError, match='lacks package provenance'):
    cm.inspect_compute_plan(model, tmp_path, 'relu', units)


@pytest.mark.skipif(sys.platform != 'darwin', reason='Core ML requires macOS')
@pytest.mark.parametrize('with_extra', [False, True], ids=['main-parity', 'main-and-extra'])
def test_tracked_main_callback_reload_and_real_gpu_replay(tmp_path, monkeypatch, with_extra):
  import coremltools as ct
  import haiku as hk
  import jax
  from alphafold.model import config, macos_coreml as cm, modules
  from alphafold.model.macos_coreml_stack_builder import native_main_available

  native = native_main_available(ct)
  cfg = config.model_config('model_3_ptm').model
  evo = cfg.embeddings_and_evoformer
  evo.recycle_pos = evo.recycle_features = False
  evo.max_relative_feature = 0
  evo.evoformer_num_block = 2
  evo.extra_msa_stack_num_block = 1
  cfg.global_config.zero_init = False
  rows, residues, extra_rows = 5, 7, 5 if with_extra else 3
  rng = np.random.default_rng(226)
  batch = {
      'target_feat': rng.normal(0, 0.12, (residues, 22)).astype(np.float32),
      'msa_feat': rng.normal(0, 0.12, (rows, residues, 49)).astype(np.float32),
      'seq_mask': np.ones(residues, np.float32),
      'msa_mask': np.ones((rows, residues), np.float32),
      'extra_msa': np.zeros((extra_rows, residues), np.int32),
      'extra_has_deletion': np.zeros((extra_rows, residues), np.float32),
      'extra_deletion_value': np.zeros((extra_rows, residues), np.float32),
      'extra_msa_mask': np.ones((extra_rows, residues), np.float32),
  }
  if with_extra:
    batch['extra_msa_mask'][2:] = 0
    batch['extra_msa'][1, 0] = 1
  prefix = 'fixture'
  main_path = f'{prefix}/evoformer_iteration'
  extra_path = f'{prefix}/extra_msa_stack'

  def model(batch):
    return modules.EmbeddingsAndEvoformer(
        evo, cfg.global_config, name=hk.experimental.force_name(prefix))(batch, False)

  net = hk.transform(model)
  seed = jax.random.PRNGKey(42)
  params = jax.jit(net.init)(seed, batch)
  reference = None if with_extra else jax.device_get(jax.jit(net.apply)(params, seed, batch))

  subgraphs = ('extra_msa_block_fused', 'evoformer_block_fused') if with_extra else ('evoformer_block_fused',)
  runtime = cm.CoreMLHybridRuntime(
      enabled_subgraphs=subgraphs, work_dir=tmp_path,
      experimental_ane_main_stack=True, experimental_native_main=native)
  prepare = dict(num_res=residues, num_seq=rows, evoformer_prefix=main_path,
                 num_evoformer_blocks=2, num_extra_seq=extra_rows if with_extra else 0, extra_msa_prefix=extra_path,
                 compact_extra_msa=True)
  try:
    if with_extra:
      inspect = cm.inspect_compute_plan

      def fail_extra_plan(model, root, name, units):
        if name.startswith('hybrid_extra_pair_'):
          raise RuntimeError('injected Extra compute-plan failure')
        return inspect(model, root, name, units)

      with monkeypatch.context() as patch:
        patch.setattr(cm, 'inspect_compute_plan', fail_extra_plan)
        failed = runtime.prepare(params, **prepare)
      assert 'injected Extra compute-plan failure' in str(failed['failed_subgraphs'])
      assert runtime._preparation_key is None
      assert runtime.preparation_generation == 1
      assert not runtime.has_fused_extra_msa_block(extra_path)

    generation = 2 if with_extra else 1
    stats = runtime.prepare(params, **prepare)
    assert not stats['failed_subgraphs']
    assert stats['compact_extra_msa'] is with_extra
    assert runtime.preparation_generation == generation
    key = runtime._preparation_key
    assert key is not None
    assert runtime.surgical_main_stack is not None
    models = runtime._fused_msa_opm_model, runtime._fused_pair_model
    assert all(isinstance(model, cm._DiskBackedCoreMLModel) and model.compiled is None
               for model in models)
    assert runtime.has_fused_evoformer_block(main_path)
    assert runtime.has_fused_pair_stack(main_path)
    if with_extra:
      assert {name for name, plan in runtime.compute_plans.items() if plan.get('total_ops', 0)} >= {
          'extra_msa_row_attn_fused', 'extra_msa_trans_lr_fused', 'extra_msa_pair_stack_fused'}
      assert runtime.has_fused_extra_msa_block(extra_path)
    else:
      assert all(plan['status'] == 'DEFERRED_UNTIL_FALLBACK_USE'
                 for plan in runtime.compute_plans.values())
    cache = runtime.surgical_main_stack
    assert runtime.prepare(params, **prepare) is stats
    assert runtime.preparation_generation == generation and runtime._preparation_key == key
    assert runtime.surgical_main_stack is cache
    with cm.active_coreml_runtime(runtime):
      def apply(values):
        return net.apply(params, seed, values)

      execute = jax.jit(apply)
      first = jax.device_get(execute(batch))
      assert all(np.isfinite(value).all() for value in first.values())
      if reference is not None:
        for name in first:
          np.testing.assert_allclose(first[name], reference[name], rtol=0.02, atol=0.03)
      for _ in range(3):
        repeated = jax.device_get(execute(batch))
        for name in first:
          np.testing.assert_array_equal(repeated[name], first[name])
      report = cache.report()
      assert report['calls'] == 4 and report['executed_layers'] == 8
      assert report['native_loop'] == native and not report['fallbacks']
      if with_extra:
        assert runtime.call_counts[f'{extra_path}/fused_extra_block'] == 4
        assert runtime.stage_timings['extra_block_total_s'] > 0
      assert all(model.compiled is None for model in models)
      if native:
        assert not cache.entries and len(report['native_timings']) == 4
        retired = report['retired_specializations']
        assert [entry['report']['preparation']['cache_reused'] for entry in retired] == [
            False, True, True, True]
        cache.close()
        assert len(cache.retired) == 4

      replay = []
      resolve = cache.resolver

      class Broken:
        def predict(self, feed):
          raise RuntimeError('injected Main stage failure')

      def inject(shape, identity):
        stack = resolve(shape, identity)
        original = stack.original

        def measure(path, index, msa, mask, pair, pair_mask):
          assert msa.dtype == pair.dtype == np.float32
          replay.append((index, msa.copy(), pair.copy()))
          return original(path, index, msa, mask, pair, pair_mask)

        stack.original = measure
        if native:
          stack.native_runner = Broken()
        else:
          stack.models['opm_pair'] = Broken()
        return stack

      cache.close()
      cache.resolver = inject
      result = jax.device_get(execute(batch))
      assert all(np.isfinite(value).all() for value in result.values())
      assert [index for index, _, _ in replay] == [0, 1]
      assert all(model.compiled is not None and model.model is not None for model in models)
      assert len(cache.fallbacks) == 1
      assert 'injected Main stage failure' in str(cache.fallbacks[0])
      assert np.any(replay[0][1] != replay[0][1].astype(np.float16))
      if reference is not None:
        for name in result:
          np.testing.assert_allclose(result[name], reference[name], rtol=0.02, atol=0.03)

    # Re-preparing the same shapes with a changed supported option creates
    # a fresh generation and drops the previous loaded fallback models.
    runtime.prepare(params, **dict(prepare, expected_main_seq=rows))
    assert runtime.preparation_generation == generation + 1
    assert all(model.model is None for model in models)
    assert runtime._fused_pair_model.root.name == f'gen_{generation + 1}'
  finally:
    runtime.close()
