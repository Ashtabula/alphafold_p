"""Regression tests for guarded Extra MSA compaction."""

from types import SimpleNamespace

import numpy as np
import pytest

from alphafold.model import msa_compaction


def test_padding_keeps_active_rows_and_one_identical_exemplar():
  msa = np.zeros((5, 3, 2), np.float32)
  mask = np.array([[1, 1, 0], [0, 0, 0], [0, 1, 1], [0, 0, 0], [0, 0, 0]],
                  np.float32)
  assert msa_compaction.extra_msa_padding_possible(mask[None])
  keep, reason = msa_compaction.extra_msa_plan(msa, mask)
  assert reason == 'uniform_padding'
  np.testing.assert_array_equal(keep, [0, 1, 2])
  np.testing.assert_array_equal(mask.T @ mask, mask[keep].T @ mask[keep])
  keep, reason = msa_compaction.extra_msa_plan(msa, np.zeros_like(mask))
  assert reason == 'all_masked_uniform'
  np.testing.assert_array_equal(keep, [0])
  assert not msa_compaction.extra_msa_padding_possible(np.ones_like(mask))
  assert not msa_compaction.extra_msa_padding_possible(np.stack((mask, np.ones_like(mask))))


def test_compaction_plans_accept_jax_arrays():
  import jax.numpy as jnp

  msa = jnp.zeros((5, 3, 2), dtype=jnp.float32)
  mask = jnp.array([[1, 1, 0], [0, 0, 0], [0, 1, 1], [0, 0, 0], [0, 0, 0]],
                   dtype=jnp.float32)
  extra_kept, reason = msa_compaction.extra_msa_plan(msa, mask)
  assert reason == 'uniform_padding'
  np.testing.assert_array_equal(extra_kept, [0, 1, 2])
  (main_kept, inverse), reason = msa_compaction.main_msa_plan(msa, mask)
  assert reason == 'eligible'
  np.testing.assert_array_equal(main_kept, extra_kept)
  np.testing.assert_array_equal(inverse, [0, 1, 2, 1, 1])


@pytest.mark.parametrize('reason', ['mixed_empty_column', 'nonuniform_padding',
                                   'nonbinary_mask', 'nonfinite_activation'])
def test_unsafe_padding_preserves_full_rows(reason):
  msa = np.zeros((4, 3, 2), np.float32)
  mask = np.ones((4, 3), np.float32)
  mask[2:] = 0
  if reason == 'mixed_empty_column':
    mask[:, -1] = 0
  elif reason == 'nonuniform_padding':
    msa[-1, 0, 0] = 1
  elif reason == 'nonbinary_mask':
    mask[0, 0] = 0.5
  else:
    msa[0, 0, 0] = np.nan
  assert msa_compaction.extra_msa_plan(msa, mask) == (None, reason)


@pytest.mark.parametrize('compact', [True, False])
def test_single_staging_buffer_keeps_caller_inputs_immutable(compact):
  pytest.importorskip('coremltools')
  from alphafold.model.macos_coreml import CoreMLHybridRuntime

  msa = np.zeros((4, 3, 2), np.float32)
  mask = np.ones((4, 3), np.float32)
  if compact:
    mask[1:] = 0
  pair = np.zeros((3, 3, 2), np.float32)
  pair_mask = np.ones((3, 3), np.float32)
  originals = tuple(value.copy() for value in (msa, mask, pair, pair_mask))
  for value in (msa, mask, pair, pair_mask):
    value.setflags(write=False)
  staging = []

  def block(path, index, m, mm, z, zm, *, owned_msa):
    assert path == 'extra' and index == len(staging) and owned_msa
    assert m.flags.writeable and mm.flags.writeable
    assert len(m) == (2 if compact else 4)
    staging.append(m)
    m += 1
    return m, z + 1

  runtime = SimpleNamespace(compaction_counts={}, _add_timing=lambda *_: None,
                            run_extra_msa_block_fused=block)
  output = CoreMLHybridRuntime.run_compact_extra_msa_stack(
      runtime, 'extra', 4, msa, mask, pair, pair_mask)
  assert len(staging) == 4 and all(value is staging[0] for value in staging)
  np.testing.assert_array_equal(output, np.full_like(pair, 4))
  for initial, actual in zip(originals, (msa, mask, pair, pair_mask)):
    np.testing.assert_array_equal(actual, initial)


@pytest.mark.parametrize(('reason', 'active_rows', 'kept'), [
    ('all_masked_uniform', (), [0]),
    ('uniform_padding', (0, 2), [0, 1, 2]),
    ('no_saving', (0, 1, 2, 3), [0, 1, 2, 3]),
])
def test_jitted_extra_stack_callback_stages_writable_host_arrays(reason, active_rows, kept):
  pytest.importorskip('coremltools')
  import jax
  from alphafold.model.macos_coreml import CoreMLHybridRuntime

  msa = np.full((4, 3, 2), 2, dtype=np.float32)
  mask = np.zeros((4, 3), dtype=np.float32)
  msa[list(active_rows)] = 3
  mask[list(active_rows)] = 1
  pair = np.arange(18, dtype=np.float32).reshape(3, 3, 2)
  pair_mask = np.eye(3, dtype=np.float32)
  originals = (msa, mask, pair, pair_mask)
  caller_arrays = tuple(jax.device_put(value.copy()) for value in originals)
  staging = []

  def block(path, index, m, mm, z, zm, *, owned_msa):
    assert path == 'extra' and index == len(staging) and owned_msa
    assert all(isinstance(value, np.ndarray) for value in (m, mm, z, zm))
    assert m.dtype == np.float32 and m.flags.c_contiguous and m.flags.writeable
    np.testing.assert_array_equal(m, msa[kept] + index)
    np.testing.assert_array_equal(mm, mask[kept])
    np.testing.assert_array_equal(zm, pair_mask)
    staging.append(m)
    m += 1
    return m, z + zm[..., None]

  runtime = SimpleNamespace(last_runtime_error=None, compaction_counts={},
                            _add_timing=lambda *_: None, run_extra_msa_block_fused=block)

  def extra_stack_callback(m, mm, z, zm):
    assert all(isinstance(value, jax.Array) for value in (m, mm, z, zm))
    try:
      return CoreMLHybridRuntime.run_compact_extra_msa_stack(runtime, 'extra', 4, m, mm, z, zm)
    except Exception as exc:
      runtime.last_runtime_error = exc
      return np.zeros(z.shape, dtype=z.dtype)

  @jax.jit
  def run(m, mm, z, zm):
    return jax.pure_callback(
        extra_stack_callback, jax.ShapeDtypeStruct(z.shape, z.dtype), m, mm, z, zm)

  output = run(*caller_arrays).block_until_ready()
  assert runtime.last_runtime_error is None
  assert runtime.compaction_counts == {f'extra_msa/{reason}': 1}
  assert len(staging) == 4 and all(value is staging[0] for value in staging)
  assert len(staging[0]) == len(kept)
  np.testing.assert_array_equal(output, pair + 4 * pair_mask[..., None])
  for initial, actual in zip(originals, caller_arrays):
    np.testing.assert_array_equal(actual, initial)


def test_compact_models_are_cached_by_rows_with_exact_opm_contract(monkeypatch):
  pytest.importorskip('coremltools')
  from alphafold.model import macos_coreml

  calls = []

  def column(num_seq):
    calls.append(('column', num_seq))
    return object()

  def opm(s_contract):
    calls.append(('opm', s_contract))
    return object()

  monkeypatch.setattr(macos_coreml, 'build_parameterized_extra_msa_col_global_attn_coreml', column)
  monkeypatch.setattr(macos_coreml, 'build_parameterized_opm_tile_proj_coreml', opm)
  runtime = SimpleNamespace(_extra_opm_s_contract=1024, _extra_shape_options=({}, {}),
                            _extra_shape_models={}, inspect_first_layer_plan=False,
                            _emit_progress=lambda *a, **kw: None, _add_timing=lambda *_: None)
  models = macos_coreml.CoreMLHybridRuntime._extra_models_for_depth
  first = models(runtime, 634)
  assert models(runtime, 634) == first
  assert models(runtime, 2000)[-1] == 1024
  assert calls == [('column', 634), ('opm', 634), ('column', 2000), ('opm', 1024)]


def test_extra_callback_preserves_safe_key_and_haiku_dispatch_guards(monkeypatch):
  pytest.importorskip('coremltools')
  import haiku as hk
  import jax
  import jax.numpy as jnp
  from alphafold.model import config, macos_coreml, modules

  class Iteration(hk.Module):
    def __init__(self, config, global_config, is_extra_msa, name):
      super().__init__(name=name)
      self.is_extra_msa = is_extra_msa

    def __call__(self, activations, masks, is_training, safe_key):
      if self.is_extra_msa:
        return activations
      return {**activations, 'pair': activations['pair'] + jax.random.uniform(safe_key.get())}

  monkeypatch.setattr(modules, 'EvoformerIteration', Iteration)
  cfg = config.model_config('model_3_ptm').model
  evo = cfg.embeddings_and_evoformer
  evo.recycle_pos = evo.recycle_features = False
  evo.max_relative_feature = 0
  evo.evoformer_num_block = 1
  batch = {
      'target_feat': jnp.zeros((3, 22)),
      'msa_feat': jnp.zeros((2, 3, 49)),
      'seq_mask': jnp.ones(3),
      'msa_mask': jnp.ones((2, 3)),
      'extra_msa': jnp.zeros((4, 3), dtype=jnp.int32),
      'extra_has_deletion': jnp.zeros((4, 3)),
      'extra_deletion_value': jnp.zeros((4, 3)),
      'extra_msa_mask': jnp.zeros((4, 3)),
  }
  executed = []

  def callback(path, depth, msa, mask, pair, pair_mask):
    assert all(isinstance(value, np.ndarray) for value in (msa, mask, pair, pair_mask))
    executed.append((path, depth, msa.shape))
    return pair

  rt = SimpleNamespace(last_runtime_error=None,
                       has_compact_extra_msa_stack=lambda *_: True,
                       run_compact_extra_msa_stack=callback)

  def encode(batch, training):
    return modules.EmbeddingsAndEvoformer(evo, cfg.global_config)(batch, training)

  transformed = hk.transform(encode)
  key = jax.random.PRNGKey(42)
  with macos_coreml.active_coreml_runtime(rt):
    params = transformed.init(key, batch, False)
    assert not executed
  reference = transformed.apply(params, key, batch, False)['pair']
  with macos_coreml.active_coreml_runtime(rt):
    observed = jax.jit(lambda batch: transformed.apply(params, key, batch, False)['pair'])(batch)
    np.testing.assert_array_equal(observed, reference)
    assert len(executed) == 1 and executed[0][1] == 4
    transformed.apply(params, key, batch, True)['pair'].block_until_ready()
    assert len(executed) == 1
    with evo.evoformer.outer_product_mean.unlocked():
      evo.evoformer.outer_product_mean.first = True
    transformed.apply(params, key, batch, False)['pair'].block_until_ready()
    assert len(executed) == 1
