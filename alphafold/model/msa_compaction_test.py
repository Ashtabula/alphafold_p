"""Guard, reconstruction and fallback tests independent of native compilation."""
from unittest import mock
import numpy as np
import pytest
import sys
from alphafold.model.msa_compaction import main_msa_plan


def test_order_query_and_reconstruction():
  x = np.ones((7, 3, 4), np.float32)
  x[0] = 2
  x[4] = 3
  m = np.zeros((7, 3), np.float32)
  m[[0, 4]] = 1
  (kept, inverse), reason = main_msa_plan(x, m)
  assert reason == 'eligible'
  np.testing.assert_array_equal(kept, [0, 1, 4])
  np.testing.assert_array_equal(x[kept][inverse], x)
  # Genuine partial rows are retained even when interspersed with padding.
  m[2, 1] = 1
  (kept, _), _ = main_msa_plan(x, m)
  np.testing.assert_array_equal(kept, [0, 1, 2, 4])


def test_unsafe_masks_and_padding_rejected():
  x = np.ones((5, 3, 4), np.float32)
  m = np.zeros((5, 3), np.float32)
  assert main_msa_plan(x, m)[0] is None
  m[0] = 1
  for bad in (np.full_like(m, .5), np.ones_like(m)):
    assert main_msa_plan(x, bad)[0] is None
  m[:, 2] = 0
  assert main_msa_plan(x, m)[0] is None
  m[0] = 1
  x[3] = 2
  assert main_msa_plan(x, m)[0] is None
  x[:] = 1
  x[0, 0, 0] = np.nan
  assert main_msa_plan(x, m)[0] is None


def test_dispatch_single_execution_and_native_error_full_fallback(tmp_path):
  from alphafold.model import macos_coreml as cm
  rt = cm.CoreMLHybridRuntime(work_dir=tmp_path, compact_main_msa=True)
  x = np.ones((5, 3, 4), np.float32)
  m = np.zeros((5, 3), np.float32)
  m[0] = 1
  z = np.ones((3, 3, 2), np.float32)
  full = mock.Mock()
  compact = mock.Mock()
  full.predict.side_effect = lambda f: dict(msa_out=f['msa_act'], pair_out=z)
  compact.predict.side_effect = lambda f: dict(msa_out=f['msa_act'], pair_out=z)
  rt._fused_msa_opm_model = full
  rt._fused_pair_model = mock.Mock(predict=lambda f: {'out': f['pair_act']})
  rt._msa_opm_weights[('evo', 0)] = {}
  rt._pair_weights[('evo', 0)] = {}
  rt._msa_model_options = {}
  with mock.patch.object(cm, 'build_parameterized_msa_opm_coreml', return_value=compact):
    a, b = rt.run_evoformer_block_fused('evo', 0, x, m, z, np.ones((3, 3)))
    np.testing.assert_array_equal(a, x)
    np.testing.assert_array_equal(b, z)
    assert full.predict.call_count == 0
    assert compact.predict.call_count == 1
    compact.predict.side_effect = RuntimeError('native failure')
    rt.run_evoformer_block_fused('evo', 0, x, m, z, np.ones((3, 3)))
    assert rt.fallback_counts['compact_main_msa_runtime'] == 1
    assert full.predict.call_count == 1
    rt.run_evoformer_block_fused('evo', 0, x, m, z, np.ones((3, 3)))
    assert compact.predict.call_count == 2
    assert full.predict.call_count == 2
  rt.close()
  assert not rt._compact_msa_models


@pytest.mark.skipif(sys.platform != 'darwin', reason='Native Core ML requires macOS')
def test_native_main_msa_equivalence_representative_masks():
  import coremltools as ct
  import jax
  from alphafold.model import macos_coreml as cm
  from scripts.probe_complete_msa import jax_msa_function
  rng = np.random.default_rng(42)
  x = rng.normal(size=(6, 4, 16)).astype(np.float32)
  x[[1, 2, 5]] = x[1]
  z = rng.normal(size=(4, 4, 6)).astype(np.float32)
  masks = [np.array([[1,1,1,1], [0,0,0,0], [0,0,0,0],
                     [1,1,1,1], [1,1,1,1], [0,0,0,0]], np.float32),
           np.array([[1,1,1,1], [0,0,0,0], [0,0,0,0],
                     [1,0,1,0], [0,1,0,1], [0,0,0,0]], np.float32)]
  fn = jax_msa_function(extra=False, transformed=True)
  params = fn.init(jax.random.PRNGKey(42), x, masks[0], z)
  params = {k: {n: np.asarray(v).copy() for n,v in p.items()} for k,p in params.items()}
  for p in params.values():
    for name, value in p.items():
      if np.all(value == 0):
        p[name] = rng.normal(0, .08, value.shape).astype(np.float32)
  weights = cm.extract_msa_opm_weights({'test/'+k:v for k,v in params.items()}, 'test')
  options = dict(num_res=4, c_m=16, c_z=6, num_head=8, c_head=2,
                 c_trans=64, c_outer=32, compute_precision=ct.precision.FLOAT32,
                 compute_units=ct.ComputeUnit.CPU_AND_GPU)
  full = cm.build_parameterized_msa_opm_coreml(num_seq=6, **options)
  compact = cm.build_parameterized_msa_opm_coreml(num_seq=4, **options)
  for mask in masks:
    (kept, inverse), _ = main_msa_plan(x, mask)
    a = full.predict(dict(msa_act=x, msa_mask=mask, pair_act=z, **weights))
    b = compact.predict(dict(msa_act=x[kept], msa_mask=mask[kept], pair_act=z, **weights))
    reference = fn.apply(params, x, mask, z)
    for name, ref in zip(('msa_out', 'pair_out'), reference[2:]):
      actual = b[name][inverse] if name == 'msa_out' else b[name]
      np.testing.assert_allclose(actual, a[name], rtol=1e-3, atol=1e-4)
      np.testing.assert_allclose(actual, ref, rtol=1e-3, atol=1e-4)
