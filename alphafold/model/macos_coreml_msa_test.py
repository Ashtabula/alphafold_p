"""Complete clustered/extra NCHW MSA parity with nonzero masked activations."""
import sys
import numpy as np
import pytest


@pytest.mark.skipif(sys.platform != 'darwin', reason='Native Core ML requires macOS')
@pytest.mark.parametrize('extra', [False, True])
def test_complete_msa_nchw_masks_and_biases(extra):
  import coremltools as ct
  import jax
  from alphafold.model import macos_coreml_msa as mm
  from alphafold.model.macos_coreml_pair import nchw_weights
  from scripts.probe_complete_msa import jax_msa_function
  rng = np.random.default_rng(45)
  # Two channels per head exercise the nontrivial sqrt(D) query scale in
  # ordinary attention and the once-scaled weights used by GlobalAttention.
  msa = rng.normal(size=(5, 4, 16)).astype(np.float32)
  pair = rng.normal(size=(4, 4, 6)).astype(np.float32)
  masks = [np.ones((5, 4), np.float32), np.array([
      [1, 0, 1, 1], [0, 0, 0, 0], [1, 0, 0, 1], [0, 0, 1, 0], [1, 0, 0, 0]], np.float32),
      np.zeros((5, 4), np.float32)]
  function = jax_msa_function(extra=extra, transformed=True)
  params = function.init(jax.random.PRNGKey(42), msa, masks[0], pair)
  params = {name: {key: np.asarray(value).copy() for key, value in values.items()} for name, values in params.items()}
  for name, values in params.items():
    for key, value in values.items():
      if np.all(value == 0):
        values[key] = rng.normal(0, 0.08, value.shape).astype(np.float32)
  weights = mm.flat_weights({'test/' + k: v for k,v in params.items()}, 'test', extra=extra)
  for runtime in (False, True):
    model = mm.build_msa_opm_nchw(5, 4, weights, extra=extra, runtime_weights=runtime,
        row_chunk=2,
        precision=ct.precision.FLOAT32, compute_units=ct.ComputeUnit.CPU_ONLY)
    for mask in masks:
      reference = function.apply(params, msa, mask, pair)
      feed = dict(msa_act=np.array(msa.transpose(2, 0, 1)[None], order='C', copy=True),
                  msa_mask=np.array(mask[None, None], copy=True),
                  pair_act=np.array(pair.transpose(2, 0, 1)[None], order='C', copy=True))
      if runtime:
        feed.update(nchw_weights(weights))
      output = model.predict(feed)
      for name, expected in zip(('row_out', 'col_out', 'msa_out', 'pair_out'), reference):
        np.testing.assert_allclose(output[name][0].transpose(1, 2, 0), expected,
            rtol=1e-3, atol=1e-4, err_msg=f'{name}, extra={extra}, runtime={runtime}, mask={mask}')
