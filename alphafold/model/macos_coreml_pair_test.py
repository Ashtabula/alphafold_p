"""Complete Pair stack parity against actual Haiku with asymmetric/empty masks."""
import sys

import numpy as np
import pytest


@pytest.mark.skipif(sys.platform != 'darwin', reason='Native Core ML requires macOS')
@pytest.mark.parametrize('partitioned', [False, True])
def test_complete_pair_nchw_all_stages_and_masks(partitioned):
  import coremltools as ct
  import jax
  from alphafold.model import macos_coreml as cm, macos_coreml_pair as cp
  from scripts.probe_complete_pair import jax_pair_function
  rng = np.random.default_rng(43)
  z = rng.normal(size=(4, 4, 8)).astype(np.float32)
  masks = [np.ones((4, 4), np.float32), np.array([
      [1, 0, 1, 0], [0, 0, 0, 0], [1, 1, 0, 0], [1, 0, 0, 1]], np.float32),
      np.zeros((4, 4), np.float32)]
  function = jax_pair_function(transformed=True)
  params = function.init(jax.random.PRNGKey(42), z, masks[0])
  # Default Haiku output projections are zero-initialized. Exercise nonzero
  # updates, biases and gates so missing operations cannot pass as identity.
  params = {name: {key: np.asarray(value).copy() for key, value in values.items()}
            for name, values in params.items()}
  for name, values in params.items():
    for key, value in values.items():
      if np.all(value == 0):
        values[key] = rng.normal(0, 0.08, value.shape).astype(np.float32)
  weights = cm.extract_pair_stack_weights({'test/' + k: v for k, v in params.items()}, 'test')
  for runtime in (False, True):
    partitions = (cp.STAGES[:2], cp.STAGES[2:]) if partitioned else (cp.STAGES,)
    models = [cp.build_pair_stack_nchw(4, weights, runtime_weights=runtime,
        precision=ct.precision.FLOAT32, compute_units=ct.ComputeUnit.CPU_ONLY,
        expose_stages=True, stages=stages) for stages in partitions]
    for mask in masks:
      reference = function.apply(params, z, mask)
      feed = dict(pair_act=np.array(z.transpose(2, 0, 1)[None], copy=True, order='C'),
                  pair_mask=np.array(mask[None, None], copy=True))
      if runtime:
        feed.update(cp.nchw_weights(weights))
      for stages, model in zip(partitions, models):
        outputs = model.predict(feed)
        for name in stages:
          key = 'out' if name == 'pt' else name
          actual = outputs[key][0].transpose(1, 2, 0)
          np.testing.assert_allclose(actual, reference[cp.STAGES.index(name)], rtol=1e-3, atol=1e-4,
                                     err_msg=f'{name}, runtime={runtime}, mask={mask}, partitions={partitions}')
        feed['pair_act'] = np.array(outputs['out' if stages[-1] == 'pt' else stages[-1]], copy=True, order='C')
