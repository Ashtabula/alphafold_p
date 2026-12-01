"""Verify diagnostic isolation, real layer identity and failure fallback."""
from types import SimpleNamespace
import numpy as np
import pytest
from scripts.full_model_pair_diagnostic import PairDiagnostic, MAIN


class Original:
  def __init__(self):
    self.feeds = []
  def predict(self, feed):
    self.feeds.append(feed)
    return {'out': feed['pair_act'] + 7}


def fixture(tmp_path):
  original = Original()
  weights = {(MAIN, i): {'pt_ln_s': np.full(2, i)} for i in range(48)}
  weights[('extra', 0)] = {'pt_ln_s': np.full(2, -1)}
  runtime = SimpleNamespace(_fused_pair_model=original, _pair_weights=weights)
  return runtime, original, PairDiagnostic(runtime, 'candidate', tmp_path, tmp_path/'ref')


def test_only_selected_main_layer_replaced(tmp_path):
  runtime, original, probe = fixture(tmp_path)
  class Partition:
    def __init__(self, key): self.key = key
    def predict(self, feed): return {self.key: feed['pair_act'] + 1}
  probe.models = [Partition('tmi'), Partition('out')]
  z = np.ones((3, 3, 2), np.float32)
  for key, weights in runtime._pair_weights.items():
    feed = dict(pair_act=z, pair_mask=np.ones((3,3), np.float32), **weights)
    result = probe.predict(feed)['out']
    np.testing.assert_array_equal(result, z + (2 if key == (MAIN, 0) else 7))
  assert len(original.feeds) == 48  #47 Main +1 Extra, every original feed intact.
  assert len(probe.calls) == 1
  assert not probe.fallbacks


def test_candidate_exception_uses_original_complete_pair(tmp_path):
  runtime, original, probe = fixture(tmp_path)
  class Broken:
    def predict(self, feed): raise RuntimeError('native failure')
  probe.models = [Broken(), Broken()]
  feed = dict(pair_act=np.ones((3,3,2),np.float32), pair_mask=np.zeros((3,3),np.float32),
              **runtime._pair_weights[(MAIN,0)])
  result = probe.predict(feed)
  np.testing.assert_array_equal(result['out'], feed['pair_act']+7)
  assert original.feeds[0] is feed
  assert len(probe.fallbacks) == 1
  assert 'native failure' in probe.fallbacks[0]['error']


def test_unknown_weight_identity_fails_closed(tmp_path):
  runtime, original, probe = fixture(tmp_path)
  with pytest.raises(KeyError):
    probe.predict(dict(pair_act=np.zeros((3,3,2)), pt_ln_s=np.zeros(2)))
  assert not original.feeds
