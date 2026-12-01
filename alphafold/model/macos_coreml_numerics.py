"""Typed numerical failures; never silently replay invalid native output."""
import json
import numpy as np


class CoreMLNumericalRangeError(FloatingPointError):
  exit_code = 65

  def __init__(self, diagnostic):
    self.diagnostic = dict(error='NUMERICAL_RANGE', **diagnostic)
    super().__init__(json.dumps(self.diagnostic, sort_keys=True))


def require_finite(value, *, stage, tensor):
  good = np.isfinite(value)
  if not np.all(good):
    raise CoreMLNumericalRangeError(dict(stage=stage, tensor=tensor,
        shape=list(value.shape), dtype=str(value.dtype),
        nonfinite_count=int(value.size - np.count_nonzero(good)),
        reason='Nonfinite tensor; no clipping, replacement, or implicit fallback',
        cause='Unrepresentable value or intermediate numerical failure; not classified as memory failure'))
