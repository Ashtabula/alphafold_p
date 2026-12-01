"""Conservative Main-MSA padding equivalence guard (never Extra MSA).

With an active key in each column, masked keys contribute zero attention
probability. Identical masked rows undergo identical row/column attention and
transition updates; OPM masks them before contraction and retains its original
bias and denominator. One representative therefore reconstructs every removed
row. Empty columns are excluded: uniform all-masked attention depends on row
multiplicity. This real-arithmetic argument still requires backend parity tests.
"""
import numpy as np


def main_msa_plan(activation, mask):
  """Return ordered kept/inverse indices, or a reason for full execution."""
  if activation.ndim != 3 or mask.shape != activation.shape[:2]:
    return None, 'shape'
  if not np.all(np.isfinite(activation)) or not np.all(np.isin(mask, (0, 1))):
    return None, 'nonfinite_or_nonbinary'
  active = np.any(mask != 0, axis=1)
  if not len(active) or not active[0] or not np.all(np.any(mask != 0, axis=0)):
    return None, 'query_or_empty_column'
  padding = np.flatnonzero(~active)
  if len(padding) < 2:
    return None, 'no_saving'
  if not np.all(activation[padding] == activation[padding[0]]):
    return None, 'nonuniform_padding'
  kept = np.sort(np.r_[np.flatnonzero(active), padding[0]])
  inverse = np.full(len(active), np.flatnonzero(kept == padding[0])[0])
  inverse[kept] = np.arange(len(kept))
  return (kept, inverse), 'eligible'
