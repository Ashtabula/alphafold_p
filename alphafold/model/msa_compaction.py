"""Conservative MSA padding equivalence guards.

With an active key in each column, masked keys contribute zero attention
probability. Identical masked rows undergo identical row/column attention and
transition updates; OPM masks them before contraction and retains its original
bias and denominator. One representative therefore reconstructs every removed
row. Main MSA excludes empty columns because the uniform all-masked fallback
depends on row multiplicity. Extra MSA permits a completely masked stack when
all rows are identical. The guards rely on backend parity for finite precision.
"""
import numpy as np


def main_msa_plan(activation, mask):
  """Return ordered kept/inverse indices, or a reason for full execution."""
  activation = np.asarray(activation)
  mask = np.asarray(mask)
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


def extra_msa_padding_possible(mask):
  """Cheap shape dispatch before preparing the optional compact Extra graphs."""
  if mask is None or mask.ndim < 2 or not mask.size:
    return False
  active = np.any(np.asarray(mask) != 0, axis=-1)
  return bool(np.all(np.count_nonzero(~active, axis=-1) >= 2))


def extra_msa_plan(activation, mask):
  """Keep all active rows and one identical padding exemplar where safe."""
  activation = np.asarray(activation)
  mask = np.asarray(mask)
  if activation.ndim != 3 or mask.shape != activation.shape[:2]:
    return None, 'shape'
  if not np.all((mask == 0) | (mask == 1)):
    return None, 'nonbinary_mask'
  active = np.any(mask != 0, axis=1)
  padding = np.flatnonzero(~active)
  if padding.size < 2:
    return None, 'no_saving'
  if active.any() and not np.all(np.any(mask != 0, axis=0)):
    return None, 'mixed_empty_column'
  exemplar = activation[padding[0]]
  # Check finite activations and equivalence without materializing all padding.
  for start in range(0, len(activation), 32):
    rows = activation[start:start + 32]
    if not np.isfinite(rows).all():
      return None, 'nonfinite_activation'
    if not np.all(rows[~active[start:start + 32]] == exemplar):
      return None, 'nonuniform_padding'
  keep = active.copy()
  keep[padding[0]] = True
  return np.flatnonzero(keep), 'uniform_padding' if active.any() else 'all_masked_uniform'
