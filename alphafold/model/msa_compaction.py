"""Conservative MSA padding equivalence guards.

With an active key in each column, masked keys contribute zero attention
probability. Identical masked rows undergo identical row/column attention and
transition updates; OPM masks them before contraction and retains its original
bias and denominator. One representative therefore reconstructs every removed
row. Main MSA excludes empty columns because the uniform all-masked fallback
depends on row multiplicity. Extra MSA permits a completely masked stack when
all rows are identical. The guards rely on backend parity for finite precision.
"""
from functools import lru_cache

import numpy as np


CHUNK_ROWS = 32
RAW_EXTRA_KEYS = ('extra_msa', 'extra_has_deletion', 'extra_deletion_value',
                  'extra_msa_mask')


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
  for start in range(0, len(activation), CHUNK_ROWS):
    rows = activation[start:start + CHUNK_ROWS]
    if not np.isfinite(rows).all():
      return None, 'nonfinite_activation'
    if not np.all(rows[~active[start:start + 32]] == exemplar):
      return None, 'nonuniform_padding'
  keep = active.copy()
  keep[padding[0]] = True
  return np.flatnonzero(keep), 'uniform_padding' if active.any() else 'all_masked_uniform'


def raw_extra_msa_plan(msa, has_deletion, deletion_value, mask, weights, bias):
  """Choose rows before projection when raw padding guarantees equivalence."""
  if not np.all((mask == 0) | (mask == 1)):
    return None, 'nonbinary_mask'
  active = np.any(mask != 0, axis=1)
  padding = np.flatnonzero(~active)
  if padding.size < 2:
    return None, 'no_saving'
  has_active_rows = active.any()
  if has_active_rows and not np.all(np.any(mask != 0, axis=0)):
    return None, 'mixed_empty_column'
  for feature in (msa, has_deletion, deletion_value):
    exemplar = feature[padding[0]]
    for start in range(0, len(padding), CHUNK_ROWS):
      if not np.all(feature[padding[start:start + CHUNK_ROWS]] == exemplar):
        return None, 'nonuniform_padding'
  if not all(np.isfinite(v).all()
             for v in (has_deletion, deletion_value, weights, bias)):
    return None, 'nonfinite_activation'
  # Bound the FP32 dot product and bias, including intermediate sums.
  max_feature = max(1.0, float(np.max(np.abs(has_deletion))),
                    float(np.max(np.abs(deletion_value))))
  bound = 25.0 * float(np.max(np.abs(weights))) * max_feature + float(np.max(np.abs(bias)))
  if not bound < float(np.finfo(np.float32).max) / 2:
    return None, 'nonfinite_activation'
  active[padding[0]] = True
  return np.flatnonzero(active), 'uniform_padding' if has_active_rows else 'all_masked_uniform'


@lru_cache(maxsize=4)
def compile_extra_projection(residues, channels, msa_dtype, deletion_dtype, value_dtype):
  """Compile a fixed-row FP32 projection for one residue length."""
  import jax
  import jax.numpy as jnp
  from alphafold.model.modules import create_extra_msa_feature

  def project(msa, has_deletion, deletion_value, weights, bias):
    features = create_extra_msa_feature({
        'extra_msa': msa, 'extra_has_deletion': has_deletion,
        'extra_deletion_value': deletion_value,
    })
    return jnp.einsum('...a, ah->...h', features, weights) + bias

  inputs = [jax.ShapeDtypeStruct((CHUNK_ROWS, residues), dtype)
            for dtype in (msa_dtype, deletion_dtype, value_dtype)]
  inputs.extend((jax.ShapeDtypeStruct((25, channels), jnp.float32),
                 jax.ShapeDtypeStruct((channels,), jnp.float32)))
  return jax.jit(project).lower(*inputs).compile()


def project_extra_msa(project, components, weights, bias, keep=None):
  """Project into one writable, contiguous buffer in bounded row chunks."""
  rows, residues = components[0].shape
  count = rows if keep is None else len(keep)
  output = np.empty((count, residues, len(bias)), dtype=np.float32)
  for start in range(0, count, CHUNK_ROWS):
    stop = min(start + CHUNK_ROWS, count)
    selected = slice(start, stop) if keep is None else keep[start:stop]
    chunk = tuple(component[selected] for component in components)
    length = stop - start
    if length < CHUNK_ROWS:
      chunk = tuple(np.pad(v, ((0, CHUNK_ROWS - length), (0, 0))) for v in chunk)
    output[start:stop] = np.asarray(project(*chunk, weights, bias))[:length]
  return output
