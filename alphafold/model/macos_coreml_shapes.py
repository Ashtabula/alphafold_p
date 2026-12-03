"""Shape identity, diagnostic allocation estimates and bounded stack caching.

No protein identifiers or residue cutoffs occur here. Admission is an allocation
estimate, not a claim that Core ML compilation will succeed or prefer the ANE.
"""
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import threading

import numpy as np

GRAPH_VERSION = 'main3-shape-v2-tiled'


def tiling_parameters(runtime, shape, heads=None, outer_channels=None):
  from alphafold.model.macos_coreml import (
      DEFAULT_ATTN_MASK_MAX_ELEMENTS,
      DEFAULT_OPM_OUTER_MAX_ELEMENTS,
      default_attention_tile_size,
      default_opm_tile_size,
  )
  k, n = int(shape[0]), int(shape[1])
  h = dict(row=8, tri_start=4, tri_end=4)
  h.update(heads or getattr(runtime, 'main_stack_heads', None) or {})
  co = int(outer_channels) if outer_channels is not None else 32
  row_tile = getattr(runtime, 'main_stack_row_attn_tile', None)
  tri_tile = getattr(runtime, 'main_stack_tri_attn_tile', None)
  opm_tile = getattr(runtime, 'main_stack_opm_tile', None)
  return dict(
      row_attn_tile=int(row_tile) if row_tile is not None else default_attention_tile_size(k, h['row'], n),
      tri_attn_tile=int(tri_tile) if tri_tile is not None else default_attention_tile_size(n, max(h['tri_start'], h['tri_end']), n),
      opm_tile=int(opm_tile) if opm_tile is not None else default_opm_tile_size(n, co),
      attn_mask_max_elements=int(DEFAULT_ATTN_MASK_MAX_ELEMENTS),
      opm_outer_max_elements=int(DEFAULT_OPM_OUTER_MAX_ELEMENTS),
  )


def weight_identity(runtime):
  digest = hashlib.sha256()
  for family in ('_msa_opm_weights', '_pair_weights'):
    for key, weights in sorted(getattr(runtime, family).items()):
      for name, value in sorted(weights.items()):
        array = np.ascontiguousarray(value)
        digest.update(repr((family, key, name, array.shape, array.dtype.str)).encode())
        digest.update(memoryview(array).cast('B'))
  return digest.hexdigest()


def allocation_estimate(shape, *, heads, outer_channels, weight_bytes=0,
                        itemsize=2, backings=True):
  """Conservative simultaneous materializations of the current unchunked graph.

  Include fp32 entry/casts, owned native entries/exits, two output slots, MSA
  transition, OPM outer and actual broadcast attention biases for fused SDPA.
  This is source-derived planning evidence, never a measured peak RSS.
  """
  k, n, cm, cz, layers = map(int, shape)
  if min(k, n, cm, cz, layers) < 1:
    raise ValueError('Nonpositive Main shape')
  from alphafold.model.macos_coreml import default_attention_tile_size, default_opm_tile_size
  mr, mc, tas, tae = (int(heads[t]) for t in ('row', 'col', 'tri_start', 'tri_end'))
  row_tile = default_attention_tile_size(k, mr, n)
  tri_tile = default_attention_tile_size(n, max(tas, tae), n)
  opm_tile = default_opm_tile_size(n, int(outer_channels))
  tensors = dict(
      entry_and_casts=4 * (k*n*cm + n*n*cz) * (4 + itemsize),
      masks=4 * (k*n + n*n),
      iosurface_slots=(2 * (2*k*n*cm + n*n*cz) * itemsize if backings else 0),
      msa_transition=4 * k*n*cm*4,
      opm_outer=4 * opm_tile*n*int(outer_channels)**2,
      triangle_fp32_island=8 * 4 * n*n*cz,
      # Fused SDPA does not materialize QK logits and probabilities separately.
      # Tiled pair bias bounds broadcast attention masks per tile.
      row_attention=itemsize * row_tile*mr*n*n,
      col_attention=itemsize * n*mc*k*k,
      triangle_attention=itemsize * tri_tile*max(tas, tae)*n*n,
      staged_weights=weight_bytes * (1 + itemsize/4),
  )
  transient=('msa_transition','opm_outer','triangle_fp32_island','row_attention','col_attention','triangle_attention')
  # Stages execute serially. Do not sum disjoint-stage temporary peaks.
  peak=max(tensors[name] for name in transient)
  persistent=sum(value for name,value in tensors.items() if name not in transient)
  return dict(components_bytes={k: int(v) for k, v in tensors.items()},
              estimated_bytes=int(persistent+peak),
              persistent_bytes=int(persistent), transient_peak_bytes=int(peak),
              estimate_contract='Conservative source materializations; not measured RSS')


def admit(estimate, memory=None):
  observation = dict(estimate, policy='diagnostic_only', blocks_execution=False)
  try:
    if memory is None:
      from alphafold.model.macos_coreml_resources import live_memory
      memory = live_memory()
  except Exception as exc:
    # Optional telemetry must not veto an actual allocation/compile attempt.
    observation.update(memory_query_error=repr(exc), memory_observation=None)
    return observation
  # Preserve a live-system reserve and compiler workspace proportional to the
  # proposed allocations. No sequence-length threshold is used.
  reserve = int(memory['total'] * .10)
  budget = max(0, int(memory['available']) - reserve)
  required = int(estimate['estimated_bytes'] * 1.5)
  return dict(observation, available_bytes=int(memory['available']),
              system_total_bytes=int(memory['total']), reserve_bytes=reserve,
              compiler_workspace_multiplier=1.5, required_bytes=required,
              budget_bytes=budget, estimate_within_budget=required <= budget,
              memory_observation=memory,
              uncertainty='1.5x workspace allowance; not a measured compiler peak')


def cache_identity(runtime, shape, *, bridge_sha256, half, native):
  # Bind graph implementation bytes as well as a readable graph version.
  source = hashlib.sha256()
  for name in ('macos_coreml.py', 'macos_coreml_heterogeneous.py',
               'macos_coreml_stack_builder.py', 'macos_coreml_shapes.py'):
    source.update((Path(__file__).parent/name).read_bytes())
  return dict(shape=list(map(int, shape)), parameter_sha256=weight_identity(runtime),
      prepared_parameter_sha256=runtime.compile_stats.get('parameter_sha256'),
      graph_version=GRAPH_VERSION, graph_sha256=source.hexdigest(),
      io_dtype='float16' if half else 'float32', weight_dtype='float16' if half else 'float32',
      layout='HWC', precision=str(runtime.compute_precision),
      compute_units=['CPU_AND_GPU', 'CPU_AND_NE', 'CPU_AND_GPU'], backend='hwc',
      msa_lowering='folded' if native else 'manual', strip_unused_inputs=native,
      native_loop=native, backings=bool(getattr(runtime, 'main_stack_backings', True)),
      bridge_sha256=bridge_sha256, head_counts=getattr(runtime, 'main_stack_heads', None),
      tiling=tiling_parameters(runtime, shape))


def identity_digest(identity):
  return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


class ShapeStackCache:
  """Lazy per-shape stacks. LRU releases models; disk capacity refuses growth.

  Disk products and failed preparations remain for review. At capacity no new
  specialization is generated: callers get an explicit GPU fallback reason.
  There is no automatic deletion of historical or failed artifacts.
  """
  def __init__(self, runtime, layers, resolver, identity):
    self.runtime, self.layers = runtime, layers
    self.resolver, self.identity = resolver, identity
    self.entries = OrderedDict()
    self.limit = int(getattr(runtime, 'main_stack_cache_entries', 2))
    if self.limit < 1:
      raise ValueError('Main stack cache capacity must be positive')
    self.lock = threading.RLock()
    self.events = []
    self.retired = []
    self.fallbacks = []
    self.original = runtime.run_evoformer_block_fused
    self.calls = self.executed_layers = 0

  def eligible(self, path, mshape, zshape, layers):
    return (layers == self.layers and len(mshape) == len(zshape) == 3 and
            mshape[1] == zshape[0] == zshape[1] and
            self.runtime.has_fused_evoformer_block(path, msa_shape=mshape, pair_shape=zshape) and
            all((path, i) in self.runtime._msa_opm_weights and
                (path, i) in self.runtime._pair_weights for i in range(layers)))

  def _retire(self, key, event):
    stack = self.entries.pop(key)
    self.retired.append(dict(key=key, report=stack.report()))
    stack.close()
    self.events.append(dict(event=event, key=key))

  def __call__(self, path, m, mask, z, pmask, original_entry=None, owned_entry=False):
    from alphafold.model.macos_coreml_surgical import execution_plan, gpu_stack_fallback
    with self.lock:
      key = None
      try:
        kept, _ = execution_plan(m, mask, z, pmask,
            compact=getattr(self.runtime, 'compact_main_msa', False))
        shape = (len(kept), *m.shape[1:], z.shape[-1], self.layers)
        identity = self.identity(shape)
        key = identity_digest(identity)
        if key not in self.entries:
          # Release before loading another specialization, bounding peak live
          # models even during a cache miss. Compilation failure remains safe.
          if len(self.entries) >= self.limit:
            self._retire(next(iter(self.entries)), 'evict')
          emit = getattr(self.runtime, '_emit_progress', None)
          if emit is not None:
            emit('main_specialization_start', shape=list(shape), key=key)
          self.entries[key] = self.resolver(shape, identity)
          self.events.append(dict(event='miss', key=key, shape=shape))
          if emit is not None:
            emit('main_specialization_done', shape=list(shape), key=key)
        else:
          self.events.append(dict(event='hit', key=key, shape=shape))
        stack = self.entries[key]
        self.entries.move_to_end(key)
        entry_options = {'owned_entry': True} if owned_entry else {}
        result = stack(path, m, mask, z, pmask, original_entry=original_entry,
                       **entry_options)
        if stack.fallbacks:
          self.fallbacks.append(dict(key=key, reason=stack.fallbacks[-1]))
          self._retire(key, 'fallback_evict')
        else:
          self.calls += 1
          self.executed_layers += self.layers
        return result
      except Exception as exc:
        from alphafold.model.macos_coreml_numerics import CoreMLNumericalRangeError
        if isinstance(exc,CoreMLNumericalRangeError):
          self.runtime.last_runtime_error=exc
          raise
        from alphafold.model.macos_coreml_resources import resource_failure
        failure = resource_failure(exc, shape=locals().get('shape', m.shape),
            stage='main_specialization',
            admission=self.runtime.compile_stats.get('main_stack_last_admission'))
        if failure is not None:
          self.runtime.last_runtime_error = failure
          raise failure from exc
        self.fallbacks.append(dict(reason=repr(exc)))
        return gpu_stack_fallback(self, path, m, mask, z, pmask, original_entry)
      finally:
        if (getattr(self.runtime, 'release_main_stack_after_call', False)
            and key in self.entries):
          self._retire(key, 'pass_release')

  def close(self):
    with self.lock:
      for key in tuple(self.entries):
        self._retire(key, 'close')

  def report(self):
    reports=[entry['report'] for entry in self.retired]+[stack.report() for stack in self.entries.values()]
    timings=[sample for report in reports for sample in report.get('native_timings',[])]
    return dict(calls=self.calls, executed_layers=self.executed_layers,
        fallbacks=self.fallbacks, cache_events=self.events, cache_entries=len(self.entries),
        specializations={key: stack.report() for key, stack in self.entries.items()},
        retired_specializations=self.retired, layers=self.layers,
        io_dtype=str(np.dtype(getattr(self,'dtype',np.float32))),
        native_loop=bool(reports) and all(report.get('native_loop',False) for report in reports),
        native_timings=timings,backing_matches_total=sum(sample.get('backing_matches',0) for sample in timings),
        actual_ane_utilization='UNMEASURED', energy='UNMEASURED',
        native_fallback_count='UNMEASURED', engineering_acceptance='NOT_VERIFIED')
