"""Explicit benchmark-only Pair proxy; production RunModel never installs it.

Only Main Evoformer layer 0 is replaceable. Every other Pair invocation uses
the original model, including all Extra-MSA stacks. The caller retains every
MSA/OPM operation and the full 48-layer model. Diagnostics run after timings.
"""
import hashlib
import shutil
import time
from pathlib import Path

import numpy as np

from alphafold.model import macos_coreml as cm

MAIN = 'alphafold/alphafold_iteration/evoformer/evoformer_iteration'


class PairDiagnostic:
  def __init__(self, runtime, mode, work, reference=None):
    if mode not in ('reference', 'candidate'):
      raise ValueError('Explicit diagnostic mode required')
    if mode == 'candidate' and reference is None:
      raise ValueError('Candidate requires equivalent full-model reference')
    self.original = runtime._fused_pair_model
    self.keys = {id(w['pt_ln_s']): key for key, w in runtime._pair_weights.items()}
    self.runtime, self.mode, self.work = runtime, mode, Path(work)
    self.reference = Path(reference) if reference else None
    self.models = []
    self.diagnostic = False
    self.rows = []
    self.calls = []
    self.fallbacks = []
    self.preparation = []

  def prepare(self, num_res):
    if self.mode == 'reference':
      return
    import coremltools as ct
    from alphafold.model import macos_coreml_pair as cp
    weights = self.runtime._pair_weights[(MAIN, 0)]
    self.weight_sha256 = {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in weights.items()}
    for i, (stages, precision) in enumerate(((('tmo', 'tmi'), ct.precision.FLOAT32),
                                            (('tas', 'tae', 'pt'), ct.precision.FLOAT16))):
      item = dict(stages=stages, compute_units='CPU_AND_NE', precision=str(precision),
                  storage_before={v:shutil.disk_usage(v)._asdict() for v in ('/',str(self.work))})
      self.preparation.append(item)
      start = time.perf_counter()
      model = cp.build_pair_stack_nchw(num_res, weights, stages=stages, precision=precision,
                                     compute_units=ct.ComputeUnit.CPU_AND_NE, skip_model_load=True)
      item['conversion_s'] = time.perf_counter() - start
      package = self.work / f'pair-layer0-partition{i}.mlpackage'
      model.save(str(package))
      start = time.perf_counter()
      compiled = ct.models.utils.compile_model(str(package), destination_path=str(
          self.work / f'pair-layer0-partition{i}.mlmodelc'))
      item.update(compilation_s=time.perf_counter()-start, package_path=str(package), compiled_path=compiled)
      start = time.perf_counter()
      self.models.append(ct.models.CompiledMLModel(compiled, compute_units=ct.ComputeUnit.CPU_AND_NE))
      item['loading_s'] = time.perf_counter() - start
      try:
        from coremltools.models.compute_plan import MLComputePlan
        plan = MLComputePlan.load_from_path(compiled, compute_units=ct.ComputeUnit.CPU_AND_NE)
        counts = {}
        for op in plan.model_structure.program.functions['main'].block.operations:
          usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
          name = type(usage.preferred_compute_device).__name__ if usage else 'Unknown'
          counts[name] = counts.get(name, 0) + 1
        item['assignment_only_device_op_counts'] = counts
      except Exception as exc:
        item['assignment_unavailable'] = repr(exc)
      item['storage_after'] = {v:shutil.disk_usage(v)._asdict() for v in ('/',str(self.work))}

  def predict(self, feed):
    # A failed mapping is a diagnostic error, never a guessed layer identity.
    key = self.keys[id(feed['pt_ln_s'])]
    z = feed['pair_act']
    if self.mode == 'candidate' and key == (MAIN, 0):
      try:
        if len(self.models) != 2:
          raise ValueError('Both complete Pair partitions must be prepared')
        start = time.perf_counter()
        x = np.array(z.transpose(2, 0, 1)[None], dtype=np.float32, order='C', copy=True)
        mask = np.array(feed['pair_mask'][None, None], dtype=np.float32, order='C', copy=True)
        packing = time.perf_counter() - start
        copies, predicts = [], []
        for i, model in enumerate(self.models):
          start = time.perf_counter()
          inputs = dict(pair_act=cm._as_c_f32(x), pair_mask=cm._as_c_f32(mask))
          copies.append(time.perf_counter()-start)
          start = time.perf_counter()
          x = np.asarray(model.predict(inputs)['tmi' if i == 0 else 'out'])
          predicts.append(time.perf_counter()-start)
        start = time.perf_counter()
        result = dict(out=np.array(x[0].transpose(1, 2, 0), dtype=z.dtype, order='C', copy=True))
        unpacking = time.perf_counter() - start
        if result['out'].shape != z.shape or not np.all(np.isfinite(result['out'])):
          raise ValueError('Invalid candidate output')
        self.calls.append(dict(diagnostic=self.diagnostic, packing_s=packing,
                               feed_copy_s=copies, partition_predict_s=predicts, unpacking_s=unpacking))
      except Exception as exc:
        self.fallbacks.append(dict(layer=key, error=repr(exc), diagnostic=self.diagnostic))
        result = self.original.predict(feed)
    else:
      result = self.original.predict(feed)
    if self.diagnostic and key[0] == MAIN:
      index = len(self.rows)
      name = f'pair-{index:03d}-layer{key[1]:02d}.npz'
      if self.mode == 'reference':
        np.savez(self.work/name, entry=z, out=result['out'])
        self.rows.append(dict(layer=key[1], capture=name))
      else:
        from scripts.benchmark_macos_gfp_scale import parity_metrics
        with np.load(self.reference/name) as ref:
          self.rows.append(dict(layer=key[1], entry=parity_metrics(ref['entry'], z),
                                out=parity_metrics(ref['out'], result['out'])))
    return result

  def report(self):
    return dict(mode=self.mode, replaced_stacks=[dict(module=MAIN, layer=0)] if self.mode == 'candidate' else [],
                untouched='All Extra-MSA Pair stacks and Main Pair layers1..47; all MSA/OPM operations',
                preparation=self.preparation, layer0_weight_sha256=getattr(self, 'weight_sha256', None),
                intermediate_rows=self.rows, calls=self.calls, python_fallbacks=self.fallbacks,
                actual_ane_runtime_utilization='UNAVAILABLE; plan assignment is not runtime proof',
                native_fallback_count='UNAVAILABLE', production_adopted=False)
