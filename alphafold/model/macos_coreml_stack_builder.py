"""On-demand, opt-in Main stack preparation from current runtime weights.

No probe reports or prebuilt models are inputs. Stock Core ML uses fp32 I/O.
Native fp16 requires the explicitly selected, verified experimental binding.
"""
import hashlib
import os
from pathlib import Path
import time
from collections import Counter

FP16_BRIDGE_SHA256 = '0aed351d2d8a519d36789a157477c16caea3bd39e65fa8a06a2f4f12ef46b7ac'


def native_fp16_available(ct):
  build = os.environ.get('LOOP_BUILD_ROOT')
  if not build:
    return False
  binary = Path(ct.__file__).resolve().parent / 'libcoremlpython.so'
  expected = Path(build).resolve() / 'parity-c5-fp16-bridge/site/coremltools/libcoremlpython.so'
  return (binary == expected and binary.is_file() and
          hashlib.sha256(binary.read_bytes()).hexdigest() == FP16_BRIDGE_SHA256)


def enable_native_fp16_bridge(build):
  """Explicit selection before Core ML imports; missing binding uses stock fp32."""
  import sys
  if 'coremltools' in sys.modules:
    raise RuntimeError('Select the experimental binding before importing Core ML')
  site = Path(build).resolve() / 'parity-c5-fp16-bridge/site'
  binary = site / 'coremltools/libcoremlpython.so'
  if not binary.is_file():
    return None
  if hashlib.sha256(binary.read_bytes()).hexdigest() != FP16_BRIDGE_SHA256:
    raise ValueError('Experimental fp16 bridge SHA256 mismatch')
  sys.path.insert(0, str(site))
  return dict(binary=str(binary), sha256=FP16_BRIDGE_SHA256)


def build_stack(runtime, layers=48):
  import numpy as np
  import coremltools as ct
  from alphafold.model.macos_coreml_heterogeneous import build_stage
  from alphafold.model.macos_coreml_surgical import SurgicalMainStack
  half = native_fp16_available(ct)
  dtype = np.float16 if half else np.float32
  keys = sorted(k for k in runtime._msa_opm_weights if k in runtime._pair_weights)
  if len(keys) != layers or {i for _, i in keys} != set(range(layers)):
    raise ValueError('Main stack requires every original layer weight slice')
  key = keys[0]
  weights = runtime._msa_opm_weights[key], runtime._pair_weights[key]
  directory = runtime.work_dir / (
      ('main_stack_fp16_' if half else 'main_stack_fp32_') + str(time.time_ns()))
  directory.mkdir(parents=True, exist_ok=True)
  models, names, records = {}, {}, []
  # Retain partial preparation and errors rather than erasing failed products.
  runtime.compile_stats['experimental_main_stack'] = dict(
      io_dtype=str(np.dtype(dtype)), weight_dtype=str(np.dtype(dtype)),
      verified_fp16_bridge=half, models=records, work_dir=str(directory))
  for stage in SurgicalMainStack.stages:
    unit = ct.ComputeUnit.CPU_AND_NE if stage == 'msa' else ct.ComputeUnit.CPU_AND_GPU
    start = time.perf_counter()
    graph = build_stage(342, 238, weights, stage, backend='hwc',
        runtime_weights=True, io_dtype=dtype, weight_dtype=dtype,
        precision=runtime.compute_precision, compute_units=unit)
    record = dict(stage=stage, conversion_s=time.perf_counter()-start,
                  compute_units=str(unit), runtime_weights=True)
    records.append(record)
    package = directory / (stage + '.mlpackage')
    graph.save(str(package))
    names[stage] = {v.name for v in graph.get_spec().description.input}
    start = time.perf_counter()
    compiled = ct.models.utils.compile_model(str(package),
        destination_path=str(directory / (stage + '.mlmodelc')))
    record.update(compilation_s=time.perf_counter()-start, compiled_path=compiled)
    start = time.perf_counter()
    models[stage] = ct.models.CompiledMLModel(compiled, compute_units=unit)
    record['model_loading_s'] = time.perf_counter()-start
    from coremltools.models.compute_plan import MLComputePlan
    plan = MLComputePlan.load_from_path(compiled, compute_units=unit)
    record['compute_plan'] = []
    for op in plan.model_structure.program.functions['main'].block.operations:
      usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
      record['compute_plan'].append(dict(op=op.operator_name,
          preferred=type(usage.preferred_compute_device).__name__ if usage else 'Unknown'))
    record['typed_device_op_counts'] = dict(Counter(op['preferred']
        for op in record['compute_plan'] if op['op'] not in ('const','identity')))
  return SurgicalMainStack(runtime, models, names, dtype=dtype,
                           weight_dtype=dtype, layers=layers)
