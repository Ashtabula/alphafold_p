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
NATIVE_MAIN_BRIDGE_SHA256 = 'e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b'


def native_main_available(ct):
  build = os.environ.get('LOOP_BUILD_ROOT')
  if not build:
    return False
  binary = Path(ct.__file__).resolve().parent / 'libcoremlpython.so'
  expected = Path(build).resolve() / 'native-main/site/coremltools/libcoremlpython.so'
  if binary != expected or not binary.is_file():
    return False
  if hashlib.sha256(binary.read_bytes()).hexdigest() != NATIVE_MAIN_BRIDGE_SHA256:
    raise ValueError('Native Main bridge SHA256 mismatch')
  return True


def folded_weights(msa, pair):
  """Fold LayerNorm affine into the first projection before fp16 rounding."""
  import numpy as np
  raw = {**msa, **pair}
  w = np.asarray(raw['mt_t1_w'], np.float32)
  raw['mt_t1_b'] = (np.asarray(raw['mt_t1_b'], np.float32) +
      np.asarray(raw['mt_ln_b'], np.float32).reshape(-1) @ w)
  raw['mt_t1_w'] = np.asarray(raw['mt_ln_s'], np.float32).reshape(-1, 1) * w
  return raw


def native_fp16_available(ct):
  build = os.environ.get('LOOP_BUILD_ROOT')
  if not build:
    return False
  binary = Path(ct.__file__).resolve().parent / 'libcoremlpython.so'
  expected = Path(build).resolve() / 'parity-c5-fp16-bridge/site/coremltools/libcoremlpython.so'
  return (binary == expected and binary.is_file() and
          hashlib.sha256(binary.read_bytes()).hexdigest() == FP16_BRIDGE_SHA256)


def enable_native_fp16_bridge(build, *, native_main=False):
  """Explicit selection before Core ML imports; missing binding uses stock fp32."""
  import sys
  if 'coremltools' in sys.modules:
    raise RuntimeError('Select the experimental binding before importing Core ML')
  site = Path(build).resolve() / ('native-main/site' if native_main else 'parity-c5-fp16-bridge/site')
  expected_hash = NATIVE_MAIN_BRIDGE_SHA256 if native_main else FP16_BRIDGE_SHA256
  binary = site / 'coremltools/libcoremlpython.so'
  if not binary.is_file():
    return None
  if hashlib.sha256(binary.read_bytes()).hexdigest() != expected_hash:
    raise ValueError('Experimental fp16 bridge SHA256 mismatch')
  sys.path.insert(0, str(site))
  return dict(binary=str(binary), sha256=expected_hash)


def build_stack(runtime, layers=48):
  import numpy as np
  import coremltools as ct
  from alphafold.model.macos_coreml_heterogeneous import build_stage
  from alphafold.model.macos_coreml_surgical import SurgicalMainStack
  use_native = getattr(runtime, 'experimental_native_main', False) and native_main_available(ct)
  # An absent Rank 1 bridge uses stock FP32, even if the Cycle 7 bridge is loaded.
  half = use_native or (not getattr(runtime, 'experimental_native_main', False) and native_fp16_available(ct))
  dtype = np.float16 if half else np.float32
  keys = sorted(k for k in runtime._msa_opm_weights if k in runtime._pair_weights)
  if len(keys) != layers or {i for _, i in keys} != set(range(layers)):
    raise ValueError('Main stack requires every original layer weight slice')
  key = keys[0]
  weights = runtime._msa_opm_weights[key], runtime._pair_weights[key]
  if use_native:
    weights = folded_weights(*weights), weights[1]
  directory = runtime.work_dir / (
      ('main_stack_fp16_' if half else 'main_stack_fp32_') + str(time.time_ns()))
  directory.mkdir(parents=True, exist_ok=True)
  models, names, records = {}, {}, []
  # Retain partial preparation and errors rather than erasing failed products.
  runtime.compile_stats['experimental_main_stack'] = dict(
      io_dtype=str(np.dtype(dtype)), weight_dtype=str(np.dtype(dtype)),
      verified_fp16_bridge=half, models=records, work_dir=str(directory))
  preparation = runtime.compile_stats['experimental_main_stack']
  preparation.update(native_loop=bool(use_native), strip_unused_inputs=bool(use_native),
      msa_lowering='folded' if use_native else 'manual')
  if half:
    binary = Path(ct.__file__).resolve().parent / 'libcoremlpython.so'
    preparation['bridge'] = dict(path=str(binary), sha256=hashlib.sha256(binary.read_bytes()).hexdigest())
  for stage in SurgicalMainStack.stages:
    unit = ct.ComputeUnit.CPU_AND_NE if stage == 'msa' else ct.ComputeUnit.CPU_AND_GPU
    start = time.perf_counter()
    graph = build_stage(342, 238, weights, stage, backend='hwc',
        runtime_weights=True, io_dtype=dtype, weight_dtype=dtype,
        precision=runtime.compute_precision, compute_units=unit,
        **(dict(strip_unused_inputs=True, msa_lowering='folded' if stage == 'msa' else 'manual') if use_native else {}))
    record = dict(stage=stage, conversion_s=time.perf_counter()-start,
                  compute_units=str(unit), runtime_weights=True)
    # ct.convert may compile/load internally before the explicit saved package.
    # Record its real Apple-managed path rather than implying all writes moved.
    if hasattr(graph, 'get_compiled_model_path'):
      try:
        record['apple_managed_compiled_path'] = graph.get_compiled_model_path()
        record['conversion_includes_implicit_compile_load'] = True
      except Exception as exc:
        # skip_model_load=True graphs legitimately have no implicit model path.
        # This optional observation must not disable an otherwise valid stack.
        record['apple_managed_compiled_path_unavailable'] = str(exc)
        record['conversion_includes_implicit_compile_load'] = False
    records.append(record)
    package = directory / (stage + '.mlpackage')
    graph.save(str(package))
    names[stage] = {v.name for v in graph.get_spec().description.input}
    start = time.perf_counter()
    compiled = ct.models.utils.compile_model(str(package),
        destination_path=str(directory / (stage + '.mlmodelc')))
    record.update(compilation_s=time.perf_counter()-start, compiled_path=compiled)
    start = time.perf_counter()
    if not use_native:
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
    if use_native and stage == 'msa' and record['typed_device_op_counts'] != {'MLNeuralEngineComputeDevice': 7}:
      raise ValueError('Rank 1 requires 7/7 typed MSA ops statically preferring NE')
  stack = SurgicalMainStack(runtime, models, names, dtype=dtype,
                           weight_dtype=dtype, layers=layers)
  if use_native:
    from coremltools.libcoremlpython import _NativeMainStack
    if len({p for p, _ in keys}) != 1:
      raise ValueError('Native Main requires one parameter path')
    staged = []
    for key in keys:
      raw = folded_weights(runtime._msa_opm_weights[key], runtime._pair_weights[key])
      staged.append([{k: np.ascontiguousarray(raw[k], dtype=np.float16)
                      for k in names[stage] if k in raw} for stage in stack.stages])
    start = time.perf_counter()
    stack.native_runner = _NativeMainStack([r['compiled_path'] for r in records], staged,
                                          False, True, False, True)
    preparation.update(native_load_and_weight_prewrap_s=time.perf_counter()-start,
        optimization_hints=True, allowLowPrecisionAccumulationOnGPU=False,
        output_backings='two-slot IOSurface')
    stack.native_parameter_path = keys[0][0]
  return stack
