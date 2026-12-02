"""On-demand, opt-in Main stack preparation from current runtime weights.

No probe reports or prebuilt models are inputs. Stock Core ML uses fp32 I/O.
Native fp16 requires the explicitly selected, verified experimental binding.
"""
import hashlib
import os
import json
from pathlib import Path
import time
from collections import Counter

FP16_BRIDGE_SHA256 = '0aed351d2d8a519d36789a157477c16caea3bd39e65fa8a06a2f4f12ef46b7ac'
NATIVE_MAIN_BRIDGE_SHA256 = 'e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b'
# This standalone installation rebuilt the pinned Apple sources and accepted
# patches. Keep its complete source/build receipt content-addressed; do not
# admit arbitrary binaries merely because a user-writable report says PASS.
CLEANROOM_BUILD_RECEIPT_SHA256 = '40a97dea0fabfac545f7ea95c2935839a8df82986eb5966fc865436774019e14'
CLEANROOM_ACTIVATION_RECEIPT_SHA256 = '2821e27e77e4877a5e03cf23e8a9d9dab99606f2c70d9d64fee9fc9619e67b20'
CLEANROOM_SOURCE_RECEIPT_SHA256 = '5bb7b050b59beed099a81ab1704e2fadaf9c1a7c27b4e25eb6576532e85ffbed'
CLEANROOM_BINARY_SHA256 = 'c6b4801efbcf5e0054f3be2272983e2c15b8bf82d5088a4ac47fe14cdcfe110b'


def bridge_build_root():
  """Explicit owner setting, standalone installation config, then legacy setting."""
  configured = os.environ.get('ALPHAFOLD_BRIDGE_BUILD_ROOT')
  config = Path(os.environ.get('ALPHAFOLD_DIRECT_CONFIG',
      Path(__file__).resolve().parents[2] / 'direct_run.json')).expanduser().resolve()
  if configured:
    return configured
  managed = Path(__file__).resolve().parents[2] / '.alphafold/bridge'
  if managed.exists():
    return str(managed)
  if config.is_file():
    from scripts.direct_config import load_config
    return load_config()['dependency_build']
  return os.environ.get('LOOP_BUILD_ROOT')


def _native_main_bridge_hash(build):
  if (Path(build) / 'activation.json').exists():
    from scripts.local_bridge_activation import verify_install
    package = verify_install(build, 'native')
    return hashlib.sha256((package / 'libcoremlpython.so').read_bytes()).hexdigest()
  if (Path(build).resolve() / 'managed-native.json').is_file():
    from scripts.managed_bridge import verify_managed_native
    return verify_managed_native(build)['native_sha256']
  receipt = Path(build).resolve() / 'cleanroom/bridge/activation-gate.json'
  if not receipt.exists():
    return NATIVE_MAIN_BRIDGE_SHA256
  if hashlib.sha256(receipt.read_bytes()).hexdigest() != CLEANROOM_ACTIVATION_RECEIPT_SHA256:
    raise ValueError('Cleanroom native build receipt SHA256 mismatch')
  gate = json.loads(receipt.read_text())
  source = Path(gate['source_gate'])
  built = receipt.parent / 'build-gate.json'
  if (gate['status'] != 'PASS' or not all(gate['gates'].values()) or
      hashlib.sha256(built.read_bytes()).hexdigest() != CLEANROOM_BUILD_RECEIPT_SHA256 or
      gate['build_gate_sha256'] != CLEANROOM_BUILD_RECEIPT_SHA256 or
      source.resolve() != (receipt.parent / 'source-gate.json').resolve() or
      gate['source_gate_sha256'] != CLEANROOM_SOURCE_RECEIPT_SHA256 or
      hashlib.sha256(source.read_bytes()).hexdigest() != CLEANROOM_SOURCE_RECEIPT_SHA256 or
      gate['binary_sha256'] != CLEANROOM_BINARY_SHA256):
    raise ValueError('Cleanroom native source/build provenance mismatch')
  return gate['binary_sha256']


def native_main_available(ct):
  build = bridge_build_root()
  if not build:
    return False
  binary = Path(ct.__file__).resolve().parent / 'libcoremlpython.so'
  managed = (Path(build) / 'activation.json').exists()
  expected = (Path(build).resolve() / ('native/site/coremltools/libcoremlpython.so' if managed else 'native-main/site/coremltools/libcoremlpython.so')).resolve()
  if binary != expected or not binary.is_file():
    return False
  if hashlib.sha256(binary.read_bytes()).hexdigest() != _native_main_bridge_hash(build):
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
  build = bridge_build_root()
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
  if native_main and (Path(build) / 'activation.json').exists():
    from scripts.local_bridge_activation import verify_install
    site = verify_install(build, 'native').parent
  else:
    site = Path(build).resolve() / ('native-main/site' if native_main else 'parity-c5-fp16-bridge/site')
  expected_hash = _native_main_bridge_hash(build) if native_main else FP16_BRIDGE_SHA256
  binary = site / 'coremltools/libcoremlpython.so'
  if not binary.is_file():
    return None
  if hashlib.sha256(binary.read_bytes()).hexdigest() != expected_hash:
    raise ValueError('Experimental fp16 bridge SHA256 mismatch')
  sys.path.insert(0, str(site))
  return dict(binary=str(binary), sha256=expected_hash)


def build_stack(runtime, layers=None):
  """Create a lazy dispatcher; actual K comes from each callback's valid mask."""
  import coremltools as ct
  from alphafold.model.macos_coreml_shapes import ShapeStackCache, cache_identity
  keys = sorted(runtime._msa_opm_weights)
  if layers is None:
    layers = len(keys)
  if not keys or len({p for p, _ in keys}) != 1 or {i for _, i in keys} != set(range(layers)):
    raise ValueError('Main stack requires one complete architecture parameter path')
  native = bool(getattr(runtime, 'experimental_native_main', False))
  if native and not native_main_available(ct):
    raise ValueError('Requested Native Main bridge unavailable; hybrid NOT_RUN')
  half = native or native_fp16_available(ct)
  binary = Path(ct.__file__).resolve().parent / 'libcoremlpython.so'
  bridge_sha = hashlib.sha256(binary.read_bytes()).hexdigest() if binary.is_file() else None
  cache=ShapeStackCache(runtime, layers,
      lambda shape, identity: _build_specialization(runtime, shape, identity),
      lambda shape: cache_identity(runtime, shape, bridge_sha256=bridge_sha, half=half, native=native))
  import numpy as np
  cache.dtype=np.float16 if half else np.float32
  return cache


def _build_specialization(runtime, shape, identity):
  import numpy as np
  import coremltools as ct
  from alphafold.model.macos_coreml_heterogeneous import build_stage
  from alphafold.model.macos_coreml_surgical import SurgicalMainStack
  from alphafold.model.macos_coreml_shapes import allocation_estimate, admit, identity_digest
  num_seq, num_res, c_m, c_z, layers = shape
  use_native = getattr(runtime, 'experimental_native_main', False) and native_main_available(ct)
  # An absent Rank 1 bridge uses stock FP32, even if the Cycle 7 bridge is loaded.
  half = use_native or (not getattr(runtime, 'experimental_native_main', False) and native_fp16_available(ct))
  dtype = np.float16 if half else np.float32
  keys = sorted(k for k in runtime._msa_opm_weights if k in runtime._pair_weights)
  if len(keys) != layers or {i for _, i in keys} != set(range(layers)):
    raise ValueError('Main stack requires every original layer weight slice')
  key = keys[0]
  weights = runtime._msa_opm_weights[key], runtime._pair_weights[key]
  mw,pw=weights
  heads=dict(row=mw['mr_fb_w'].shape[-1],col=mw['mr_fb_w'].shape[-1],
             tri_start=pw['tas_fb_w'].shape[-1],tri_end=pw['tae_fb_w'].shape[-1])
  heads.update(getattr(runtime,'main_stack_heads',{}) or {})
  if (mw['mr_qn_s'].shape[-1],mw['mr_fn_s'].shape[-1])!=(c_m,c_z):
    raise ValueError('Input channels disagree with architecture weights')
  weight_bytes=sum(np.asarray(v).nbytes for family in (runtime._msa_opm_weights,runtime._pair_weights)
                   for weights_ in family.values() for v in weights_.values())
  admission=admit(allocation_estimate(shape,heads=heads,
      outer_channels=mw['op_lp_w'].shape[-1],weight_bytes=weight_bytes,
      itemsize=np.dtype(dtype).itemsize,backings=identity['backings']))
  runtime.compile_stats['main_stack_last_admission']=admission
  if use_native:
    weights = folded_weights(*weights), weights[1]
  root=runtime.work_dir/'main_shape_cache'
  root.mkdir(parents=True,exist_ok=True)
  directory=root/identity_digest(identity)
  manifest=directory/'manifest.json'
  prior=json.loads(manifest.read_text()) if manifest.is_file() else None
  if prior and prior['identity']!=identity:raise ValueError('Cache identity collision')
  if directory.exists() and prior is None:
    raise ValueError('Incomplete cache artifact retained; refusing unsafe reuse')
  max_entries=int(getattr(runtime,'main_stack_disk_entries',16))
  max_bytes=int(getattr(runtime,'main_stack_disk_bytes',4*1024**3))
  used=sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
  # Runtime-weight graphs contain no scientific weights. Reserve a source-size
  # proportional allowance before writing, then enforce the actual byte cap.
  reserve=16*1024**2
  if not prior and (len(list(root.iterdir()))>=max_entries or used+reserve>max_bytes):
    raise RuntimeError('SPECIALIZATION_CACHE_CAPACITY: retained artifacts preserved')
  directory.mkdir(parents=True, exist_ok=True)
  models, names, records = {}, {}, []
  # Retain partial preparation and errors rather than erasing failed products.
  runtime.compile_stats['experimental_main_stack'] = dict(
      io_dtype=str(np.dtype(dtype)), weight_dtype=str(np.dtype(dtype)),
      verified_fp16_bridge=half, models=records, work_dir=str(directory))
  preparation = runtime.compile_stats['experimental_main_stack']
  preparation.update(native_loop=bool(use_native), strip_unused_inputs=bool(use_native),
      msa_lowering='folded' if use_native else 'manual',identity=identity,
      shape=list(shape),head_counts=heads,admission=admission,cache_reused=bool(prior))
  if half:
    binary = Path(ct.__file__).resolve().parent / 'libcoremlpython.so'
    preparation['bridge'] = dict(path=str(binary), sha256=hashlib.sha256(binary.read_bytes()).hexdigest())
  for stage in SurgicalMainStack.stages:
    unit = ct.ComputeUnit.CPU_AND_NE if stage == 'msa' else ct.ComputeUnit.CPU_AND_GPU
    if prior:
      item=next(v for v in prior['models'] if v['stage']==stage)
      if not item['compiled_sha256'] or not Path(item['compiled_path']).is_relative_to(directory):
        raise ValueError('Invalid compiled cache manifest')
      for name,sha in item['compiled_sha256'].items():
        file=directory/name
        if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest()!=sha:
          raise ValueError('Compiled cache content mismatch')
      records.append(dict(item,reused=True))
      names[stage]=set(item['input_names'])
      if not use_native:models[stage]=ct.models.CompiledMLModel(item['compiled_path'],compute_units=unit)
      continue
    start = time.perf_counter()
    tiling = identity.get('tiling') or {}
    graph = build_stage(num_seq, num_res, weights, stage, backend='hwc',head_counts=heads,
        runtime_weights=True, io_dtype=dtype, weight_dtype=dtype,
        precision=runtime.compute_precision, compute_units=unit,
        row_attn_tile=tiling.get('row_attn_tile'),
        tri_attn_tile=tiling.get('tri_attn_tile'),
        opm_tile=tiling.get('opm_tile'),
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
    record['input_names']=sorted(names[stage])
    start = time.perf_counter()
    compiled = ct.models.utils.compile_model(str(package),
        destination_path=str(directory / (stage + '.mlmodelc')))
    record.update(compilation_s=time.perf_counter()-start, compiled_path=compiled)
    record['compiled_sha256']={str(p.relative_to(directory)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in Path(compiled).rglob('*') if p.is_file()}
    if not record['compiled_sha256']:raise ValueError('Compiled model has no verifiable files')
    if sum(p.stat().st_size for p in root.rglob('*') if p.is_file())>max_bytes:
      raise RuntimeError('SPECIALIZATION_CACHE_CAPACITY: artifact retained, no further compilation')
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
    if stage=='msa':
      record['rank1_7_of_7_ne_preference']=record['typed_device_op_counts']=={'MLNeuralEngineComputeDevice':7}
      if not record['rank1_7_of_7_ne_preference']:
        record['placement_discrepancy']='Static MSA plan differs from accepted Rank 1; not ANE acceptance'
  stack = SurgicalMainStack(runtime, models, names, dtype=dtype,
                           weight_dtype=dtype, layers=layers)
  stack.compact_shape=(num_seq,num_res,c_m)
  stack.compiled_pair_shape=(num_res,num_res,c_z)
  stack.preparation=preparation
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
                                          False, True, False, identity['backings'])
    preparation.update(native_load_and_weight_prewrap_s=time.perf_counter()-start,
        optimization_hints=True, allowLowPrecisionAccumulationOnGPU=False,
        output_backings='two-slot IOSurface' if identity['backings'] else 'Core ML allocation (explicit opt-in)')
    stack.native_parameter_path = keys[0][0]
  if not prior:
    temporary=manifest.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(identity=identity,models=records),indent=2))
    temporary.replace(manifest)
  return stack
