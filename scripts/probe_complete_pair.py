"""Complete authentic Pair-stack experiment; no production dispatch changes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def jax_pair_function(*, transformed=False):
  """Use actual Haiku modules as oracle, rather than another MIL translation."""
  import haiku as hk
  import jax
  from alphafold.model import config, modules
  cfg = config.model_config('model_3_ptm')
  ec = cfg.model.embeddings_and_evoformer.evoformer
  gc = cfg.model.global_config
  def forward(z, mask):
    result = []
    for name, cls in (
        ('triangle_multiplication_outgoing', modules.TriangleMultiplication),
        ('triangle_multiplication_incoming', modules.TriangleMultiplication),
        ('triangle_attention_starting_node', modules.TriangleAttention),
        ('triangle_attention_ending_node', modules.TriangleAttention),
        ('pair_transition', modules.Transition)):
      z = z + cls(ec[name], gc, name=name)(z, mask, is_training=False)
      result.append(z)
    return tuple(result)
  function = hk.without_apply_rng(hk.transform(forward))
  return function if transformed else jax.jit(function.apply)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--units', choices=['CPU_AND_NE', 'CPU_AND_GPU', 'ALL'], required=True)
  parser.add_argument('--capture-dir', required=True)
  parser.add_argument('--precision', choices=['fp16', 'fp32'], default='fp16')
  parser.add_argument('--layer', type=int, default=0)
  parser.add_argument('--variants', nargs='+', choices=['existing_fused', 'nchw_runtime', 'nchw_constant'],
                      default=['existing_fused', 'nchw_runtime', 'nchw_constant'])
  parser.add_argument('--label', required=True)
  parser.add_argument('--final-only', action='store_true',
                      help='Identical final-output contract for existing and NCHW variants.')
  args = parser.parse_args()
  build = Path(os.environ['LOOP_BUILD_ROOT'])
  work = build / args.label
  work.mkdir(exist_ok=False)
  for key, name in (('TMPDIR', 'tmp'), ('TMP', 'tmp'), ('TEMP', 'tmp'),
                    ('XDG_CACHE_HOME', 'cache'), ('MPLCONFIGDIR', 'matplotlib')):
    path = build / name
    path.mkdir(exist_ok=True)
    os.environ[key] = str(path)
  from scripts.benchmark_macos_gfp_scale import HeartbeatTicker, parity_metrics
  import coremltools as ct
  import numpy as np
  from alphafold.model import data, macos_coreml as cm, macos_coreml_pair as cp
  ticker = HeartbeatTicker('preparing')
  ticker.start()
  saved = (os.dup(1), os.dup(2))
  streams = [open(work / name, 'w+b') for name in ('stdout.log', 'stderr.log')]
  for fd, stream in zip((1, 2), streams):
    os.dup2(stream.fileno(), fd)
  report = dict(status='RUNNING', compute_units=args.units, precision=args.precision,
                layer=args.layer, architecture='complete five-operation Pair stack',
                diagnostic_stage_outputs=not args.final_only,
                timing_scope=('Complete final-output Pair subgraph' if args.final_only else
                              'Diagnostic Pair subgraph with intermediate outputs'),
                production_adopted=False, engineering_acceptance='NOT_VERIFIED',
                actual_ane_runtime_utilization='UNAVAILABLE', native_fallback_count='UNAVAILABLE',
                energy_power='UNAVAILABLE', python_fallback_count=0, results={},
                storage_before={p: shutil.disk_usage(p)._asdict() for p in ('/', str(work))})
  from scripts.native_thermal import thermal_state
  report['thermal_state_start'] = thermal_state()
  report['identical_final_output_contract'] = args.final_only
  report['source_sha256'] = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in
      ('alphafold/model/macos_coreml.py', 'alphafold/model/macos_coreml_pair.py', 'scripts/probe_complete_pair.py')}
  def checkpoint():
    temp = work / 'report.tmp'
    temp.write_text(json.dumps(report, indent=2))
    temp.replace(work / 'report.json')
  try:
    capture = Path(args.capture_dir) / 'first-evoformer-tensors.npz'
    captured = np.load(capture)
    z, mask = [np.array(captured[name], dtype=np.float32, copy=True) for name in ('pair_act', 'pair_mask')]
    report.update(capture_path=str(capture), capture_sha256=hashlib.sha256(capture.read_bytes()).hexdigest(),
                  pair_shape=list(z.shape), mask_shape=list(mask.shape))
    params = data.get_model_haiku_params('model_3_ptm', str(build / 'gfp_inputs'))
    prefix = 'alphafold/alphafold_iteration/evoformer/evoformer_iteration'
    lp = cm._slice_layer_params(params, prefix, args.layer)
    weights = cm.extract_pair_stack_weights(lp, prefix)
    oracle_params = {name[len(prefix) + 1:]: value for name, value in lp.items() if name.startswith(prefix + '/')}
    ticker.stage = 'compilation'
    start = time.perf_counter()
    oracle = jax_pair_function()
    ref = tuple(np.asarray(a) for a in oracle(oracle_params, z, mask))
    report['jax_compile_and_cold_s'] = time.perf_counter() - start
    start = time.perf_counter()
    ref = tuple(np.asarray(a) for a in oracle(oracle_params, z, mask))
    report['jax_warm_s'] = time.perf_counter() - start
    np.savez(work / 'jax-stages.npz', **dict(zip(cp.STAGES, ref)))
    nchw = np.array(z.transpose(2, 0, 1)[None], copy=True, order='C')
    mask4 = np.array(mask[None, None], copy=True, order='C')
    units = getattr(ct.ComputeUnit, args.units)
    precision = ct.precision.FLOAT16 if args.precision == 'fp16' else ct.precision.FLOAT32
    models = {}
    for variant in args.variants:
      item = report['results'][variant] = dict(status='RUNNING')
      print('NATIVE_VARIANT_BEGIN ' + variant, flush=True)
      try:
        ticker.stage = 'conversion'
        start = time.perf_counter()
        if variant == 'existing_fused':
          model = cm.build_parameterized_pair_stack_coreml(z.shape[0], compute_precision=precision, compute_units=units)
          item['conversion_compile_load_s'] = time.perf_counter() - start
        else:
          model = cp.build_pair_stack_nchw(z.shape[0], weights,
              runtime_weights=variant == 'nchw_runtime', precision=precision,
              compute_units=units, skip_model_load=True, expose_stages=not args.final_only)
          item['conversion_s'] = time.perf_counter() - start
          package = work / (variant + '.mlpackage')
          model.save(str(package))
          ticker.stage = 'compilation'
          start = time.perf_counter()
          compiled = ct.models.utils.compile_model(str(package), destination_path=str(work / (variant + '.mlmodelc')))
          item.update(compilation_s=time.perf_counter() - start, mlpackage_path=str(package), compiled_path=compiled)
          ticker.stage = 'model_loading'
          start = time.perf_counter()
          model = ct.models.CompiledMLModel(compiled, compute_units=units)
          item['model_loading_s'] = time.perf_counter() - start
        models[variant] = model
        try:
          if variant == 'existing_fused':
            item['compute_plan'] = cm.inspect_compute_plan(model, work, variant, units)
          else:
            # Assignment evidence only; its availability never gates prediction.
            from coremltools.models.compute_plan import MLComputePlan
            plan = MLComputePlan.load_from_path(item['compiled_path'], compute_units=units)
            counts = {}
            for op in plan.model_structure.program.functions['main'].block.operations:
              usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
              device = type(usage.preferred_compute_device).__name__ if usage else 'Unknown'
              counts[device] = counts.get(device, 0) + 1
            item['compute_plan'] = dict(device_op_counts=counts, assignment_only=True)
        except Exception as exc:
          item['compute_plan_unavailable'] = repr(exc)
        timings, transfers = [], []
        ticker.stage = 'inference'
        for repeat in range(4):
          start = time.perf_counter()
          if variant == 'existing_fused':
            feed = dict(pair_act=cm._as_c_f32(z), pair_mask=cm._as_c_f32(mask), **weights)
          else:
            feed = dict(pair_act=cm._as_c_f32(nchw), pair_mask=cm._as_c_f32(mask4))
            if variant == 'nchw_runtime':
              feed.update(cp.nchw_weights(weights))
          transfers.append(time.perf_counter() - start)
          start = time.perf_counter()
          output = model.predict(feed)
          timings.append(time.perf_counter() - start)
        item.update(cold_predict_s=timings[0], warm_predict_s=timings[1:],
                    warm_median_s=float(np.median(timings[1:])),
                    python_feed_copy_s=transfers, device_transfers='included in predict; not separately instrumented')
        if variant == 'existing_fused':
          stages = {'pt': np.asarray(output['out'])}
        else:
          stages = {name: np.asarray(output['out' if name == 'pt' else name])[0].transpose(1, 2, 0)
                    for name in (('pt',) if args.final_only else cp.STAGES)}
        item['parity_vs_jax'] = {name: parity_metrics(ref[cp.STAGES.index(name)], value) for name, value in stages.items()}
        np.savez(work / (variant + '-stages.npz'), **stages)
        item['status'] = 'OBSERVED_NOT_ACCEPTED'
      except Exception as exc:
        item.update(status='UNSUPPORTED_OR_FAILED', error=repr(exc), failed_stage=ticker.stage)
      print('NATIVE_VARIANT_END ' + variant, flush=True)
      item['storage_after_variant'] = {p: shutil.disk_usage(p)._asdict() for p in ('/', str(work))}
      checkpoint()
    report['status'] = 'OBSERVED_NOT_ACCEPTED'
    return 0
  except Exception as exc:
    report.update(status='FAIL', error=repr(exc))
    raise
  finally:
    ticker.stop()
    report['thermal_state_end'] = thermal_state()
    report['peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report['storage_after'] = {p: shutil.disk_usage(p)._asdict() for p in ('/', str(work))}
    sys.stdout.flush()
    sys.stderr.flush()
    for stream in streams:
      stream.flush()
      stream.seek(0)
    report['native_ane_compile_failed_occurrences'] = sum(stream.read().count(b'ANECCompile() FAILED') for stream in streams)
    checkpoint()
    for fd, original in zip((1, 2), saved):
      os.dup2(original, fd)
      os.close(original)
    for stream in streams:
      stream.close()
    print(work / 'report.json', flush=True)


if __name__ == '__main__':
  raise SystemExit(main())
