"""Authentic complete MSA+OPM NCHW experiment, retaining all input rows."""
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


def jax_msa_function(*, extra=False, transformed=False):
  import haiku as hk
  import jax
  from alphafold.model import config, modules
  cfg = config.model_config('model_3_ptm')
  ec = cfg.model.embeddings_and_evoformer.evoformer
  gc = cfg.model.global_config
  def forward(msa, mask, pair):
    msa = msa + modules.MSARowAttentionWithPairBias(
        ec.msa_row_attention_with_pair_bias, gc, name='msa_row_attention_with_pair_bias')(
            msa, mask, pair, is_training=False)
    row = msa
    column = modules.MSAColumnGlobalAttention if extra else modules.MSAColumnAttention
    name = 'msa_column_global_attention' if extra else 'msa_column_attention'
    msa = msa + column(ec.msa_column_attention, gc, name=name)(msa, mask, is_training=False)
    col = msa
    msa = msa + modules.Transition(ec.msa_transition, gc, name='msa_transition')(msa, mask, is_training=False)
    pair = pair + modules.OuterProductMean(ec.outer_product_mean, gc,
        num_output_channel=pair.shape[-1], name='outer_product_mean')(msa, mask, is_training=False)
    return row, col, msa, pair
  function = hk.without_apply_rng(hk.transform(forward))
  return function if transformed else jax.jit(function.apply)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--units', choices=['CPU_AND_NE', 'CPU_AND_GPU', 'ALL'], required=True)
  parser.add_argument('--capture-file', required=True)
  parser.add_argument('--label', required=True)
  parser.add_argument('--extra', action='store_true')
  parser.add_argument('--row-chunk', type=int,
                      help='Independent row-attention batch chunks; retains every row/key.')
  parser.add_argument('--existing-only', action='store_true',
                      help='Measure the existing clustered MSA+OPM fused model separately.')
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
  from alphafold.model import data, macos_coreml as cm, macos_coreml_msa as mm
  ticker = HeartbeatTicker('preparing')
  ticker.start()
  saved = (os.dup(1), os.dup(2))
  streams = [open(work / name, 'w+b') for name in ('stdout.log', 'stderr.log')]
  for fd, stream in zip((1, 2), streams):
    os.dup2(stream.fileno(), fd)
  report = dict(status='RUNNING', compute_units=args.units, extra=args.extra,
                architecture='complete MSA row/column/transition/OPM; Pair follows separately',
                diagnostic_stage_outputs=not args.existing_only,
                timing_scope='Diagnostic subgraph predict; NCHW exports intermediate outputs, existing fused exports final outputs; not optimized full inference',
                production_adopted=False, compaction=False, results={},
                engineering_acceptance='NOT_VERIFIED', actual_ane_runtime_utilization='UNAVAILABLE',
                native_fallback_count='UNAVAILABLE', python_fallback_count=0, energy_power='UNAVAILABLE',
                storage_before={p: shutil.disk_usage(p)._asdict() for p in ('/', str(work))})
  report['source_sha256'] = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in
      ('alphafold/model/macos_coreml.py', 'alphafold/model/macos_coreml_pair.py',
       'alphafold/model/macos_coreml_msa.py', 'scripts/probe_complete_msa.py')}
  def checkpoint():
    temp = work / 'report.tmp'
    temp.write_text(json.dumps(report, indent=2))
    temp.replace(work / 'report.json')
  try:
    capture = Path(args.capture_file)
    captured = np.load(capture)
    msa, mask, pair = [np.array(captured[name], dtype=np.float32, copy=True) for name in ('msa_act', 'msa_mask', 'pair_act')]
    report.update(capture_path=str(capture), capture_sha256=hashlib.sha256(capture.read_bytes()).hexdigest(),
                  msa_shape=list(msa.shape), pair_shape=list(pair.shape), row_chunk=args.row_chunk)
    params = data.get_model_haiku_params('model_3_ptm', str(build / 'gfp_inputs'))
    prefix = 'alphafold/alphafold_iteration/evoformer/' + ('extra_msa_stack' if args.extra else 'evoformer_iteration')
    lp = cm._slice_layer_params(params, prefix, 0)
    weights = mm.flat_weights(lp, prefix, extra=args.extra)
    oracle_params = {name[len(prefix) + 1:]: value for name, value in lp.items() if name.startswith(prefix + '/')}
    ticker.stage = 'compilation'
    start = time.perf_counter()
    oracle = jax_msa_function(extra=args.extra)
    ref = tuple(np.asarray(a) for a in oracle(oracle_params, msa, mask, pair))
    report['jax_compile_and_cold_s'] = time.perf_counter() - start
    start = time.perf_counter()
    ref = tuple(np.asarray(a) for a in oracle(oracle_params, msa, mask, pair))
    report['jax_warm_s'] = time.perf_counter() - start
    units = getattr(ct.ComputeUnit, args.units)
    if args.extra and args.existing_only:
      raise ValueError('Existing extra runtime is chunked and includes Pair; use full-model comparison')
    variants = ('existing_fused',) if args.existing_only else ('nchw_runtime', 'nchw_constant')
    for variant in variants:
      item = report['results'][variant] = dict(status='FAIL')
      print('NATIVE_VARIANT_BEGIN ' + variant, flush=True)
      try:
        ticker.stage = 'conversion'
        start = time.perf_counter()
        if variant == 'existing_fused':
          model = cm.build_parameterized_msa_opm_coreml(msa.shape[0], msa.shape[1], compute_units=units)
          item['conversion_compile_load_s'] = time.perf_counter() - start
          try:
            item['compute_plan'] = cm.inspect_compute_plan(model, work, variant, units)
          except Exception as exc:
            item['compute_plan_unavailable'] = repr(exc)
          compiled = model.get_compiled_model_path()
        else:
          model = mm.build_msa_opm_nchw(msa.shape[0], msa.shape[1], weights,
              extra=args.extra, row_chunk=args.row_chunk, runtime_weights=variant == 'nchw_runtime', compute_units=units, skip_model_load=True)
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
        if variant != 'existing_fused':
          try:
            from coremltools.models.compute_plan import MLComputePlan
            plan = MLComputePlan.load_from_path(compiled, compute_units=units)
            counts = {}
            for op in plan.model_structure.program.functions['main'].block.operations:
              usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
              device = type(usage.preferred_compute_device).__name__ if usage else 'Unknown'
              counts[device] = counts.get(device, 0) + 1
            item['compute_plan'] = dict(device_op_counts=counts, assignment_only=True)
          except Exception as exc:
            item['compute_plan_unavailable'] = repr(exc)
        timings, copies = [], []
        ticker.stage = 'inference'
        for repeat in range(4):
          start = time.perf_counter()
          if variant == 'existing_fused':
            feed = dict(msa_act=cm._as_c_f32(msa), msa_mask=cm._as_c_f32(mask), pair_act=cm._as_c_f32(pair))
            feed.update({k:v for k,v in weights.items() if k not in ('op_o_w','op_o_b')})
            feed.update(op_ow=weights['op_o_w'], op_ob=weights['op_o_b'].reshape(1,1,-1))
          else:
            feed = dict(msa_act=np.array(msa.transpose(2, 0, 1)[None], order='C', copy=True),
                        msa_mask=np.array(mask[None, None], copy=True),
                        pair_act=np.array(pair.transpose(2, 0, 1)[None], order='C', copy=True))
          if variant == 'nchw_runtime':
            from alphafold.model.macos_coreml_pair import nchw_weights
            feed.update(nchw_weights(weights))
          copies.append(time.perf_counter() - start)
          start = time.perf_counter()
          output = model.predict(feed)
          timings.append(time.perf_counter() - start)
        names = ('msa_out', 'pair_out') if variant == 'existing_fused' else ('row_out', 'col_out', 'msa_out', 'pair_out')
        reference = ref[-2:] if variant == 'existing_fused' else ref
        result_arrays = output if variant == 'existing_fused' else {k:v[0].transpose(1,2,0) for k,v in output.items()}
        item.update(cold_predict_s=timings[0], warm_predict_s=timings[1:],
                    warm_median_s=float(np.median(timings[1:])), python_feed_copy_s=copies,
                    device_transfers='included in predict; not separately instrumented',
                    parity_vs_jax={name: parity_metrics(expected, result_arrays[name])
                                   for name, expected in zip(names, reference)}, status='OBSERVED_NOT_ACCEPTED')
        np.savez(work / (variant + '-outputs.npz'), **output)
        del model, output, result_arrays
      except Exception as exc:
        item.update(status='UNSUPPORTED_OR_FAILED', error=repr(exc), failed_stage=ticker.stage)
      print('NATIVE_VARIANT_END ' + variant, flush=True)
      checkpoint()
    report['status'] = 'OBSERVED_NOT_ACCEPTED'
    return 0
  except Exception as exc:
    report.update(status='FAIL', error=repr(exc))
    raise
  finally:
    ticker.stop()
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
