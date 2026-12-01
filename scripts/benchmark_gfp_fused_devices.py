"""Measure shared fused models on captured pretrained GFP tensors.

Compute plans describe assignment, not measured ANE utilization. Each invocation
uses one compute-unit selection and must run in an isolated process.
"""
import argparse
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--units', choices=['CPU_AND_NE', 'CPU_AND_GPU', 'ALL'], required=True)
  parser.add_argument('--capture-dir', required=True)
  args = parser.parse_args()
  build = Path(os.environ['LOOP_BUILD_ROOT'])
  for key in ('TMPDIR', 'TMP', 'TEMP'):
    os.environ[key] = str(build / 'tmp')
  (build / 'tmp').mkdir(exist_ok=True)
  import numpy as np
  from scripts.benchmark_macos_gfp_scale import HeartbeatTicker, parity_metrics
  from alphafold.model import data, macos_coreml
  work = build / ('gfp-fused-' + args.units)
  work.mkdir(exist_ok=True)
  report = dict(compute_units=args.units, input_source=args.capture_dir,
      engineering_acceptance='NOT_VERIFIED', actual_ane_runtime_telemetry='UNAVAILABLE',
      storage_before={p: shutil.disk_usage(p)._asdict() for p in ('/', str(build))})
  stderr_log = open(work / 'native-stderr.log', 'ab')
  stdout_log = open(work / 'native-stdout.log', 'ab')
  saved_stderr = os.dup(2)
  saved_stdout = os.dup(1)
  os.dup2(stderr_log.fileno(), 2)
  os.dup2(stdout_log.fileno(), 1)
  rt = None
  ticker = HeartbeatTicker('model_loading')
  ticker.start()
  try:
    captured = np.load(Path(args.capture_dir) / 'first-evoformer-tensors.npz')
    params = data.get_model_haiku_params('model_3_ptm', str(build / 'gfp_inputs'))
    msa, mask, pair, pair_mask = [captured[k] for k in
                                 ('msa_act', 'msa_mask', 'pair_act', 'pair_mask')]
    rt = macos_coreml.CoreMLHybridRuntime(
        precision='fp16', compute_units=args.units,
        enabled_subgraphs=('evoformer_block_fused',), work_dir=work)
    ticker.stage = 'compilation'
    start = time.perf_counter()
    rt.prepare(params, num_res=pair.shape[0], num_seq=msa.shape[0],
               num_evoformer_blocks=1)
    report.update(prepare_s=time.perf_counter() - start, compile_stats=rt.compile_stats,
                  compute_plans=rt.compute_plans)
    prefix = 'alphafold/alphafold_iteration/evoformer/evoformer_iteration'
    if not rt.has_fused_evoformer_block(prefix, msa.shape, pair.shape):
      raise RuntimeError('Requested fused model was unavailable; no silent fallback in device probe')
    ticker.stage = 'inference'
    timings = []
    for _ in range(4):
      start = time.perf_counter()
      result = rt.run_evoformer_block_fused(prefix, 0, msa, mask, pair, pair_mask)
      timings.append(time.perf_counter() - start)
    report.update(cold_s=timings[0], warm_s=timings[1:],
        warm_median_s=float(np.median(timings[1:])),
        msa_parity_vs_captured_gpu=parity_metrics(captured['msa_out'], result[0]),
        pair_parity_vs_captured_gpu=parity_metrics(captured['pair_out'], result[1]),
        call_counts=rt.call_counts, fallback_counts=rt.fallback_counts,
        status='OBSERVED_NOT_ACCEPTED')
    return 0
  except Exception as exc:
    report.update(status='FAIL', error=repr(exc))
    raise
  finally:
    ticker.stop()
    if rt:
      rt.close()
    report['peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report['storage_after'] = {p: shutil.disk_usage(p)._asdict() for p in ('/', str(build))}
    target = work / 'report.json'
    target.write_text(json.dumps(report, indent=2))
    sys.stderr.flush()
    sys.stdout.flush()
    os.dup2(saved_stderr, 2)
    os.dup2(saved_stdout, 1)
    os.close(saved_stderr)
    os.close(saved_stdout)
    stderr_log.close()
    stdout_log.close()
    print(target, flush=True)


if __name__ == '__main__':
  raise SystemExit(main())
