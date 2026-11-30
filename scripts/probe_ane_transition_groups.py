"""Authentic-tensor NCHW convolution projection residency microbenchmark.

Runs 4/8/12 pretrained pair-transition residuals, with channel normalization
and 1x1 convolutions. This is an isolated projection experiment: intervening
attention/multiplication operations are not represented, so these groups MUST
NOT replace Evoformer blocks or be called full-model acceleration evidence.
Runtime convolution weights may be unsupported on ANE; retain actual errors.
"""
import argparse
import json
import os
from pathlib import Path
import resource
import sys
import time
import shutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--units', choices=['CPU_AND_NE', 'CPU_AND_GPU', 'ALL'], required=True)
  parser.add_argument('--layers', type=int, choices=[4, 8, 12], required=True)
  parser.add_argument('--capture-dir', required=True)
  parser.add_argument('--label', help='Fresh output directory for diagnostics and retries.')
  args = parser.parse_args()
  build = Path(os.environ['LOOP_BUILD_ROOT'])
  work = build / (args.label or f'ane-transition-{args.layers}-{args.units}')
  work.mkdir(exist_ok=True)
  for key, name in (('TMPDIR', 'tmp'), ('TMP', 'tmp'), ('TEMP', 'tmp'),
                    ('XDG_CACHE_HOME', 'cache'), ('MPLCONFIGDIR', 'matplotlib')):
    path = build / name
    path.mkdir(exist_ok=True)
    os.environ[key] = str(path)
  from scripts.benchmark_macos_gfp_scale import HeartbeatTicker, parity_metrics
  import coremltools as ct
  import numpy as np
  from alphafold.model import data, macos_coreml as cm
  mb = cm.mb
  ticker = HeartbeatTicker('model_loading')
  ticker.start()
  saved = (os.dup(1), os.dup(2))
  streams = [open(work / name, 'wb') for name in ('stdout.log', 'stderr.log')]
  for fd, log in zip((1, 2), streams):
    os.dup2(log.fileno(), fd)
  report = dict(status='FAIL', layers=args.layers, compute_units=args.units,
                microbenchmark_only=True, full_evoformer_group=False,
                actual_ane_runtime_utilization='UNAVAILABLE', energy_power='UNAVAILABLE',
                engineering_acceptance='NOT_VERIFIED', results={},
                storage_before={p: shutil.disk_usage(p)._asdict() for p in ('/', str(work))})
  try:
    params = data.get_model_haiku_params('model_3_ptm', str(build / 'gfp_inputs'))
    prefix = 'alphafold/alphafold_iteration/evoformer/evoformer_iteration/pair_transition'
    pair = np.load(Path(args.capture_dir) / 'first-evoformer-tensors.npz')['pair_act']
    x = np.ascontiguousarray(pair.transpose(2, 0, 1)[None], dtype=np.float32)
    units = getattr(ct.ComputeUnit, args.units)
    weights = []
    for layer in range(args.layers):
      ln, t1, t2 = [params[prefix + '/' + name] for name in
                     ('input_layer_norm', 'transition1', 'transition2')]
      weights.append([np.asarray(ln['scale'][layer]).reshape(1, -1, 1, 1),
                      np.asarray(ln['offset'][layer]).reshape(1, -1, 1, 1),
                      np.ascontiguousarray(np.asarray(t1['weights'][layer]).T[:, :, None, None]),
                      np.asarray(t1['bias'][layer]),
                      np.ascontiguousarray(np.asarray(t2['weights'][layer]).T[:, :, None, None]),
                      np.asarray(t2['bias'][layer])])
    def transition(a, values):
      scale, offset, w1, b1, w2, b2 = values
      norm = cm._layer_norm_nchw(a, scale, offset)
      hidden = mb.relu(x=mb.conv(x=norm, weight=w1, bias=b1))
      return mb.add(x=a, y=mb.conv(x=hidden, weight=w2, bias=b2))
    @mb.program(input_specs=[mb.TensorSpec(shape=x.shape, dtype=cm.types.fp32)],
                opset_version=ct.target.macOS15)
    def constant(x):
      a = x
      for values in weights:
        a = transition(a, values)
      return mb.identity(x=a, name='out')
    specs = [mb.TensorSpec(shape=x.shape, dtype=cm.types.fp32)] + [
        mb.TensorSpec(shape=w.shape, dtype=cm.types.fp32) for w in weights[0]]
    @mb.program(input_specs=specs, opset_version=ct.target.macOS15)
    def runtime(x, scale, offset, w1, b1, w2, b2):
      return mb.identity(x=transition(x, [scale, offset, w1, b1, w2, b2]), name='out')
    models = {}
    outputs = {}
    for name, program in (('runtime_reusable', runtime), ('constant_group', constant)):
      item = {}
      report['results'][name] = item
      try:
        ticker.stage = 'compilation'
        start = time.perf_counter()
        model = ct.convert(program, convert_to='mlprogram',
                           minimum_deployment_target=ct.target.macOS15,
                           compute_units=units, compute_precision=ct.precision.FLOAT16)
        models[name] = model
        item['prepare_s'] = time.perf_counter() - start
        try:
          item['compute_plan'] = cm.inspect_compute_plan(model, work, name, units)
        except Exception as exc:
          item['compute_plan_unavailable'] = repr(exc)
        ticker.stage = 'inference'
        timings = []
        for repeat in range(4):
          start = time.perf_counter()
          a = x
          if name == 'constant_group':
            a = model.predict({'x': x})['out']
          else:
            for values in weights:
              # np.asarray(JAX) exposes read-only buffers. The native binding's
              # mutable_data conversion requires owned writable input arrays.
              feed = {k: np.array(v, dtype=np.float32, order='C', copy=True)
                      for k, v in zip(('scale', 'offset', 'w1', 'b1', 'w2', 'b2'), values)}
              feed['x'] = np.ascontiguousarray(a)
              a = model.predict(feed)['out']
          timings.append(time.perf_counter() - start)
        outputs[name] = a
        np.save(work / (name + '.npy'), a)
        item.update(status='OBSERVED', cold_s=timings[0], warm_s=timings[1:],
                    warm_median_s=float(np.median(timings[1:])))
      except Exception as exc:
        item.update(status='UNSUPPORTED_OR_FAILED', error=repr(exc))
    if len(outputs) == 2:
      report['constant_vs_runtime'] = parity_metrics(outputs['runtime_reusable'], outputs['constant_group'])
    report['status'] = 'OBSERVED_NOT_ACCEPTED'
    return 0
  finally:
    ticker.stop()
    report['peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report['storage_after'] = {p: shutil.disk_usage(p)._asdict() for p in ('/', str(work))}
    (work / 'report.json').write_text(json.dumps(report, indent=2))
    sys.stdout.flush()
    sys.stderr.flush()
    for fd, original in zip((1, 2), saved):
      os.dup2(original, fd)
      os.close(original)
    for log in streams:
      log.close()
    print(work / 'report.json')


if __name__ == '__main__':
  raise SystemExit(main())
