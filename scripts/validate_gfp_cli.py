"""Run the actual run_alphafold.py entry point on authentic task-local GFP inputs.

The entry point runs in this process via runpy, retaining the original Controller
process group. No subprocess, altered model architecture, or synthetic input is
used. The harness sets task-local scratch, retains native streams and writes a
heartbeat and evidence report. It does not establish independent acceptance.
"""
import json
import argparse
import os
from pathlib import Path
import pickle
import resource
import runpy
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--label', default='full-gfp-cli')
  parser.add_argument('--compact-main-msa', action='store_true')
  args = parser.parse_args()
  build = Path(os.environ['LOOP_BUILD_ROOT'])
  for key, name in (('TMPDIR', 'tmp'), ('TMP', 'tmp'), ('TEMP', 'tmp'),
                    ('XDG_CACHE_HOME', 'cache'), ('MPLCONFIGDIR', 'matplotlib')):
    path = build / name
    path.mkdir(exist_ok=True)
    os.environ[key] = str(path)
  os.environ.setdefault('MPLBACKEND', 'Agg')
  from scripts.benchmark_macos_gfp_scale import HeartbeatTicker
  import numpy as np
  inputs = build / 'gfp_inputs'
  output = build / args.label
  target = output / 'gfp'
  msa_dir = target / 'msas'
  msa_dir.mkdir(parents=True, exist_ok=True)
  shutil.copyfile(inputs / 'uniref.a3m', msa_dir / 'msa.a3m')
  argv = [str(ROOT / 'run_alphafold.py'),
          '--fasta_paths=' + str(inputs / 'gfp.fasta'),
          '--data_dir=' + str(inputs), '--output_dir=' + str(output),
          '--model_preset=monomer_ptm', '--models_to_run=model_3_ptm',
          '--random_seed=42', '--use_precomputed_msas=true', '--use_templates=false',
          '--sequential_model_loading=true', '--subbatch_size=16',
          '--use_coreml=true', '--coreml_precision=fp16',
          '--coreml_compute_units=CPU_AND_GPU', '--use_gpu_relax=false',
          '--models_to_relax=all']
  if args.compact_main_msa:
    argv.append('--coreml_compact_main_msa=true')
  report = dict(argv=argv, entrypoint_execution='runpy.run_path(run_alphafold.py, run_name=__main__)',
      engineering_acceptance='NOT_VERIFIED',
      storage_before={p: shutil.disk_usage(p)._asdict() for p in ('/', str(build))})
  logs = [open(output / name, 'wb') for name in ('stdout.log', 'stderr.log')]
  original = (os.dup(1), os.dup(2))
  for fd, log in zip((1, 2), logs):
    os.dup2(log.fileno(), fd)
  ticker = HeartbeatTicker('inference')
  ticker.start()
  start = time.perf_counter()
  previous_argv = sys.argv
  exit_code = None
  from alphafold.model import macos_coreml
  original_close = macos_coreml.CoreMLHybridRuntime.close
  def capture_close(runtime):
    if runtime.compaction_counts.get('executed'):
      report['compact_runtime'] = dict(counts=dict(runtime.compaction_counts),
          compile_stats=runtime.compile_stats, fallback_counts=dict(runtime.fallback_counts))
    return original_close(runtime)
  macos_coreml.CoreMLHybridRuntime.close = capture_close
  try:
    sys.argv = argv
    try:
      runpy.run_path(str(ROOT / 'run_alphafold.py'), run_name='__main__')
      exit_code = 0
    except SystemExit as exc:
      exit_code = 0 if exc.code is None else exc.code
    report['entrypoint_exit_code'] = exit_code
    if exit_code != 0:
      raise RuntimeError(f'Full CLI exit code {exit_code}')
    report['timings'] = json.loads((target / 'timings.json').read_text())
    report['relax_metrics'] = json.loads((target / 'relax_metrics.json').read_text())
    with (target / 'result_model_3_ptm_pred_0.pkl').open('rb') as src:
      prediction = pickle.load(src)
    report['mean_plddt'] = float(np.mean(prediction['plddt']))
    from alphafold.common import protein
    from scripts.prepare_gfp_inputs import GFP
    relaxed_path = target / 'relaxed_model_3_ptm_pred_0.pdb'
    prot = protein.from_pdb_string(relaxed_path.read_text())
    from alphafold.common import residue_constants
    sequence = ''.join(residue_constants.restypes[i] for i in prot.aatype)
    metrics = report['relax_metrics']['model_3_ptm_pred_0']
    gates = dict(cli_exit_zero=exit_code == 0, relaxed_pdb_present=relaxed_path.exists(),
                 relaxed_sequence_matches_owner=sequence == GFP,
                 zero_relax_remaining_violations=metrics['remaining_violations_count'] == 0,
                 all_238_residues=len(prot.aatype) == 238)
    if args.compact_main_msa:
      compact = report.get('compact_runtime', {})
      gates['compact_main_msa_executed'] = compact.get('counts', {}).get('executed', 0) > 0
      gates['no_python_fallback'] = not compact.get('fallback_counts', {'missing': 1})
    report.update(gates=gates, status='PASS' if all(gates.values()) else 'FAIL')
    return 0 if all(gates.values()) else 1
  except Exception as exc:
    report.update(status='FAIL', error=repr(exc), entrypoint_exit_code=exit_code)
    raise
  finally:
    macos_coreml.CoreMLHybridRuntime.close = original_close
    sys.argv = previous_argv
    ticker.stop()
    report.update(full_cli_s=time.perf_counter() - start,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        storage_after={p: shutil.disk_usage(p)._asdict() for p in ('/', str(build))})
    sys.stdout.flush()
    sys.stderr.flush()
    for fd, saved in zip((1, 2), original):
      os.dup2(saved, fd)
      os.close(saved)
    for log in logs:
      log.close()
    (output / 'report.json').write_text(json.dumps(report, indent=2))
    print(output / 'report.json', flush=True)


if __name__ == '__main__':
  raise SystemExit(main())
