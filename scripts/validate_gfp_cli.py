"""Run the actual run_alphafold.py entry point on authentic task-local GFP inputs.

The entry point runs in this process via runpy, retaining the original Controller
process group. No subprocess, altered model architecture, or synthetic input is
used. The harness sets task-local scratch, retains native streams and writes a
heartbeat and evidence report. It does not establish independent acceptance.
"""
import json
import hashlib
import importlib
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
from scripts.direct_process import native_streams, run_entrypoint, failure_status


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--label', default='full-gfp-cli')
  parser.add_argument('--compact-main-msa', action='store_true')
  parser.add_argument('--experimental-ane-main-stack', action='store_true')
  parser.add_argument('--native-fp16-bridge', action='store_true')
  parser.add_argument('--native-main', action='store_true')
  parser.add_argument('--input-receipt', type=Path,
      help='Retained authenticated homolog acquisition report; requires --target-name')
  parser.add_argument('--target-name')
  parser.add_argument('--cache-work-dir', type=Path)
  parser.add_argument('--fasta', type=Path, help='User FASTA; requires --msa')
  parser.add_argument('--msa', type=Path, help='User precomputed A3M; requires --fasta')
  args = parser.parse_args()
  from scripts.cleanroom_environment import configure
  build, dependency = configure()
  bridge = None
  if args.native_fp16_bridge or args.native_main:
    from alphafold.model.macos_coreml_stack_builder import enable_native_fp16_bridge, bridge_build_root
    bridge = enable_native_fp16_bridge(bridge_build_root(), native_main=args.native_main)
  for key, name in (('TMPDIR', 'tmp'), ('TMP', 'tmp'), ('TEMP', 'tmp'),
                    ('XDG_CACHE_HOME', 'cache'), ('MPLCONFIGDIR', 'matplotlib')):
    path = build / name
    path.mkdir(exist_ok=True)
    os.environ[key] = str(path)
  os.environ.setdefault('MPLBACKEND', 'Agg')
  from scripts.benchmark_macos_gfp_scale import HeartbeatTicker
  import numpy as np
  inputs = build / 'gfp_inputs'
  from scripts.prepare_gfp_inputs import GFP
  expected_sequence=GFP;target_name='gfp';fasta=inputs/'gfp.fasta';msa_path=inputs/'uniref.a3m'
  input_provenance=None
  if args.input_receipt is not None:
    if not args.target_name:raise ValueError('--input-receipt requires --target-name')
    receipt=json.loads(args.input_receipt.read_text());item=receipt['targets'][args.target_name]
    if item['status']!='AVAILABLE':raise ValueError('Authentic homolog input unavailable')
    target_name=args.target_name;msa_path=Path(item['msa_path'])
    fasta=args.input_receipt.parent/(target_name+'.fasta')
    expected_sequence=''.join(s.strip() for s in fasta.read_text().splitlines() if not s.startswith('>')).upper()
    if hashlib.sha256(expected_sequence.encode()).hexdigest()!=item['sequence_sha256']:
      raise ValueError('Authenticated sequence changed')
    input_provenance=dict(receipt=str(args.input_receipt),sha256=hashlib.sha256(args.input_receipt.read_bytes()).hexdigest(),target=item)
  elif args.target_name:raise ValueError('--target-name requires --input-receipt')
  if args.fasta or args.msa:
    if not (args.fasta and args.msa) or args.input_receipt:
      raise ValueError('Supply both --fasta and --msa, without --input-receipt')
    fasta=args.fasta.resolve();msa_path=args.msa.resolve();target_name=fasta.stem
    expected_sequence=''.join(s.strip() for s in fasta.read_text().splitlines() if not s.startswith('>')).upper()
    if sum(s.startswith('>') for s in fasta.read_text().splitlines())!=1:
      raise ValueError('This template-free monomer launcher requires one FASTA sequence')
    item=dict(msa_sha256=hashlib.sha256(msa_path.read_bytes()).hexdigest())
    input_provenance=dict(kind='explicit user inputs',fasta=str(fasta),msa=str(msa_path),
        fasta_sha256=hashlib.sha256(fasta.read_bytes()).hexdigest(),**item)
  nres=len(expected_sequence)
  output = build / args.label
  if output.exists():
    raise ValueError('Output already exists; choose a new --label to preserve evidence')
  output.mkdir(exist_ok=False)
  target = output / target_name
  msa_dir = target / 'msas'
  msa_dir.mkdir(parents=True, exist_ok=True)
  msa_hash = hashlib.sha256(msa_path.read_bytes()).hexdigest()
  expected_msa_hash=item['msa_sha256'] if input_provenance else '880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94'
  if msa_hash != expected_msa_hash:
    raise ValueError('Retained authentic UniRef input changed')
  shutil.copyfile(msa_path, msa_dir / 'msa.a3m')
  argv = [str(ROOT / 'run_alphafold.py'),
          '--fasta_paths=' + str(fasta),
          '--data_dir=' + str(inputs), '--output_dir=' + str(output),
          '--model_preset=monomer_ptm', '--models_to_run=model_3_ptm',
          '--random_seed=42', '--use_precomputed_msas=true', '--use_templates=false',
          '--sequential_model_loading=true', '--subbatch_size=16',
          '--use_coreml=true', '--coreml_precision=fp16',
          '--coreml_compute_units=CPU_AND_GPU', '--use_gpu_relax=false',
          '--models_to_relax=best']
  if args.compact_main_msa:
    argv.append('--coreml_compact_main_msa=true')
  if args.experimental_ane_main_stack:
    argv.append('--coreml_experimental_ane_main_stack=true')
  if args.native_main:
    argv.append('--coreml_experimental_native_main=true')
  report = dict(argv=argv, entrypoint_execution='runpy.run_path(run_alphafold.py, run_name=__main__)',
      target_name=target_name,sequence_length=nres,input_provenance=input_provenance,
      actual_ane_utilization='UNMEASURED',native_internal_fallback='UNMEASURED',energy='UNMEASURED',
      experimental_bridge=bridge,
      msa_sha256=msa_hash,
      engineering_acceptance='NOT_VERIFIED',
      storage_before={p: shutil.disk_usage(p)._asdict() for p in ('/', str(build))})
  report['weights_sha256']=hashlib.sha256((inputs/'params/params_model_3_ptm.npz').read_bytes()).hexdigest()
  if report['weights_sha256']!='b53a724294cdd46a45d530b306bced8e429ffee74a4f9a2a897551b30966c415':
    raise ValueError('Official model weights changed')
  source_paths = sorted((ROOT/'alphafold').rglob('*.py')) + sorted((ROOT/'scripts').glob('*.py')) + [ROOT/'run_alphafold.py']
  source_hashes = lambda: {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
  report['source_sha256'] = source_hashes()
  from scripts.native_thermal import thermal_state
  report['thermal_state_start'] = thermal_state()
  streams = native_streams(output)
  streams.__enter__()
  ticker = HeartbeatTicker('inference')
  ticker.start()
  start = time.perf_counter()
  previous_argv = sys.argv
  exit_code = None
  from alphafold.model import macos_coreml
  report['import_origins']={name:str(Path(importlib.import_module(name).__file__).resolve())
      for name in ('numpy','jax','jaxlib','haiku','tensorflow','coremltools','coremltools.libcoremlpython','openmm','pdbfixer','alphafold.model.macos_coreml')}
  report['sys_prefix']=sys.prefix
  report['sys_path']=list(sys.path)
  report['temporary_paths']={key:os.environ.get(key) for key in ('TMPDIR','TMP','TEMP','XDG_CACHE_HOME','CLANG_MODULE_CACHE_PATH','SWIFT_MODULECACHE_PATH')}
  report['apple_managed_writes']='Core ML/Apple internal caches are outside task control; complete write locations UNMEASURED. No historical compiled models selected.'
  from alphafold.model.model import RunModel
  original_features = RunModel.process_features
  def capture_features(runner, raw, random_seed):
    result = original_features(runner, raw, random_seed)
    report['processed_features'] = dict(
        raw_unique_msa_rows=int(raw['msa'].shape[0]), random_seed=random_seed,
        num_recycle=int(runner.config.model.num_recycle),
        masks={name:dict(shape=list(np.asarray(result[name]).shape),
            active_rows=[int(np.any(m!=0,axis=-1).sum()) for m in
                np.asarray(result[name]).reshape((-1,*result[name].shape[-2:]))])
            for name in ('msa_mask','extra_msa_mask')})
    return result
  RunModel.process_features = capture_features
  original_close = macos_coreml.CoreMLHybridRuntime.close
  original_init=macos_coreml.CoreMLHybridRuntime.__init__
  def capture_init(runtime,*a,**kw):
    if args.cache_work_dir is not None:
      if not args.cache_work_dir.resolve().is_relative_to(build.resolve()):raise ValueError('Cache must be task-local')
      kw['work_dir']=args.cache_work_dir
    return original_init(runtime,*a,**kw)
  macos_coreml.CoreMLHybridRuntime.__init__=capture_init
  def capture_close(runtime):
    if runtime.surgical_main_stack is not None:
      report['surgical_main_stack'] = runtime.surgical_main_stack.report()
    if runtime.compile_stats:
      report['runtime'] = dict(compile_stats=runtime.compile_stats,
          fallback_counts=dict(runtime.fallback_counts), compute_plans=runtime.compute_plans)
    if runtime.compaction_counts.get('executed'):
      report['compact_runtime'] = dict(counts=dict(runtime.compaction_counts),
          compile_stats=runtime.compile_stats, fallback_counts=dict(runtime.fallback_counts))
    result = original_close(runtime)
    report['runtime_close_completed'] = True
    return result
  macos_coreml.CoreMLHybridRuntime.close = capture_close
  from alphafold.relax.relax import AmberRelaxation
  original_relax = AmberRelaxation.process
  def capture_relax(relaxer, **kwargs):
    ticker.stage = 'other'
    result = original_relax(relaxer, **kwargs)
    report['amber_debug'] = {k: float(v) for k,v in result[1].items()}
    report['amber_use_gpu'] = relaxer._use_gpu
    return result
  AmberRelaxation.process = capture_relax
  try:
    sys.argv = argv
    exit_code = run_entrypoint(ROOT / 'run_alphafold.py')
    report['entrypoint_exit_code'] = exit_code
    if exit_code != 0:
      report.update(status=failure_status(exit_code), gates={})
      if exit_code == 75: report['gates']['typed_resource_exit'] = True
      if exit_code == 65: report['gates']['typed_numerical_exit'] = True
      return exit_code
    report['timings'] = json.loads((target / 'timings.json').read_text())
    report['relax_metrics'] = json.loads((target / 'relax_metrics.json').read_text())
    with (target / 'result_model_3_ptm_pred_0.pkl').open('rb') as src:
      prediction = pickle.load(src)
    report['mean_plddt'] = float(np.mean(prediction['plddt']))
    report['ptm'] = float(prediction['ptm'])
    from alphafold.common import protein
    relaxed_path = target / 'relaxed_model_3_ptm_pred_0.pdb'
    prot = protein.from_pdb_string(relaxed_path.read_text())
    from alphafold.common import residue_constants
    sequence = ''.join(residue_constants.restypes[i] for i in prot.aatype)
    metrics = report['relax_metrics']['model_3_ptm_pred_0']
    gates = dict(cli_exit_zero=exit_code == 0, relaxed_pdb_present=relaxed_path.exists(),
                 finite_prediction=all(np.isfinite(np.asarray(prediction[k])).all() for k in ('plddt','ptm')) and np.isfinite(prediction['structure_module']['final_atom_positions']).all().item(),
                 verified_reused_dependency_origins=all(Path(path).resolve().is_relative_to(dependency.resolve()) or (bridge is not None and Path(path).resolve().is_relative_to(Path(bridge['binary']).resolve().parent)) for name,path in report['import_origins'].items() if not name.startswith('alphafold.')),
                 current_project_origin=Path(report['import_origins']['alphafold.model.macos_coreml']).is_relative_to(ROOT),
                 relaxed_sequence_matches_owner=sequence == expected_sequence,
                 zero_relax_remaining_violations=metrics['remaining_violations_count'] == 0,
                 complete_residue_coverage=len(prot.aatype) == nres)
    if args.compact_main_msa:
      compact = report.get('compact_runtime', {})
      if not args.experimental_ane_main_stack:
        gates['compact_main_msa_executed'] = compact.get('counts', {}).get('executed', 0) > 0
      gates['no_python_fallback'] = not report.get('runtime', {}).get('fallback_counts', {'missing': 1})
    if args.experimental_ane_main_stack:
      stack = report.get('surgical_main_stack', {})
      gates['all_48_by_4_layers'] = stack.get('executed_layers') == 192
      gates['no_stack_fallbacks'] = stack.get('fallbacks') == []
      preparation = report['runtime']['compile_stats'].get('experimental_main_stack', {})
      stages = preparation.get('models', [])
      msa = next((s for s in stages if s['stage']=='msa'), {})
      gates['msa_typed_ops_prefer_ne'] = set(msa.get('typed_device_op_counts', {})) == {'MLNeuralEngineComputeDevice'}
      gates['three_on_demand_models'] = [s['stage'] for s in stages] == ['row_col','msa','opm_pair']
      if args.native_fp16_bridge:
        gates['verified_fp16_runtime_contract'] = preparation.get('verified_fp16_bridge') is True
      if args.native_main:
        from alphafold.model.macos_coreml_stack_builder import _native_main_bridge_hash
        gates['native_loop'] = stack.get('native_loop') is True
        gates['four_native_calls'] = stack.get('calls') == 4
        passes = stack.get('native_timings', [])
        gates['576_backing_matches'] = (len(passes) == 4 and all(
            p.get('backing_matches') == 144 and len(p.get('stage_s', [])) == 144 for p in passes))
        gates['seven_msa_ops_prefer_ne'] = msa.get('typed_device_op_counts') == {'MLNeuralEngineComputeDevice': 7}
        gates['rank1_bridge_exact'] = preparation.get('bridge', {}).get('sha256') == _native_main_bridge_hash(bridge_build_root())
        gates['rank1_configuration'] = (preparation.get('msa_lowering') == 'folded' and
            preparation.get('strip_unused_inputs') is True and preparation.get('optimization_hints') is True and
            preparation.get('allowLowPrecisionAccumulationOnGPU') is False and
            preparation.get('output_backings') == 'two-slot IOSurface')
    required = ['unrelaxed_model_3_ptm_pred_0.pdb', 'relaxed_model_3_ptm_pred_0.pdb',
        'ranked_0.pdb', 'ranking_debug.json', 'timings.json', 'relax_metrics.json',
        'confidence_model_3_ptm_pred_0.json', 'pae_model_3_ptm_pred_0.json',
        'unrelaxed_model_3_ptm_pred_0.cif', 'relaxed_model_3_ptm_pred_0.cif', 'ranked_0.cif']
    report['standard_outputs'] = {n: (target/n).is_file() and (target/n).stat().st_size>0 for n in required}
    gates['standard_outputs_present'] = all(report['standard_outputs'].values())
    for name in required:
      if name.endswith('.json'):
        json.loads((target/name).read_text())
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict
    gates['mmcif_atom_coordinates_present'] = all(
        len(MMCIF2Dict(str(target/name)).get('_atom_site.Cartn_x', []))>0
        for name in required if name.endswith('.cif'))
    gates['best_ranked_is_relaxed'] = (target/'ranked_0.pdb').read_bytes() == relaxed_path.read_bytes()
    energy = report.get('amber_debug', {})
    gates['amber_finite_decreasing_energy'] = (bool(energy) and
        all(np.isfinite(v) for v in energy.values()) and
        energy['final_energy'] <= energy['initial_energy'])
    gates['amber_cpu'] = report.get('amber_use_gpu') is False
    processed = report['processed_features']
    gates['matched_full_settings'] = ((input_provenance is not None or processed['raw_unique_msa_rows']==341) and
        processed['random_seed']==42 and processed['num_recycle']==3 and
        processed['masks']['msa_mask']['shape'][-2:]==[512,nres] and
        processed['masks']['extra_msa_mask']['shape'][-2:]==[5120,nres])
    report.update(gates=gates, status='PASS' if all(gates.values()) else 'FAIL')
    return 0 if all(gates.values()) else 1
  except Exception as exc:
    report.update(status='FAIL', error=repr(exc), entrypoint_exit_code=exit_code)
    raise
  finally:
    macos_coreml.CoreMLHybridRuntime.close = original_close
    macos_coreml.CoreMLHybridRuntime.__init__=original_init
    RunModel.process_features = original_features
    AmberRelaxation.process = original_relax
    sys.argv = previous_argv
    ticker.stop()
    report.update(full_cli_s=time.perf_counter() - start,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        storage_after={p: shutil.disk_usage(p)._asdict() for p in ('/', str(build))})
    streams.__exit__(None, None, None)
    from scripts.native_thermal import thermal_state
    report['thermal_state_end'] = thermal_state()
    report['native_ane_compile_failed_occurrences'] = sum(
        (output/n).read_bytes().count(b'ANECCompile() FAILED') for n in ('stdout.log','stderr.log'))
    if 'gates' in report and exit_code == 0:
      report['gates'].update(
          compiler_clean=report['native_ane_compile_failed_occurrences'] == 0,
          runtime_close_completed=report.get('runtime_close_completed') is True,
          source_unchanged_during_cli=report['source_sha256'] == source_hashes())
      report['status'] = 'PASS' if all(report['gates'].values()) else 'FAIL'
    (output / 'report.json').write_text(json.dumps(report, indent=2))
    print(output / 'report.json', flush=True)


if __name__ == '__main__':
  raise SystemExit(main())
