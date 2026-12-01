"""Isolated authentic GFP input inspection and cold/warm model_3_ptm probe.

Run each configuration as a separate process. Downloads are performed separately
by prepare_gfp_inputs.py. No MSA compaction or quality reductions are applied.
"""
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
from scripts.prepare_gfp_inputs import GFP


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--inspect-only', action='store_true')
  parser.add_argument('--retained-environment', action='store_true',
                      help='Reuse retained scientific packages read-only; keep scratch task-local.')
  parser.add_argument('--warm-samples', type=int, default=1)
  parser.add_argument('--retain-sample-arrays', action='store_true',
                      help='Retain each timed prediction and per-sample native observations outside timing.')
  parser.add_argument('--profile-runtime', action='store_true',
                      help='Separate extra inference for API dispatch and host-boundary timing.')
  parser.add_argument('--compact-main-msa', action='store_true')
  parser.add_argument('--surgical-main', action='store_true',help='Opt-in admitted Cycle 5 r0 diagnostic; shared ANE MSA MLP only')
  parser.add_argument('--surgical-stack-report',help='Explicit compiler-clean dynamic three-model stack probe report')
  parser.add_argument('--surgical-stack-gpu',action='store_true',help='Equal-contract stack: switch only MSA transition to GPU')
  parser.add_argument('--native-fp16-bridge',action='store_true')
  parser.add_argument('--native-main-report',help='Explicit new native handoff candidate report; disabled by default')
  parser.add_argument('--native-main-gpu',action='store_true')
  parser.add_argument('--surgical-stack-fp32-report',help='Automatic stock-compatible fallback when native fp16 bridge is absent')
  parser.add_argument('--stack-intermediates',action='store_true',help='Separate untimed post-Evoformer capture')
  parser.add_argument('--backend', choices=['cpu', 'c1', 'c2', 'ane'], default='c2')
  parser.add_argument('--recycles', type=int, choices=[0, 3], default=0)
  parser.add_argument('--subbatch', type=int, default=16)
  parser.add_argument('--msa-file', default='uniref.a3m')
  parser.add_argument('--capture-fused-inputs', action='store_true')
  parser.add_argument('--capture-two-main-layers', action='store_true',
                      help='Diagnostic capture of first-pass layers 0 and 1, full and compact.')
  parser.add_argument('--capture-extra-inputs', action='store_true',
                      help='Retain first complete extra-MSA input/output without compaction.')
  parser.add_argument('--label', help='Fresh output directory name; preserves earlier runs.')
  parser.add_argument('--separate-jax-compile', action='store_true',
                      help='Time AOT JAX compilation separately before cold and warm execution.')
  parser.add_argument('--pair-diagnostic', choices=['reference', 'candidate'],
                      help='Benchmark-only Main Pair layer0 replacement; disabled by default.')
  parser.add_argument('--pair-reference', help='Reference diagnostic output directory.')
  args = parser.parse_args()
  if args.warm_samples < 1:
    parser.error('warm-samples must be positive')
  if args.retained_environment:
    from scripts.parity_environment import configure
    configure()
  report_bridge=None
  if args.native_main_report:
    if args.surgical_stack_report or args.surgical_main or not args.compact_main_msa or args.backend!='c2':
      parser.error('Native Main requires exclusive compact c2 stack')
    from scripts.fp16_bridge import enable
    report_bridge=enable(Path(os.environ['LOOP_BUILD_ROOT']),native_main=True)
  if args.native_fp16_bridge:
    from scripts.fp16_bridge import enable
    try:report_bridge=enable(Path(os.environ['LOOP_BUILD_ROOT']))
    except (FileNotFoundError,ValueError) as exc:
      if not args.surgical_stack_fp32_report:raise
      report_bridge=dict(state='UNAVAILABLE_USING_FP32',reason=repr(exc))
  if args.pair_diagnostic and (args.backend != 'c2' or not args.separate_jax_compile
                               or args.compact_main_msa or args.inspect_only):
    parser.error('Pair diagnostic requires full-shape c2 and separate JAX compilation')
  build = Path(os.environ.get('LOOP_BUILD_ROOT', ROOT / '.loop/runtime/build'))
  for key, name in [('TMPDIR', 'tmp'), ('TMP', 'tmp'), ('TEMP', 'tmp'),
                    ('MPLCONFIGDIR', 'matplotlib'), ('XDG_CACHE_HOME', 'cache')]:
    p = build / name
    p.mkdir(parents=True, exist_ok=True)
    os.environ[key] = str(p)
  os.environ.setdefault('MPLBACKEND', 'Agg')
  from scripts.benchmark_macos_gfp_scale import HeartbeatTicker
  import numpy as np
  from alphafold.common import protein
  from alphafold.data import parsers, pipeline
  from alphafold.model import config, data, model
  label = args.label or f'gfp-{args.backend}-r{args.recycles}-s{args.subbatch}'
  outdir = build / label
  outdir.mkdir(exist_ok=True)
  # Native compiler diagnostics bypass Python logging; retain their full stream.
  native_stderr = open(outdir / 'native-stderr.log', 'ab')
  native_stdout = open(outdir / 'native-stdout.log', 'ab')
  saved_stderr = os.dup(2)
  saved_stdout = os.dup(1)
  os.dup2(native_stderr.fileno(), 2)
  os.dup2(native_stdout.fileno(), 1)
  inputs = build / 'gfp_inputs'
  report = dict(backend=args.backend, recycles=args.recycles, seed=42,
                sequence=GFP, model='model_3_ptm', template_free=True,
                historical_input_identity='UNVERIFIED: historical MSA hash unavailable',
                engineering_acceptance='NOT_VERIFIED',
                storage_before={p: shutil.disk_usage(p)._asdict() for p in ('/', str(build))})
  report['source_sha256'] = {f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in
      ('scripts/benchmark_real_gfp.py','scripts/full_model_pair_diagnostic.py',
       'alphafold/model/macos_coreml.py','alphafold/model/macos_coreml_pair.py',
       'alphafold/model/macos_coreml_surgical.py')}
  from scripts.native_thermal import thermal_state
  report['thermal_state_start'] = thermal_state()
  ticker = HeartbeatTicker('preparing')
  ticker.start()
  runner = None
  pair_probe = None
  surgical = None
  def checkpoint():
    path = outdir / ('input-inspection.json' if args.inspect_only else 'report.json')
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(report, indent=2))
    tmp.replace(path)
  try:
    text = (inputs / args.msa_file).read_text()
    msa = parsers.parse_a3m(text)
    cfg = config.model_config('model_3_ptm')
    cfg.data.common.num_recycle = args.recycles
    cfg.model.num_recycle = args.recycles
    cfg.model.embeddings_and_evoformer.template.enabled = False
    units = 'CPU_AND_NE' if args.backend == 'ane' else 'CPU_AND_GPU'
    subgraphs = ('evoformer_block_fused', 'extra_msa_pair_stack') if args.backend == 'c1' else None
    raw = {**pipeline.make_sequence_features(GFP, 'GFP_238aa', len(GFP)),
           **pipeline.make_msa_features([msa]),
           **pipeline.make_empty_template_features(len(GFP))}
    runner = model.RunModel(cfg, subbatch_size=args.subbatch,
        use_coreml=args.backend != 'cpu', coreml_compute_units=units,
        coreml_subgraphs=subgraphs, coreml_work_dir=str(outdir / 'coreml'),
        coreml_compact_main_msa=args.compact_main_msa)
    start = time.perf_counter()
    feat = runner.process_features(raw, random_seed=42)
    report['process_features_s'] = time.perf_counter() - start
    report.update(msa_raw_rows=len(msa.sequences), msa_unique_rows=int(raw['msa'].shape[0]),
                  msa_file=args.msa_file,
                  msa_sha256=hashlib.sha256(text.encode()).hexdigest(), masks={})
    for name in ('msa_mask', 'extra_msa_mask'):
      mask = np.asarray(feat[name])
      report['masks'][name] = dict(shape=list(mask.shape), per_ensemble_recycle=[])
      for item in mask.reshape((-1, *mask.shape[-2:])):
        active = np.any(item != 0, axis=-1)
        report['masks'][name]['per_ensemble_recycle'].append(dict(
            active_rows=int(active.sum()), fully_masked_rows=int((~active).sum()),
            active_indices=np.flatnonzero(active).tolist(),
            fully_masked_columns=int(np.sum(~np.any(item != 0, axis=0)))))
    report['settings'] = dict(max_extra_msa=cfg.data.common.max_extra_msa,
        max_msa_clusters=cfg.data.eval.max_msa_clusters,
        num_ensemble=cfg.data.eval.num_ensemble, subbatch=args.subbatch)
    gates = dict(owner_sequence_238=len(GFP) == 238,
                 query_matches=msa.sequences[0] == GFP,
                 official_archive_verified=json.loads((inputs / 'params-receipt.json').read_text())[
                     'archive_sha256'] == '36d4b0220f3c735f3296d301152b738c9776d16981d054845a68a1370b26cfe3',
                 msa_masks_binary=all(np.all(np.isin(feat[k], [0, 1]))
                                      for k in ('msa_mask', 'extra_msa_mask')))
    report['gates'] = gates
    if args.pair_diagnostic == 'candidate':
      reference = json.loads((Path(args.pair_reference) / 'report.json').read_text())
      matching = {k:report[k] == reference[k] for k in
                  ('sequence','seed','model','recycles','template_free','msa_sha256','settings','source_sha256')}
      gates['equivalent_reference'] = all(matching.values())
      gates['reference_complete'] = reference['status'] == 'OBSERVED_NOT_ACCEPTED' and len(
          reference['pair_diagnostic']['intermediate_rows']) == 48 * (args.recycles+1)
      report['reference_settings_match'] = matching
    if not all(gates.values()):
      raise ValueError('Authentic input gate failed')
    if args.inspect_only:
      report['status'] = 'PASS'
      checkpoint()
      print(json.dumps({k: v for k, v in report.items() if k != 'masks'}, indent=2))
      return 0
    runner.params = data.get_model_haiku_params('model_3_ptm', str(inputs))
    ticker.stage = 'compilation'
    start = time.perf_counter()
    rt = runner._coreml_runtime
    if rt:
      rt.prepare(runner.params, num_res=len(GFP), num_seq=feat['msa_feat'].shape[-3],
                 num_extra_seq=feat['extra_msa'].shape[-2],
                 num_evoformer_blocks=cfg.model.embeddings_and_evoformer.evoformer_num_block)
      report['coreml_compile_stats'] = rt.compile_stats
      if args.native_main_report:
        from scripts.native_main_integration import load
        candidate=json.loads(Path(args.native_main_report).read_text())
        start_stack=time.perf_counter()
        surgical=load(rt,candidate,gpu=args.native_main_gpu)
        rt.surgical_main_stack=surgical
        report.update(surgical_stack_load_s=time.perf_counter()-start_stack,experimental_bridge=report_bridge,
            native_main_candidate=str(args.native_main_report),native_main_gpu=args.native_main_gpu)
      if args.surgical_stack_report:
        if not args.compact_main_msa or args.backend!='c2' or args.surgical_main or args.pair_diagnostic:
          raise ValueError('Stack requires compact c2 without another experiment')
        from alphafold.model.macos_coreml_surgical import SurgicalMainStack
        candidate=json.loads(Path(args.surgical_stack_report).read_text())
        start_stack=time.perf_counter()
        fp32_report=json.loads(Path(args.surgical_stack_fp32_report).read_text()) if args.surgical_stack_fp32_report else None
        surgical=SurgicalMainStack.load(rt,candidate,gpu=args.surgical_stack_gpu,fp32_report=fp32_report)
        rt.surgical_main_stack=surgical
        report.update(surgical_stack_load_s=time.perf_counter()-start_stack,
            surgical_stack_gpu=args.surgical_stack_gpu,
            experimental_bridge=report_bridge if args.native_fp16_bridge else None)
      if args.surgical_main:
        if args.recycles!=0 or args.backend!='c2' or not args.compact_main_msa or args.pair_diagnostic:
          raise ValueError('Surgical diagnostic requires r0, c2, guarded Main MSA and no Pair diagnostic')
        admission=json.loads((ROOT/'.loop/runtime/parity-c5-r0-admission.json').read_text())
        if admission['status']!='PASS' or not all(admission['gates'].values()):raise ValueError('Surgical admission gate failed')
        from alphafold.model.macos_coreml_surgical import SurgicalMain
        candidate_path=build/'parity-c5-dynamic-main3-2/report.json'
        if hashlib.sha256(candidate_path.read_bytes()).hexdigest()!=admission['source_report_sha256'][str(candidate_path)]:
          raise ValueError('Surgical source report changed')
        start_surgical=time.perf_counter();surgical=SurgicalMain.load(rt,json.loads(candidate_path.read_text()))
        report['surgical_load_s']=time.perf_counter()-start_surgical
        rt.run_evoformer_block_fused=surgical
      if args.pair_diagnostic:
        from scripts.full_model_pair_diagnostic import PairDiagnostic
        pair_probe = PairDiagnostic(rt, args.pair_diagnostic, outdir, args.pair_reference)
        pair_probe.prepare(len(GFP))
        rt._fused_pair_model = pair_probe
      if args.capture_fused_inputs or args.capture_two_main_layers:
        original_call = rt.run_evoformer_block_fused
        captured = [False]
        def capture(module_path, layer_idx, msa_act, msa_mask, pair_act, pair_mask):
          result = original_call(module_path, layer_idx, msa_act, msa_mask, pair_act, pair_mask)
          if args.capture_two_main_layers and int(layer_idx) in (0, 1):
            target = outdir / f'main-layer-{int(layer_idx)}.npz'
            if not target.exists():
              from alphafold.model.msa_compaction import main_msa_plan
              plan, reason = main_msa_plan(msa_act, msa_mask)
              if plan is None:
                raise ValueError('Authentic compact capture ineligible: ' + reason)
              kept, inverse = plan
              np.savez(target, msa_act=msa_act[kept], msa_mask=msa_mask[kept],
                       pair_act=pair_act, pair_mask=pair_mask,
                       msa_out=result[0][kept], pair_out=result[1],
                       full_msa_act=msa_act, full_msa_out=result[0],
                       kept=kept, inverse=inverse)
          if not captured[0]:
            captured[0] = True
            np.savez(outdir / 'first-evoformer-tensors.npz', msa_act=msa_act,
                     msa_mask=msa_mask, pair_act=pair_act, pair_mask=pair_mask,
                     msa_out=result[0], pair_out=result[1])
          return result
        rt.run_evoformer_block_fused = capture
        report['cold_includes_first_tensor_capture'] = True
      if args.capture_extra_inputs:
        original_extra_call = rt.run_extra_msa_block_fused
        extra_captured = [False]
        def capture_extra(module_path, layer_idx, msa_act, msa_mask, pair_act, pair_mask):
          result = original_extra_call(module_path, layer_idx, msa_act, msa_mask, pair_act, pair_mask)
          if not extra_captured[0]:
            extra_captured[0] = True
            np.savez(outdir / 'first-extra-msa-tensors.npz', msa_act=msa_act,
                     msa_mask=msa_mask, pair_act=pair_act, pair_mask=pair_mask,
                     msa_out=result[0], pair_out=result[1])
          return result
        rt.run_extra_msa_block_fused = capture_extra
        report['cold_includes_first_extra_tensor_capture'] = True
    report['coreml_prepare_s'] = time.perf_counter() - start
    report['compact_main_msa_opt_in'] = args.compact_main_msa
    if args.separate_jax_compile:
      import jax
      from alphafold.model import macos_coreml
      ticker.stage = 'compilation'
      start = time.perf_counter()
      if rt:
        generation = rt.preparation_generation
        with macos_coreml.active_coreml_runtime(rt):
          executable = runner._apply_coreml.lower(
              runner.params, jax.random.PRNGKey(42), feat, generation).compile()
        def apply_compiled(p, rng, batch, requested_generation):
          if requested_generation != generation:
            raise ValueError('Preparation changed after isolated AOT compilation')
          return executable(p, rng, batch)
        runner._apply_coreml = apply_compiled
      else:
        runner._apply_jax = runner._apply_jax.lower(
            runner.params, jax.random.PRNGKey(42), feat).compile()
      report['jax_compile_s'] = time.perf_counter() - start
      report['cold_prediction_includes_jax_compilation'] = False
    else:
      report['cold_prediction_includes_jax_compilation'] = True
    checkpoint()
    ticker.stage = 'inference'
    report['warm_samples'] = []
    if args.retain_sample_arrays:
      report['sample_observations'] = []
    for sample_index, temperature in enumerate(('cold', *('warm' for _ in range(args.warm_samples)))):
      if args.retain_sample_arrays:
        thermal_before = thermal_state()
        native_before = len(surgical.native_timings) if surgical else 0
      start = time.perf_counter()
      prediction = runner.predict(feat, random_seed=42)
      report[temperature + '_predict_s'] = time.perf_counter() - start
      report[temperature + '_mean_plddt'] = float(np.mean(prediction['plddt']))
      report[temperature + '_ptm'] = float(prediction['ptm'])
      if surgical and surgical.fallbacks:
        raise RuntimeError('Surgical coverage failed; retained GPU fallback is not ANE timing evidence')
      if temperature == 'warm':
        report['warm_samples'].append(dict(predict_s=report['warm_predict_s'],
            mean_plddt=report['warm_mean_plddt'], ptm=report['warm_ptm'],
            thermal_state=thermal_state()))
      if args.retain_sample_arrays:
        arrays_path = outdir / f'sample-{sample_index}.npz'
        np.savez(arrays_path, plddt=prediction['plddt'],
                 positions=prediction['structure_module']['final_atom_positions'],
                 atom_mask=prediction['structure_module']['final_atom_mask'], ptm=prediction['ptm'])
        report['sample_observations'].append(dict(index=sample_index, temperature=temperature,
            predict_s=report[temperature + '_predict_s'], thermal_start=thermal_before,
            thermal_end=thermal_state(), peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            arrays_path=str(arrays_path), arrays_sha256=hashlib.sha256(arrays_path.read_bytes()).hexdigest(),
            native_passes=surgical.native_timings[native_before:] if surgical else []))
      checkpoint()
      if temperature == 'cold':
        np.savez(outdir / 'cold-prediction.npz', plddt=prediction['plddt'],
                 positions=prediction['structure_module']['final_atom_positions'],
                 atom_mask=prediction['structure_module']['final_atom_mask'])
    np.savez(outdir / 'prediction.npz', plddt=prediction['plddt'],
             positions=prediction['structure_module']['final_atom_positions'],
             atom_mask=prediction['structure_module']['final_atom_mask'])
    b = np.asarray(prediction['plddt'])[:, None] * np.asarray(
        prediction['structure_module']['final_atom_mask'])
    prot = protein.from_prediction(feat, prediction, b_factors=b)
    (outdir / 'unrelaxed.pdb').write_text(protein.to_pdb(prot))
    if args.stack_intermediates:
      ticker.stage='parity'
      captured={};original_call=rt.run_evoformer_block_fused
      def capture_final(path,index,m,mask,z,pmask):
        result=original_call(path,index,m,mask,z,pmask)
        if int(index)==47:captured.update(msa=result[0],pair=result[1])
        return result
      rt.run_evoformer_block_fused=capture_final
      if surgical:surgical.capture=True
      start=time.perf_counter();runner.predict(feat,random_seed=42)
      report['separate_stack_capture_s']=time.perf_counter()-start
      if surgical:captured=dict(zip(('msa','pair'),surgical.last_arrays))
      if set(captured)!={'msa','pair'}:raise RuntimeError('Missing post-stack intermediate arrays')
      np.savez(outdir/'post-evoformer.npz',**captured)
      rt.run_evoformer_block_fused=original_call
    if args.profile_runtime and rt:
      from scripts.parity_runtime_profile import RuntimeProfile
      ticker.stage = 'inference'
      with RuntimeProfile(rt) as profile:
        start = time.perf_counter()
        profile_prediction = runner.predict(feat, random_seed=42)
        elapsed = time.perf_counter() - start
      report['separate_runtime_profile'] = profile.report(elapsed)
      report['profile_prediction_max_abs_delta'] = dict(
          plddt=float(np.max(np.abs(profile_prediction['plddt']-prediction['plddt']))),
          positions=float(np.max(np.abs(profile_prediction['structure_module']['final_atom_positions']-
                                        prediction['structure_module']['final_atom_positions']))))
    if pair_probe:
      # Separate diagnostic execution: disk IO/comparisons are never speed evidence.
      ticker.stage = 'parity'
      pair_probe.diagnostic = True
      start = time.perf_counter()
      diagnostic_prediction = runner.predict(feat, random_seed=42)
      report['separate_intermediate_diagnostic_s'] = time.perf_counter() - start
      np.savez(outdir / 'diagnostic-prediction.npz', plddt=diagnostic_prediction['plddt'],
               positions=diagnostic_prediction['structure_module']['final_atom_positions'],
               atom_mask=diagnostic_prediction['structure_module']['final_atom_mask'])
      report['pair_diagnostic'] = pair_probe.report()
    if rt:
      report.update(compute_plans=rt.compute_plans, call_counts=rt.call_counts,
                    compaction_counts=rt.compaction_counts,
                    fallback_counts=rt.fallback_counts,
                    actual_ane_runtime_telemetry='UNAVAILABLE: compute plan is assignment evidence only')
    if surgical:report['surgical_main']=surgical.report()
    report['status'] = 'OBSERVED_NOT_ACCEPTED'
    return 0
  except Exception as exc:
    report.update(status='FAIL', error=repr(exc))
    raise
  finally:
    ticker.stop()
    report['thermal_state_end'] = thermal_state()
    report['peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report['storage_after'] = {p: shutil.disk_usage(p)._asdict() for p in ('/', str(build))}
    if runner:
      runner.close()
    if pair_probe:
      report['pair_diagnostic'] = pair_probe.report()
    if surgical:report['surgical_main']=surgical.report()
    for stream in (native_stdout, native_stderr):
      stream.flush()
    report['native_ane_compile_failed_occurrences'] = sum(
        (outdir / name).read_bytes().count(b'ANECCompile() FAILED')
        for name in ('native-stdout.log', 'native-stderr.log'))
    checkpoint()
    sys.stderr.flush()
    sys.stdout.flush()
    os.dup2(saved_stderr, 2)
    os.dup2(saved_stdout, 1)
    os.close(saved_stderr)
    os.close(saved_stdout)
    native_stderr.close()
    native_stdout.close()
    print(outdir / ('input-inspection.json' if args.inspect_only else 'report.json'), flush=True)


if __name__ == '__main__':
  raise SystemExit(main())
