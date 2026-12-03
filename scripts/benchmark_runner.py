#!/usr/bin/env python3
"""Managed benchmark process: one fresh child per target, cold + warm predictions."""
import argparse
from collections import Counter
from copy import deepcopy
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import statistics
import subprocess
import sys
import threading
import time
import traceback
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.benchmark_assets import ROOT, TARGETS, WEIGHTS_SHA256, STOCK_SHA256, digest, save, find_builds, select_dependency, stage_weights, prepare_target
from scripts.benchmark_progress import HEARTBEAT_ENV, Pulse, runtime_counts, backend_plan, compare_pair

MODEL = 'model_3_ptm'


def command(args):
    try: return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT, timeout=10).strip()
    except (OSError, subprocess.SubprocessError): return None


def rss_bytes():
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024))


def feature_digest(features, np):
    h = hashlib.sha256()
    for key, value in sorted(features.items()):
        arr = np.asarray(value); h.update(json.dumps([key, list(arr.shape), arr.dtype.str]).encode())
        if arr.dtype.hasobject:
            for item in arr.flat:
                value = item if isinstance(item, bytes) else str(item).encode(); h.update(len(value).to_bytes(8, 'little')); h.update(value)
        elif arr.nbytes: h.update(memoryview(np.ascontiguousarray(arr)).cast('B'))
    return h.hexdigest()


def runtime_snapshot(runner):
    rt = runner._coreml_runtime
    if rt is None: return {}
    stack = rt.surgical_main_stack
    main = dict(stack.report()) if stack is not None else None
    if main is not None:
        for key in ('native_timings', 'cache_events', 'retired_specializations', 'fallbacks'):
            if key in main:
                main[key] = list(main[key])
    return {
        'runtime_id': id(rt),
        'stack_id': id(stack) if stack is not None else None,
        'preparation_generation': rt.preparation_generation,
        'fallback_counts': dict(rt.fallback_counts),
        'call_counts': dict(rt.call_counts),
        'compaction_counts': dict(getattr(rt, 'compaction_counts', {})),
        'stage_timings': dict(getattr(rt, 'stage_timings', {})),
        'compile_stats': deepcopy(rt.compile_stats),
        'compute_plans': dict(rt.compute_plans),
        'main': main,
    }


def host_telemetry(scratch_path):
    scratch = Path(scratch_path).resolve()
    mount = next((path for path in (scratch, *scratch.parents) if path.is_mount()), Path('/'))
    info = {
        'timestamp_unix_s': time.time(),
        'tmp_paths': {k: os.environ.get(k) for k in ('TMPDIR', 'TMP', 'TEMP', 'XDG_CACHE_HOME')},
        'scratch_path': str(scratch_path),
        'scratch_mount': str(mount),
        'disk_free_bytes': {},
        'apple_managed_writes_note': 'Apple/CoreML/Metal/MPSGraph internal caches cannot all be redirected via TMPDIR.',
    }
    for label, p in [('root', Path('/')), ('scratch', scratch), ('scratch_mount', mount)]:
        try:
            info['disk_free_bytes'][label] = int(shutil.disk_usage(p).free)
        except OSError as exc:
            info['disk_free_bytes'][label] = f'UNAVAILABLE: {exc!r}'
    if sys.platform == 'darwin':
        rss_kb = command(['ps', '-o', 'rss=', '-p', str(os.getpid())])
        info['live_process_rss_bytes'] = int(rss_kb) * 1024 if rss_kb and rss_kb.isdigit() else None
        info['vm_swapusage'] = command(['sysctl', '-n', 'vm.swapusage']) or 'UNAVAILABLE'
        thermal = command(['sysctl', '-n', 'machdep.xcpm.cpu_thermal_level'])
        info['thermal_level'] = thermal if thermal and 'unknown oid' not in thermal.lower() else 'UNAVAILABLE'
        info['vm_stat'] = command(['vm_stat']) or 'UNAVAILABLE'
        ps_out = command(['ps', '-axo', 'pid,ppid,%cpu,%mem,rss,etime,comm'])
        concurrent = []
        if ps_out:
            me = str(os.getpid()); parent = str(os.getppid())
            for line in ps_out.splitlines()[1:]:
                parts = line.split(None, 6)
                if len(parts) < 7 or parts[0] in (me, parent): continue
                low = parts[6].lower()
                if any(k in low for k in ('python', 'alphafold', 'coreml', 'mlcompiler')):
                    concurrent.append(line.strip())
        info['concurrent_workloads'] = concurrent
    return info


_RUNTIME_COUNTERS = ('fallback_counts', 'call_counts', 'compaction_counts', 'stage_timings')
_MAIN_COUNTERS = ('calls', 'executed_layers', 'backing_matches_total')
_MAIN_EVENTS = ('retired_specializations', 'cache_events', 'fallbacks', 'native_timings')


def prediction_runtime(before, after):
    """Account for runtime-lifetime counters and preparation-owned Main stacks."""
    if not after:
        return {}
    if before.get('runtime_id') != after.get('runtime_id'):
        before = {}
    same_preparation = (before.get('preparation_generation') ==
                        after.get('preparation_generation'))
    stats = after.get('compile_stats', {})
    observation = {
        **{name: after.get(name) for name in
           ('runtime_id', 'stack_id', 'preparation_generation', 'compute_plans')},
        'compile_stats': stats,
        'failed_subgraphs': list(stats.get('failed_subgraphs', [])),
        'prepared': not same_preparation,
        'main': None,
    }
    for name in _RUNTIME_COUNTERS:
        previous = before.get(name, {})
        observation[name] = {key: value - previous.get(key, 0)
                             for key, value in after.get(name, {}).items()}

    main = after.get('main')
    if main is not None:
        previous = ((before.get('main') or {}) if same_preparation and
                    before.get('stack_id') == after.get('stack_id') else {})
        delta = dict(main)
        for name in _MAIN_COUNTERS:
            delta[name] = main.get(name, 0) - previous.get(name, 0)
        for name in _MAIN_EVENTS:
            if name != 'native_timings':
                delta[name] = main.get(name, [])[len(previous.get(name, [])):]
                continue
            # The LRU groups samples by specialization, so existing samples
            # can move in the list when a specialization is reused or retired.
            earlier = Counter(id(sample) for sample in previous.get(name, []))
            delta[name] = []
            for sample in main.get(name, []):
                identity = id(sample)
                if earlier[identity]:
                    earlier[identity] -= 1
                else:
                    delta[name].append(sample)
        observation['main'] = delta
    return observation


def accumulate_runtime(total, observation):
    """Retain measured work and preparation failures across predictions."""
    if not observation:
        return
    for name in ('runtime_id', 'stack_id', 'preparation_generation', 'compute_plans'):
        total[name] = observation[name]
    for name in _RUNTIME_COUNTERS:
        counters = total.setdefault(name, {})
        for key, delta in observation[name].items():
            counters[key] = counters.get(key, 0) + delta

    total['compile_stats'] = dict(observation['compile_stats'])
    generations = total.setdefault('preparation_generations', [])
    generation = (observation['runtime_id'], observation['preparation_generation'])
    if generation[1] and (not generations or generation != (
            generations[-1]['runtime_id'], generations[-1]['generation'])):
        generations.append(dict(runtime_id=generation[0], generation=generation[1]))
    if generation[1]:
        generations[-1].update(compile_stats=observation['compile_stats'],
                               compute_plans=observation['compute_plans'])
    failures = list(dict.fromkeys(
        failure for item in generations for failure in item['compile_stats'].get('failed_subgraphs', [])))
    total['failed_subgraphs'] = failures
    total['compile_stats']['failed_subgraphs'] = failures

    main = observation['main']
    total.setdefault('main', None)
    if main is not None:
        previous = total.get('main') or {}
        aggregate = dict(main)
        for name in _MAIN_COUNTERS:
            aggregate[name] = previous.get(name, 0) + main[name]
        for name in _MAIN_EVENTS:
            aggregate[name] = previous.get(name, []) + main[name]
        aggregate['native_loop'] = main.get('native_loop', False) and previous.get('native_loop', True)
        total['main'] = aggregate


def route_mismatch(runtime, predictions, use_ane, prediction_count):
    main = runtime.get('main') or {}
    fallback = (any(runtime.get('fallback_counts', {}).values()) or
                bool(main.get('fallbacks')) or bool(runtime.get('failed_subgraphs')))
    if not use_ane:
        return fallback, None
    specs = list(main.get('specializations', {}).values())
    specs.extend(item['report'] for item in main.get('retired_specializations', []))
    placement = [model.get('rank1_7_of_7_ne_preference', False)
                 for spec in specs for model in (spec.get('preparation') or {}).get('models', [])
                 if model.get('stage') == 'msa']
    static_ne = bool(placement) and all(placement)
    mismatch = (fallback or not static_ne or not main.get('native_loop') or
                main.get('executed_layers') != 192 * prediction_count or
                len(predictions) != prediction_count or
                any(p['native_calls'] != 4 or p['executed_layers'] != 192 for p in predictions))
    return mismatch, static_ne


def _aggregate_native_stages(timings_slice):
    wall = sum(float(t.get('native_wall_s', 0.0)) for t in timings_slice)
    row_col = msa = opm_pair = 0.0
    for t in timings_slice:
        stages = t.get('stage_s') or []
        row_col += sum(float(x) for x in stages[0::3])
        msa += sum(float(x) for x in stages[1::3])
        opm_pair += sum(float(x) for x in stages[2::3])
    return {
        'native_wall_s': round(wall, 6),
        'row_col_s': round(row_col, 6),
        'msa_s': round(msa, 6),
        'opm_pair_s': round(opm_pair, 6),
        'calls': len(timings_slice),
    }


def worker(job_path):
    job = json.loads(Path(job_path).read_text()); out = Path(job['out']); result_path = out/'worker.json'; progress_path = out/'stage_progress.jsonl'
    report = {'status': 'RUNNING', 'backend_requested': job['backend'], 'model': MODEL, 'seed': 42, 'recycles': 3, 'passes': 4, 'subbatch': job['subbatch'], 'templates': False, 'relaxation': False, 'configured_main_msa': 512, 'configured_extra_msa': 5120, 'energy_j': None, 'actual_ane_utilization': 'UNMEASURED', 'native_internal_fallback': 'UNMEASURED', 'warm_samples_s': [], 'hardware': {'platform': platform.platform(), 'machine': platform.machine(), 'cpu': command(['sysctl','-n','machdep.cpu.brand_string']) if sys.platform == 'darwin' else platform.processor()}, 'input': job['input'], 'weights_sha256': WEIGHTS_SHA256, 'telemetry_start': host_telemetry(job['scratch'])}
    runner = None; monitor = None; stop = threading.Event(); vram = []; stage = 'initialization'; code = 1
    before = None
    start = time.perf_counter()
    def record_progress(event, **fields):
        entry = {'t_s': round(time.perf_counter() - start, 4), 'stage': stage, 'event': event, 'rss_bytes': rss_bytes(), **fields}
        with progress_path.open('a', encoding='utf-8') as pf:
            pf.write(json.dumps(entry, sort_keys=True, default=str) + '\n')
            pf.flush()
            os.fsync(pf.fileno())
    progress = Pulse(f"{job['input']['target']} ({job['input']['length']} aa) / {job['backend']}", output=out/'progress.json', peak=rss_bytes, counts=lambda: runtime_counts(runner))
    progress.start()
    try:
        record_progress('worker_start', backend=job['backend'], target=job['input']['target'], length=job['input']['length'])
        if sys.platform == 'darwin':
            allowed_prefixes = {(ROOT/'.alphafold/env').resolve()}
            if job.get('dependency_build'):
                allowed_prefixes.add((Path(job['dependency_build']).resolve().parent/'env').resolve())
            if Path(sys.prefix).resolve() not in allowed_prefixes: raise RuntimeError('Use this clone managed Python environment')
            from scripts.local_bridge_activation import verify_install
            package = verify_install(Path(job['dependency_build']), 'stock')
            if job['backend'] == 'npu':
                verify_install(Path(job['dependency_build']), 'native')
        if sys.platform == 'darwin' and job['backend'] == 'npu':
            from alphafold.model.macos_coreml_stack_builder import enable_native_fp16_bridge
            bridge = enable_native_fp16_bridge(job['dependency_build'], native_main=True)
            if bridge is None: raise RuntimeError('Verified native Main bridge unavailable')
            report['bridge'] = bridge
        import numpy as np
        import tensorflow as tf
        tf.config.set_visible_devices([], 'GPU')
        import jax
        import jaxlib
        from alphafold.data import pipeline
        from alphafold.model import config, data, model
        from alphafold.common import protein, residue_constants
        mac = sys.platform == 'darwin'; use_coreml = mac; use_ane = job['backend'] == 'npu'
        if use_ane and not mac: raise RuntimeError('NPU route requires Apple Silicon macOS')
        devices = jax.devices(); report['hardware']['jax_devices'] = [str(d) for d in devices]; report['hardware']['jax_backend'] = jax.default_backend()
        if not mac and (jax.default_backend() != 'gpu' or len(devices) != 1 or 'nvidia' not in devices[0].device_kind.lower() and 'cuda' not in str(devices[0]).lower()): raise RuntimeError('Expected exactly one CUDA GPU; CPU/other-device fallback is not a valid benchmark')
        report['versions'] = {'python': sys.version, 'jax': jax.__version__, 'jaxlib': jaxlib.__version__, 'tensorflow': tf.__version__}
        report['backend'] = 'ANE+GPU+CPU hybrid (Core ML/JAX)' if use_ane else ('Core ML CPU_AND_GPU + JAX CPU' if mac else 'NVIDIA CUDA/JAX')
        report['precision'] = ('Core ML FP16 (selective FP32 triangle and OPM), JAX model precision') if mac else 'stock JAX model precision (not asserted FP16)'
        if mac:
            import coremltools as ct
            report['versions']['coremltools'] = ct.__version__; report['hardware']['unified_memory_bytes'] = command(['sysctl','-n','hw.memsize'])
            if not use_ane:
                if Path(ct.__file__).resolve().parent != package: raise RuntimeError('Unexpected stock Core ML package origin')
        else:
            report['hardware']['nvidia_smi'] = command(['nvidia-smi','--query-gpu=index,name,uuid,memory.total,driver_version','--format=csv,noheader,nounits'])
            def poll():
                while not stop.is_set():
                    text = command(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'])
                    if text:
                        for line in text.splitlines():
                            p = [s.strip() for s in line.split(',')]
                            if len(p) == 2 and p[0] == str(os.getpid()) and p[1].isdigit(): vram.append(int(p[1]) * 1024**2)
                    stop.wait(1)
            monitor = threading.Thread(target=poll, daemon=True); monitor.start()
        stage = 'features'; progress.set_stage(stage); t = time.perf_counter()
        msa_dir = out/'msas'; msa_dir.mkdir(); (msa_dir/'msa.a3m').symlink_to(Path(job['input']['msa']).resolve())
        raw = pipeline.DataPipeline(use_precomputed_msas=True).process(input_fasta_path=job['input']['fasta'], msa_output_dir=str(msa_dir))
        report['raw_unique_msa_rows'] = int(raw['msa'].shape[0]); report['feature_pipeline_s'] = time.perf_counter()-t
        cfg = config.model_config(MODEL); cfg.data.eval.num_ensemble = 1
        if not (cfg.model.num_recycle == 3 and cfg.data.eval.max_msa_clusters == 512 and cfg.data.common.max_extra_msa == 5120 and not cfg.model.embeddings_and_evoformer.template.enabled): raise RuntimeError('Benchmark model configuration changed')
        stage = 'model_loading'; progress.set_stage(stage); t = time.perf_counter()
        params = data.get_model_haiku_params(MODEL, job['assets']); runner = model.RunModel(cfg, params, subbatch_size=job['subbatch'], use_coreml=use_coreml, coreml_precision='fp16', coreml_compute_units='CPU_AND_GPU', coreml_work_dir=str(Path(job['scratch'])/'coreml_cache'), coreml_compact_main_msa=use_ane, coreml_experimental_ane_main_stack=use_ane, coreml_experimental_native_main=use_ane); del params
        if use_coreml and runner._coreml_runtime is None: raise RuntimeError('Core ML unavailable; requested backend cannot run')
        if runner._coreml_runtime is not None:
            runner._coreml_runtime.progress_hook = record_progress
        report['model_loading_s'] = time.perf_counter()-t
        stage = 'process_features'; progress.set_stage(stage); t = time.perf_counter(); features = runner.process_features(raw, random_seed=42); del raw
        report['process_features_s'] = time.perf_counter()-t; report['processed_features_sha256'] = feature_digest(features, np)
        report['masks'] = {key: {'shape': list(a.shape), 'active_rows': [int(np.any(m != 0, axis=-1).sum()) for m in a.reshape((-1, *a.shape[-2:]))]} for key in ('msa_mask','extra_msa_mask') for a in [np.asarray(features[key])]}
        report['main_msa_depth'] = report['masks']['msa_mask']['shape'][-2]; report['extra_msa_depth'] = report['masks']['extra_msa_mask']['shape'][-2]
        record_progress('features_ready', main_msa_depth=report['main_msa_depth'], extra_msa_depth=report['extra_msa_depth'], active_main=report['masks']['msa_mask']['active_rows'], active_extra=report['masks']['extra_msa_mask']['active_rows'], processed_features_sha256=report['processed_features_sha256'])
        if mac:
            stage = 'replay_export'; progress.set_stage(stage); t = time.perf_counter()
            from scripts.cross_platform_replay import export_input, export_prediction
            replay_dir = out/'replay_bundle'; export_input(replay_dir, features, runner.config, report, ROOT)
            report['replay_bundle'] = 'replay_bundle'; report['replay_input_export_s'] = time.perf_counter()-t
        save(result_path, report)
        stage = 'prediction'
        prediction_records = report['predictions'] = []
        runtime_total = report['runtime'] = {}
        for i in range(job['warm_runs']+1):
            phase = 'cold' if i == 0 else 'warm'
            print(f"{job['input']['target']}: {'cold (compile included)' if i == 0 else 'warm '+str(i)}", flush=True)
            record_progress('predict_start', pass_index=i, phase=phase, telemetry=host_telemetry(job['scratch']))
            progress.set_stage('cold' if i == 0 else f'warm {i}/{job["warm_runs"]}', prediction=True)
            before = runtime_snapshot(runner)
            t = time.perf_counter(); pred = runner.predict(features, random_seed=42); elapsed = time.perf_counter()-t
            observation = prediction_runtime(before, runtime_snapshot(runner))
            accumulate_runtime(runtime_total, observation)
            before = None
            progress.set_stage('saving prediction')
            print(f"{job['input']['target']} / {job['backend']} prediction {i}: {elapsed:.3f} s", flush=True)
            # RunModel.predict synchronizes all JAX output leaves before returning.
            if i == 0: report['cold_prediction_and_compile_s'] = elapsed
            else: report['warm_samples_s'].append(elapsed)
            plddt = np.asarray(pred['plddt']); ptm = float(pred['ptm']); xyz = np.asarray(pred['structure_module']['final_atom_positions'])
            if not (np.isfinite(plddt).all() and np.isfinite(ptm) and np.isfinite(xyz).all() and len(plddt) == job['input']['length']): raise FloatingPointError('Nonfinite or incomplete prediction')
            main = observation.get('main') or {}
            dt = observation.get('stage_timings', {})
            native_agg = _aggregate_native_stages(main.get('native_timings', []))
            main_s = native_agg['native_wall_s'] if use_ane and native_agg['calls'] > 0 else round(dt.get('main_gpu_msa_opm_s', 0.0) + dt.get('main_gpu_pair_s', 0.0) + dt.get('main_gpu_copy_s', 0.0), 6)
            extra_s = round(dt.get('extra_block_total_s', 0.0), 6)
            prep_s = getattr(runner, 'last_coreml_prepare_s', None)
            unattributed_residual_s = round(elapsed - main_s - extra_s - (prep_s or 0.0), 6)
            events = [e for e in main.get('cache_events', []) if 'shape' in e]; k = sorted({int(e['shape'][0]) for e in events}) if use_ane else [report['main_msa_depth']]
            prediction_records.append({
                'phase': phase, 'seconds': elapsed, 'native_calls': main.get('calls', 0),
                'executed_layers': main.get('executed_layers', 0),
                'extra_calls': sum(count for tag, count in observation.get('call_counts', {}).items()
                                   if tag.endswith('/fused_extra_block')),
                'preparation_generation': observation.get('preparation_generation'),
                'coreml_prepare_s': prep_s,
                'coreml_prepare_compile_s': (observation['compile_stats'].get('compile_seconds')
                                             if observation.get('prepared') else None),
                'failed_subgraphs': observation.get('failed_subgraphs', []),
                'main_s': main_s, 'extra_s': extra_s,
                'unattributed_residual_s': unattributed_residual_s,
                'native_stages': native_agg if native_agg['calls'] else None,
                'stage_timings_delta': dt,
                'mean_plddt': float(plddt.mean()), 'ptm': ptm, 'effective_main_msa_depths': k,
            })
            report['mean_plddt'] = float(plddt.mean()); report['ptm'] = ptm
            report['effective_main_msa_depths'] = sorted(set(report.get('effective_main_msa_depths', [])) | set(k))
            if i == 0:
                prot = protein.from_prediction(features, pred, b_factors=np.repeat(plddt[:, None], residue_constants.atom_type_num, axis=-1))
                (out/'unrelaxed.pdb').write_text(protein.to_pdb(prot)); del prot
                metrics = {'plddt': np.asarray(plddt, dtype=np.float32), 'ptm': np.asarray(ptm, dtype=np.float32), 'ca_positions': np.asarray(xyz[:, residue_constants.atom_order['CA'], :], dtype=np.float32)}
                if 'predicted_aligned_error' in pred:
                    metrics['pae'] = np.asarray(pred['predicted_aligned_error'], dtype=np.float32)
                np.savez_compressed(out/'pred_metrics.npz', **metrics); del metrics
            if mac and i in (0,job['warm_runs']):
                t_export = time.perf_counter(); export_prediction(replay_dir, features, pred, 'cold' if i == 0 else 'warm')
                report.setdefault('replay_prediction_export_s', []).append(time.perf_counter()-t_export)
            record_progress('predict_done', pass_index=i, phase=phase, seconds=round(elapsed, 4), main_s=main_s, extra_s=extra_s, unattributed_residual_s=unattributed_residual_s, telemetry=host_telemetry(job['scratch']))
            del pred, xyz, plddt; gc.collect()
            save(result_path, report)
        report['warm_prediction_s'] = statistics.median(report['warm_samples_s'])
        report['cold_minus_warm_s'] = report['cold_prediction_and_compile_s']-report['warm_prediction_s']
        report['compilation_time_s'] = None  # Cold-minus-warm includes preparation and other first-use effects, not exact compilation.
        report['coreml_prepare_s'] = prediction_records[0]['coreml_prepare_s']
        fallback, static_ne = route_mismatch(runtime_total, prediction_records, use_ane,
                                             job['warm_runs'] + 1)
        if use_ane:
            report['static_ne_7_of_7'] = static_ne
            if job['input']['target'] == 'GFP':
                fallback = fallback or any(p['extra_calls'] <= 0 or p['extra_s'] <= 0 for p in prediction_records)
        stage = 'close'; progress.set_stage(stage); runner.close(); runner = None
        report['status'] = 'ROUTE_MISMATCH' if fallback else 'PASS'; code = 1 if fallback else 0
    except Exception as exc:
        traceback.print_exc(); report.update(status='FAIL', error=repr(exc), failed_stage=stage)
        if runner is not None and before is not None:
            try:
                observation = prediction_runtime(before, runtime_snapshot(runner))
                accumulate_runtime(report['runtime'], observation)
            except Exception:
                traceback.print_exc()
        # Only explicit resource/numerical failure is classified; OS signals remain untouched in supervisor.
        if isinstance(exc, FloatingPointError): code = 65; report['status'] = 'NUMERICAL_RANGE_ERROR'
        elif isinstance(exc, MemoryError) or any(s in str(exc).lower() for s in ('out of memory','failed to allocate','cannot allocate memory','insufficient memory','std::bad_alloc','resource_exhausted')):
            code = 75; report.update(status='RESOURCE_ERROR', diagnostic=getattr(exc,'diagnostic',{'error':'INSUFFICIENT_RESOURCES','cause':repr(exc),'stage':stage}))
    finally:
        progress.close()
        if runner is not None:
            try: runner.close()
            except Exception as exc: report['close_error'] = repr(exc); code = code or 1
        stop.set()
        if monitor: monitor.join(timeout=11)
        report['telemetry_end'] = host_telemetry(job['scratch'])
        report.update(exit_code=code, peak_process_rss_bytes=rss_bytes(), peak_gpu_vram_sampled_bytes=max(vram) if vram else None, gpu_vram_sampling_s=1 if vram else None, worker_wall_s=time.perf_counter()-start)
        save(result_path, report)
    return code


def terminal_code(code): return 128-code if code < 0 else code


def run_one(job, python):
    out = Path(job['out']); out.mkdir(parents=True, exist_ok=False); save(out/'job.json', job)
    scratch = Path(job.get('scratch',out/'scratch'))
    scratch.mkdir(parents=True,exist_ok=True)
    env = {k:v for k,v in os.environ.items() if not k.startswith('LOOP_') and k != 'PYTHONPATH'}
    env.update((key, os.environ[key]) for key in HEARTBEAT_ENV if key in os.environ)
    env.update(PYTHONDONTWRITEBYTECODE='1', JAX_ENABLE_COMPILATION_CACHE='false', JAX_PLATFORMS='cpu' if sys.platform=='darwin' else 'cuda', XLA_PYTHON_CLIENT_PREALLOCATE='false')
    env.pop('JAX_COMPILATION_CACHE_DIR', None)
    if sys.platform != 'darwin': env['CUDA_VISIBLE_DEVICES'] = job['cuda_device']
    if job.get('dependency_build'): env['ALPHAFOLD_BRIDGE_BUILD_ROOT'] = job['dependency_build']
    for key,name in [('TMPDIR','tmp'),('TMP','tmp'),('TEMP','tmp'),('XDG_CACHE_HOME','cache'),('MPLCONFIGDIR','matplotlib')]:
        p=scratch/name; p.mkdir(exist_ok=True); env[key]=str(p)
    from scripts.direct_process import supervise
    from scripts.managed_install import lock_fds
    start = time.perf_counter(); execution = supervise([str(python), '-B', str(ROOT/'scripts/benchmark_runner.py'), '--worker', str(out/'job.json')], ROOT, env, out, pass_fds=lock_fds(ROOT,env))
    code=execution['returncode']; report=json.loads((out/'worker.json').read_text()) if (out/'worker.json').is_file() else {}
    if code != 0 or report.get('status') != 'PASS': report['status'] = ('SIGNAL' if code < 0 else report.get('status') if report.get('status') not in ('PASS','RUNNING',None) else 'FAIL')
    if code == 0 and (report['status'] != 'PASS' or not execution.get('target_exit_verified') or not execution.get('streams_closed')): code=1; report['status']='FAIL'
    report.update(target=job['input']['target'], length=job['input']['length'], returncode=execution['returncode'], exit_code=terminal_code(code), signal=execution['signal'], total_wall_s=time.perf_counter()-start, outputs=str(out), execution=execution)
    if any('ANECCompile() FAILED' in (out/name).read_text(errors='replace') for name in ('stderr.log','stdout.log')) and report['status']=='PASS': report.update(status='COMPILER_FAILURE',exit_code=1)
    save(out/'report.json', report); return report


def write_results(out, records):
    save(out/'benchmark.json', records)
    fields=['target','length','backend_requested','backend','status','exit_code','signal','model','seed','recycles','subbatch','precision','raw_unique_msa_rows','main_msa_depth','effective_main_msa_depths','extra_msa_depth','model_loading_s','feature_pipeline_s','process_features_s','cold_prediction_and_compile_s','warm_prediction_s','warm_samples_s','cold_minus_warm_s','compilation_time_s','coreml_prepare_s','total_wall_s','peak_process_rss_bytes','peak_gpu_vram_sampled_bytes','mean_plddt','ptm','energy_j','actual_ane_utilization','processed_features_sha256','sequence_sha256','msa_sha256','weights_sha256','hardware','versions','source_commit','source_dirty','outputs']
    with (out/'benchmark.csv').open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in records:
            row={**r.get('input',{}),**r}; w.writerow({k: json.dumps(row[k],sort_keys=True) if isinstance(row.get(k),(list,dict)) else row.get(k) for k in fields})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=['gpu', 'npu', 'both'])
    p.add_argument('--target', choices=[*TARGETS, 'all'], default='all')
    p.add_argument('--asset-dir', type=Path, default=ROOT/'.alphafold/assets')
    p.add_argument('--reuse-root', action='append', default=[])
    p.add_argument('--dependency-build', type=Path)
    p.add_argument('--python', type=Path)
    p.add_argument('--out-dir', type=Path)
    p.add_argument('--scratch-root', type=Path)
    legacy_msa = p.add_mutually_exclusive_group()
    for option in ('--fetch-msas', '--no-fetch-msas'):
        legacy_msa.add_argument(option, action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--prepare', action='store_true', help='Prepare assets and download missing weights, without inference')
    p.add_argument('--list', action='store_true')
    p.add_argument('--warm-runs', type=int, default=1)
    p.add_argument('--subbatch', type=int, default=16)
    p.add_argument('--cuda-device', default=os.environ.get('CUDA_VISIBLE_DEVICES', '0'))
    p.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.worker: return worker(a.worker)
    if a.warm_runs<1 or a.subbatch<1: p.error('warm-runs and subbatch must be positive')
    if a.list:
        for key,(name,n,*_) in TARGETS.items(): print(f'{key}: {name} ({n} aa)')
        return 0
    device=a.device or ('both' if sys.platform=='darwin' else 'gpu')
    target=a.target
    if device not in ('gpu','npu','both') or target not in (*TARGETS,'all'): p.error('Invalid backend or target')
    if device in ('npu','both') and sys.platform!='darwin': p.error('NPU backend is only available on Apple Silicon')
    if not a.prepare and sys.platform!='darwin' and (not a.cuda_device or ',' in a.cuda_device): p.error('Select exactly one CUDA device with --cuda-device')
    assets=a.asset_dir.expanduser().resolve(); assets.mkdir(parents=True,exist_ok=True); builds=find_builds(a.reuse_root)
    if a.fetch_msas:
        print('--fetch-msas is superseded by the bundled datasets. No MSA request is made.', flush=True)
    keys=list(TARGETS) if target=='all' else [target]; records=[]; comparisons=[]
    backends=backend_plan(device, sys.platform, a.prepare)
    print(f'Benchmark plan: backend={device}, targets={",".join(keys)}, bundled_msas=True, warm_runs={a.warm_runs}, prepare_only={a.prepare}',flush=True)
    out = (a.out_dir.expanduser().resolve() if a.out_dir else ROOT/'benchmark_results'/f'{time.strftime("%Y%m%d-%H%M%S")}-{time.time_ns()}-{device}')
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()): raise FileExistsError(f'Benchmark output directory is not empty: {out}')
    scratch_base = (a.scratch_root.expanduser().resolve() if a.scratch_root else ROOT/'.alphafold/cache/runs'/out.name)
    save(out/'.alphafold-result.json', {'kind':'alphafold-results','project':str(ROOT.resolve())})
    setup_error=None; dependency=None; python=None
    try:
        with Pulse('Model weights / asset verification'):
            stage_weights(assets, builds, allow_download=True)
        dependency=select_dependency(assets,builds,a.dependency_build) if sys.platform=='darwin' and not a.prepare else None
        python=Path(a.python or ROOT/'.alphafold/env/bin/python').expanduser().absolute()
    except Exception as exc: setup_error=exc
    commit=command(['git','-C',str(ROOT),'rev-parse','HEAD']); dirty=command(['git','-C',str(ROOT),'status','--porcelain'])
    total=len(keys)*len(backends)
    for key in keys:
        name,n,*_=TARGETS[key]; pair={}
        for backend in backends:
            print(f'[{len(records)}/{total} finished] Benchmark {name}: {n} aa / {backend}',flush=True)
            target_out=out/backend/name if device=='both' and not a.prepare else out/name
            try:
                if setup_error: raise setup_error
                info=prepare_target(assets, key)
                if a.prepare: report=dict(target=name,length=n,status='PREPARED',exit_code=0,input=info)
                else: report=run_one({'input':info,'backend':backend,'assets':str(assets),'out':str(target_out),'scratch':str(scratch_base/backend/name if device=='both' and not a.prepare else scratch_base/name),'warm_runs':a.warm_runs,'subbatch':a.subbatch,'cuda_device':a.cuda_device,'dependency_build':str(dependency) if dependency else None},python)
            except Exception as exc: traceback.print_exc(); report=dict(target=name,length=n,status='SETUP_OR_LAUNCH_ERROR',exit_code=2,error=repr(exc))
            report.update(source_commit=commit,source_dirty=dirty,backend_requested=backend); records.append(report); pair[backend]=report; write_results(out,records)
            print(f'[{len(records)}/{total} finished]',name,backend,report['status'],'warm_s=',report.get('warm_prediction_s'),'exit=',report['exit_code'],flush=True)
        if device=='both' and not a.prepare:
            comparison=compare_pair(name,pair['gpu'],pair['npu']); comparisons.append(comparison); save(out/'comparison.json',comparisons)
            print('GPU/Hybrid comparison:',json.dumps(comparison,sort_keys=True),flush=True)
    print('Results:',out/'benchmark.csv',flush=True)
    code=next((r['exit_code'] for r in records if r['exit_code']),0)
    # Structural comparisons are measurements; scientific acceptance belongs to Colab.
    return code


if __name__ == '__main__': raise SystemExit(main())

# 2026-12-01: Default to all targets and public MSA acquisition, remove prompts, add an explicit no-fetch override, and retain cold/warm prediction counts (lines 196, 199, 210).

# 2026-12-02: Load bundled A3M datasets in all modes and allow weight downloads only in --prepare.

# 2026-12-02: Export exact processed features, effective model config, input/weight digests, and cold/last-warm raw predictions on Mac. Export is outside timed prediction calls; preserve all original model settings, failure handling and PDB output.

# 2026-12-02: Merge serial GPU/Hybrid dashboard with c5 telemetry, explicit output/scratch selectors and replay exports. Comparison metrics do not gate engineering success.
