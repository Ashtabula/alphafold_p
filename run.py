#!/usr/bin/env python3
"""Portable AlphaFold2 benchmark: one fresh child per target, cold + warm predictions."""
import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
if sys.version_info < (3,8): raise SystemExit("Launcher requires Python 3.8+; managed runtime is installed separately.")
if sys.platform not in ("darwin","linux"): raise SystemExit("Use Apple Silicon macOS or Linux/WSL2, not native Windows.")
sys.dont_write_bytecode = True
import resource
import threading
import time
import traceback
from scripts.benchmark_assets import ROOT, TARGETS, WEIGHTS_SHA256, STOCK_SHA256, digest, save, find_builds, select_dependency, stage_weights, prepare_target

from scripts import managed_install as installer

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
    return {'fallback_counts': dict(rt.fallback_counts), 'call_counts': dict(rt.call_counts), 'compile_stats': rt.compile_stats, 'compute_plans': rt.compute_plans, 'main': stack.report() if stack else None}


def worker(job_path):
    job = json.loads(Path(job_path).read_text()); out = Path(job['out']); scratch = Path(job.get('scratch',out)); result_path = out/'worker.json'
    report = {'status': 'RUNNING', 'backend_requested': job['backend'], 'model': MODEL, 'seed': 42, 'recycles': 3, 'passes': 4, 'subbatch': job['subbatch'], 'templates': False, 'relaxation': False, 'configured_main_msa': 512, 'configured_extra_msa': 5120, 'energy_j': None, 'actual_ane_utilization': 'UNMEASURED', 'native_internal_fallback': 'UNMEASURED', 'warm_samples_s': [], 'hardware': {'platform': platform.platform(), 'machine': platform.machine(), 'cpu': command(['sysctl','-n','machdep.cpu.brand_string']) if sys.platform == 'darwin' else platform.processor()}, 'input': job['input'], 'weights_sha256': WEIGHTS_SHA256}
    runner = None; monitor = None; stop = threading.Event(); vram = []; stage = 'initialization'; code = 1
    start = time.perf_counter()
    try:
        if sys.platform == 'darwin':
            if Path(sys.prefix).resolve() != (Path(job['dependency_build'])/'cleanroom/venv').resolve(): raise RuntimeError('Use the verified retained macOS Python environment')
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
        if not mac and (jax.default_backend() not in ('gpu','cuda') or len(devices) != 1 or 'nvidia' not in devices[0].device_kind.lower() and 'cuda' not in str(devices[0]).lower()): raise RuntimeError('Expected exactly one CUDA GPU; CPU/other-device fallback is not a valid benchmark')
        report['versions'] = {'python': sys.version, 'jax': jax.__version__, 'jaxlib': jaxlib.__version__, 'tensorflow': tf.__version__}
        report['backend'] = 'ANE+GPU+CPU hybrid (Core ML/JAX)' if use_ane else ('Core ML CPU_AND_GPU + JAX CPU' if mac else 'NVIDIA CUDA/JAX')
        report['precision'] = ('Core ML FP16 (selective FP32 triangle), JAX model precision' if use_ane else 'Core ML FP16, JAX model precision') if mac else 'stock JAX model precision (not asserted FP16)'
        if mac:
            import coremltools as ct
            report['versions']['coremltools'] = ct.__version__; report['hardware']['unified_memory_bytes'] = command(['sysctl','-n','hw.memsize'])
            if (Path(job['dependency_build'])/'managed-native.json').is_file():
                from scripts.managed_bridge import verify_managed_native
                receipt=verify_managed_native(job['dependency_build']); expected=receipt['native_sha256' if use_ane else 'stock_sha256']; report['installation_kind']='managed_local_build'
            else: expected=report.get('bridge',{}).get('sha256') if use_ane else STOCK_SHA256; report['installation_kind']='retained_verified_installation'
            if digest(Path(ct.__file__).resolve().parent/'libcoremlpython.so') != expected: raise RuntimeError('Selected Core ML bridge hash mismatch')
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
        stage = 'features'; t = time.perf_counter()
        msa_dir = scratch/'msas'; msa_dir.mkdir(parents=True); (msa_dir/'msa.a3m').symlink_to(Path(job['input']['msa']).resolve())
        raw = pipeline.DataPipeline(use_precomputed_msas=True).process(input_fasta_path=job['input']['fasta'], msa_output_dir=str(msa_dir))
        report['raw_unique_msa_rows'] = int(raw['msa'].shape[0]); report['feature_pipeline_s'] = time.perf_counter()-t
        cfg = config.model_config(MODEL); cfg.data.eval.num_ensemble = 1
        if not (cfg.model.num_recycle == 3 and cfg.data.eval.max_msa_clusters == 512 and cfg.data.common.max_extra_msa == 5120 and not cfg.model.embeddings_and_evoformer.template.enabled): raise RuntimeError('Benchmark model configuration changed')
        stage = 'model_loading'; t = time.perf_counter()
        params = data.get_model_haiku_params(MODEL, job['assets']); runner = model.RunModel(cfg, params, subbatch_size=job['subbatch'], use_coreml=use_coreml, coreml_precision='fp16', coreml_compute_units='CPU_AND_GPU', coreml_work_dir=str(scratch/'coreml_cache'), coreml_compact_main_msa=use_ane, coreml_experimental_ane_main_stack=use_ane, coreml_experimental_native_main=use_ane); del params
        if use_coreml and runner._coreml_runtime is None: raise RuntimeError('Core ML unavailable; requested backend cannot run')
        report['model_loading_s'] = time.perf_counter()-t
        stage = 'process_features'; t = time.perf_counter(); features = runner.process_features(raw, random_seed=42); del raw
        report['process_features_s'] = time.perf_counter()-t; report['processed_features_sha256'] = feature_digest(features, np)
        report['masks'] = {key: {'shape': list(a.shape), 'active_rows': [int(np.any(m != 0, axis=-1).sum()) for m in a.reshape((-1, *a.shape[-2:]))]} for key in ('msa_mask','extra_msa_mask') for a in [np.asarray(features[key])]}
        report['main_msa_depth'] = report['masks']['msa_mask']['shape'][-2]; report['extra_msa_depth'] = report['masks']['extra_msa_mask']['shape'][-2]
        save(result_path, report)
        stage = 'prediction'; prediction_records = []; previous_calls = 0
        for i in range(job['warm_runs']+1):
            print(f"{job['input']['target']}: {'cold (compile included)' if i == 0 else 'warm '+str(i)}", flush=True)
            t = time.perf_counter(); pred = runner.predict(features, random_seed=42); elapsed = time.perf_counter()-t
            # RunModel.predict synchronizes all JAX output leaves before returning.
            if i == 0: report['cold_prediction_and_compile_s'] = elapsed
            else: report['warm_samples_s'].append(elapsed)
            plddt = np.asarray(pred['plddt']); ptm = float(pred['ptm']); xyz = np.asarray(pred['structure_module']['final_atom_positions'])
            if not (np.isfinite(plddt).all() and np.isfinite(ptm) and np.isfinite(xyz).all() and len(plddt) == job['input']['length']): raise FloatingPointError('Nonfinite or incomplete prediction')
            snap = runtime_snapshot(runner); main = snap.get('main') or {}; calls = int(main.get('calls', 0))
            events = [e for e in main.get('cache_events', []) if 'shape' in e]; k = sorted({int(e['shape'][0]) for e in events}) if use_ane else [report['main_msa_depth']]
            prediction_records.append({'phase': 'cold' if i == 0 else 'warm', 'seconds': elapsed, 'native_calls': calls-previous_calls, 'coreml_prepare_s': getattr(runner,'last_coreml_prepare_s',None), 'mean_plddt': float(plddt.mean()), 'ptm': ptm, 'effective_main_msa_depths': k}); previous_calls = calls
            report['predictions'] = prediction_records; report['runtime'] = snap; report['mean_plddt'] = float(plddt.mean()); report['ptm'] = ptm; report['effective_main_msa_depths'] = k
            if i == 0:
                prot = protein.from_prediction(features, pred, b_factors=np.repeat(plddt[:, None], residue_constants.atom_type_num, axis=-1))
                (out/'unrelaxed.pdb').write_text(protein.to_pdb(prot)); del prot
            del pred, xyz, plddt; gc.collect()
            save(result_path, report)
        report['warm_prediction_s'] = statistics.median(report['warm_samples_s'])
        report['cold_minus_warm_s'] = report['cold_prediction_and_compile_s']-report['warm_prediction_s']
        report['compilation_time_s'] = None  # Cold-minus-warm includes preparation and other first-use effects, not exact compilation.
        report['coreml_prepare_s'] = prediction_records[0]['coreml_prepare_s']
        snap = report['runtime']; main = snap.get('main') or {}; fallback = any(int(v) for v in snap.get('fallback_counts', {}).values()) or bool(main.get('fallbacks'))
        if use_ane:
            specs = list(main.get('specializations', {}).values()) + [x['report'] for x in main.get('retired_specializations', [])]
            placement = [m.get('rank1_7_of_7_ne_preference', False) for s in specs for m in (s.get('preparation') or {}).get('models', []) if m.get('stage') == 'msa']
            report['static_ne_7_of_7'] = bool(placement) and all(placement)
            fallback = fallback or not report['static_ne_7_of_7'] or not main.get('native_loop') or main.get('executed_layers') != 192*(job['warm_runs']+1) or any(p['native_calls'] != 4 for p in prediction_records)
        stage = 'close'; runner.close(); runner = None
        report['status'] = 'ROUTE_MISMATCH' if fallback else 'PASS'; code = 1 if fallback else 0
    except Exception as exc:
        traceback.print_exc(); report.update(status='FAIL', error=repr(exc), failed_stage=stage)
        # Only explicit resource/numerical failure is classified; OS signals remain untouched in supervisor.
        if isinstance(exc, FloatingPointError): code = 65; report['status'] = 'NUMERICAL_RANGE_ERROR'
        elif isinstance(exc, MemoryError) or any(s in str(exc).lower() for s in ('out of memory','failed to allocate','cannot allocate memory','insufficient memory','std::bad_alloc','resource_exhausted')):
            code = 75; report.update(status='RESOURCE_ERROR', diagnostic=getattr(exc,'diagnostic',{'error':'INSUFFICIENT_RESOURCES','cause':repr(exc),'stage':stage}))
    finally:
        if runner is not None:
            try: runner.close()
            except Exception as exc: report['close_error'] = repr(exc); code = code or 1
        stop.set()
        if monitor: monitor.join(timeout=11)
        report.update(exit_code=code, peak_process_rss_bytes=rss_bytes(), peak_gpu_vram_sampled_bytes=max(vram) if vram else None, gpu_vram_sampling_s=1 if vram else None, worker_wall_s=time.perf_counter()-start)
        save(result_path, report)
    return code


def terminal_code(code): return 128-code if code < 0 else code


def run_one(job, python):
    out = Path(job['out']); out.mkdir(parents=True, exist_ok=False); save(out/'job.json', job)
    scratch=Path(job['scratch']); env=installer.subprocess_env(installer.managed_root(),scratch)
    env.update(JAX_PLATFORMS='cpu' if sys.platform=='darwin' else 'cuda',XLA_PYTHON_CLIENT_PREALLOCATE='false')
    env.pop('JAX_COMPILATION_CACHE_DIR', None)
    if sys.platform != 'darwin': env['CUDA_VISIBLE_DEVICES'] = job['cuda_device']; env.pop('LD_LIBRARY_PATH',None)
    if job.get('dependency_build'): env['ALPHAFOLD_BRIDGE_BUILD_ROOT'] = job['dependency_build']
    from scripts.direct_process import supervise
    start=time.perf_counter(); execution=supervise([str(python),'-B',str(ROOT/'run.py'),'--worker',str(out/'job.json')],ROOT,env,out,pass_fds=installer.inherited_lock())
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
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('action',nargs='?',choices=['run','install','uninstall'],default='run'); p.add_argument('--device',choices=['gpu','npu']); p.add_argument('--target',choices=[*TARGETS,'all']); p.add_argument('--asset-dir',type=Path,default=Path(os.environ.get('ALPHAFOLD_ASSET_ROOT',installer.MANAGED/'assets'))); p.add_argument('--reuse-root',action='append',default=[]); p.add_argument('--dependency-build',type=Path,help='Explicit legacy verified macOS installation override'); p.add_argument('--python',type=Path,help='Explicit external CUDA interpreter override'); p.add_argument('--fetch-msas',action='store_true',help='Compatibility alias: acquisition is now automatic unless --offline'); p.add_argument('--offline',action='store_true'); p.add_argument('--purge-results',action='store_true'); p.add_argument('--prepare',action='store_true',help='Prepare fixed assets only, no environment or inference'); p.add_argument('--list',action='store_true'); p.add_argument('--warm-runs',type=int,default=1); p.add_argument('--subbatch',type=int,default=16); p.add_argument('--cuda-device',default=os.environ.get('CUDA_VISIBLE_DEVICES','0')); p.add_argument('--worker',type=Path,help=argparse.SUPPRESS); a=p.parse_args()
    if a.worker: return worker(a.worker)
    if a.action=='uninstall':
        with installer.operation_lock(): return installer.uninstall(purge_results=a.purge_results)
    if a.purge_results: p.error('--purge-results is only valid with uninstall')
    if a.warm_runs<1 or a.subbatch<1: p.error('warm-runs and subbatch must be positive')
    if a.list or (sys.stdin.isatty() and not a.target and a.action=='run'):
        for key,(name,n,*_) in TARGETS.items(): print(f'{key}: {name} ({n} aa)')
    if a.list: return 0
    if a.python and sys.platform=='darwin': p.error('Mac runtime uses its own Python 3.12; use --dependency-build for an explicit verified legacy override')
    if a.dependency_build and sys.platform!='darwin': p.error('--dependency-build is a macOS-only legacy override')
    if a.action=='install' and (a.python or a.dependency_build or a.prepare): p.error('install creates the owned environment; do not combine with external interpreter or --prepare')
    device=a.device or ((input('Compute backend [gpu/npu]: ').strip().lower() or ('npu' if sys.platform=='darwin' else 'gpu')) if sys.stdin.isatty() and not a.prepare and a.action=='run' else 'gpu' if sys.platform!='darwin' else 'npu')
    target=a.target or ((input('Target [gfp/500/1000/1500/2000/all]: ').strip().lower() or 'gfp') if sys.stdin.isatty() and a.action=='run' else 'gfp')
    if device not in ('gpu','npu') or target not in (*TARGETS,'all'): p.error('Invalid backend or target')
    if not a.prepare and device=='npu' and sys.platform!='darwin': p.error('NPU backend is only available on Apple Silicon')
    if not a.prepare and sys.platform!='darwin' and (not a.cuda_device or ',' in a.cuda_device): p.error('Select exactly one CUDA device with --cuda-device')
    if a.offline and a.fetch_msas: p.error('--offline conflicts with --fetch-msas')
    try:
        with installer.operation_lock(): return execute(a,device,target)
    except Exception as exc:
        traceback.print_exc(); print('Installer/launcher error:',exc,file=sys.stderr,flush=True); return 2


def execute(a,device,target):
    managed=installer.managed_root(create=True); assets=a.asset_dir.expanduser().resolve(); assets.mkdir(parents=True,exist_ok=True); builds=find_builds(a.reuse_root); fetch=not a.offline
    keys=list(TARGETS) if target=='all' else [target]; records=[]
    results=ROOT/'benchmark_results'
    if results.is_symlink(): raise ValueError('Refusing symlinked benchmark_results')
    out=results/f'{time.strftime("%Y%m%d-%H%M%S")}-{time.time_ns()}-{device}'; out.mkdir(parents=True); installer.mark_results(out)
    setup_error=None; dependency=None; python=None
    try:
        if not a.prepare:
            if a.dependency_build: dependency=select_dependency(assets,builds,a.dependency_build); python=dependency/'cleanroom/venv/bin/python'
            elif a.python: python=a.python.expanduser().absolute()
            else:
                build,python=installer.ensure_environment(managed,a.offline); dependency=build if sys.platform=='darwin' else None
            installer.stage_stereo(managed,builds,a.offline)
        stage_weights(assets,builds,managed/'downloads' if fetch else None)
    except Exception as exc: setup_error=exc
    commit=command(['git','-C',str(ROOT),'rev-parse','HEAD']); dirty=command(['git','-C',str(ROOT),'status','--porcelain'])
    for key in keys:
        name,n,*_=TARGETS[key]; print(f'Benchmark {name}: {n} aa',flush=True)
        try:
            if setup_error: raise setup_error
            info=prepare_target(assets,key,builds,fetch)
            if a.prepare or a.action=='install': report=dict(target=name,length=n,status='INSTALLED' if a.action=='install' else 'PREPARED',exit_code=0,input=info)
            else: report=run_one({'input':info,'backend':device,'assets':str(assets),'out':str(out/name),'scratch':str(managed/'scratch/runs'/out.name/name),'warm_runs':a.warm_runs,'subbatch':a.subbatch,'cuda_device':a.cuda_device,'dependency_build':str(dependency) if dependency else None},python)
        except Exception as exc: traceback.print_exc(); report=dict(target=name,length=n,status='SETUP_OR_LAUNCH_ERROR',exit_code=2,error=repr(exc))
        report.update(source_commit=commit,source_dirty=dirty,backend_requested=device); records.append(report); write_results(out,records)
        print(name,report['status'],'warm_s=',report.get('warm_prediction_s'),'exit=',report['exit_code'],flush=True)
    print('Results:',out/'benchmark.csv',flush=True); return next((r['exit_code'] for r in records if r['exit_code']),0)


if __name__ == '__main__': raise SystemExit(main())

# 2026-12-01 changes: entrypoint requires Python 3.8+ only; main/execute handle
# managed install, reuse, offline execution and uninstall. run_one uses local
# scratch/cache, isolated child environment and inherited checkout lock. worker
# verifies newly built or historical bridge identity without changing inference.
