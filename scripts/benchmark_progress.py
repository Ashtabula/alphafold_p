"""Nonintrusive benchmark heartbeat and matched Mac replay comparison."""
import json
import os
import resource
import subprocess
import sys
import threading
import time
from pathlib import Path


HEARTBEAT_ENV = ('LOOP_TASK_HEARTBEAT_PATH', 'LOOP_TASK_HEARTBEAT_RUN_ID',
                 'LOOP_TASK_HEARTBEAT_CYCLE', 'LOOP_TASK_HEARTBEAT_ATTEMPT_ID')


def backend_plan(device, platform, prepare=False):
    if device not in ('gpu','npu','both') or (device!='gpu' and platform!='darwin'): raise ValueError('Unsupported backend/platform')
    return ('npu',) if device=='both' and prepare else ('gpu','npu') if device=='both' else (device,)


def runtime_counts(runner):
    rt=getattr(runner,'_coreml_runtime',None)
    if rt is None: return None
    counts=dict(getattr(rt,'call_counts',{})); stack=getattr(rt,'surgical_main_stack',None)
    return (sum(v for k,v in counts.items() if k.endswith('/fused_block'))+int(getattr(stack,'executed_layers',0)),sum(v for k,v in counts.items() if k.endswith('/fused_extra_block')))


def command(argv):
    try: return subprocess.check_output(argv,text=True,stderr=subprocess.STDOUT,timeout=3).strip()
    except (OSError,subprocess.SubprocessError): return None


def swap_status():
    if sys.platform=='darwin': return command(['sysctl','-n','vm.swapusage'])
    try:
        fields={s.split(':')[0]:int(s.split()[1]) for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith(('SwapTotal:','SwapFree:'))}
        return f"used={(fields['SwapTotal']-fields['SwapFree'])/1024:.1f} MiB"
    except (OSError,KeyError,ValueError): return None


class Pulse:
    """Append live status without hiding any original stdout/stderr or inventing progress."""
    def __init__(self,label,output=None,peak=None,counts=None,interval=15):
        self.label,self.output,self.peak,self.counts,self.interval=label,output,peak,counts,interval
        self.stop=threading.Event(); self.thread=None; self.lock=threading.Lock()
        self.started=time.monotonic(); self.stage=('initialization',self.started,False,None)
        self.heartbeat_sent = None

    def _emit_task_heartbeat(self, sample):
        if self.output is None or not all(os.environ.get(key) for key in HEARTBEAT_ENV):
            return
        now = time.monotonic()
        if self.heartbeat_sent is not None and now - self.heartbeat_sent < 30:
            return
        path, run, cycle, attempt = (os.environ[key] for key in HEARTBEAT_ENV)
        label = sample['stage']
        if label == 'cold' or label.startswith('warm '):
            stage = 'inference'
        elif label == 'model_loading':
            stage = label
        else:
            stage = 'preparing'
        payload = dict(run_id=run, cycle=int(cycle), attempt_id=attempt,
                       timestamp=int(sample['timestamp_unix_s']), stage=stage)
        if sample['rss_bytes'] is not None:
            payload['rss_bytes'] = sample['rss_bytes']
        if sample['main_blocks_observed'] is not None:
            payload.update(completed_units=sample['main_blocks_observed'], total_units=192)
        path = Path(path)
        temporary = path.with_name(f'{path.name}.{os.getpid()}.tmp')
        temporary.write_text(json.dumps(payload) + '\n')
        temporary.replace(path)
        self.heartbeat_sent = now

    def set_stage(self,stage,prediction=False):
        baseline=self.counts() if prediction and self.counts else None
        with self.lock: self.stage=(stage,time.monotonic(),prediction,baseline)
        print(f'[{self.label}] {stage}',flush=True)

    def snapshot(self):
        with self.lock: stage,began,prediction,baseline=self.stage
        counts=self.counts() if prediction and self.counts else None
        observed=None if counts is None else [max(0,v-b) for v,b in zip(counts,baseline or (0,0))]
        raw=command(['ps','-o','rss=','-p',str(os.getpid())]); rss=int(raw)*1024 if raw and raw.isdigit() else None
        return dict(label=self.label,stage=stage,elapsed_s=round(time.monotonic()-self.started,1),stage_elapsed_s=round(time.monotonic()-began,1),rss_bytes=rss,peak_rss_bytes=self.peak() if self.peak else None,system_swap=swap_status(),main_blocks_observed=observed[0] if observed else None,extra_blocks_observed=observed[1] if observed else None,ane_utilization='UNMEASURED',timestamp_unix_s=time.time())

    def emit(self):
        try:
            d=self.snapshot(); main=d['main_blocks_observed']; extra=d['extra_blocks_observed']
            blocks=f' | Main blocks observed {main}/192 | Extra blocks observed {extra}/16' if main is not None else ''
            rss=f"{d['rss_bytes']/2**30:.2f} GiB" if d['rss_bytes'] is not None else 'unavailable'
            peak=f"{d['peak_rss_bytes']/2**30:.2f} GiB" if d['peak_rss_bytes'] is not None else 'unavailable'
            print(f"[{self.label}] {d['stage']} | elapsed {d['elapsed_s']:.0f}s | stage {d['stage_elapsed_s']:.0f}s | RSS {rss} | peak {peak} | swap {d['system_swap'] or 'unavailable'}{blocks}",flush=True)
            if self.output is not None:
                tmp=self.output.with_suffix('.tmp'); tmp.write_text(json.dumps(d,sort_keys=True)+'\n'); tmp.replace(self.output)
            self._emit_task_heartbeat(d)
        except Exception as exc: print(f'[{self.label}] telemetry unavailable: {exc!r}',file=sys.stderr,flush=True)

    def start(self):
        def loop():
            while not self.stop.is_set():
                self.emit()
                if self.stop.wait(self.interval): break
        self.thread=threading.Thread(target=loop,daemon=True); self.thread.start()
        return self

    def close(self):
        self.stop.set()
        if self.thread: self.thread.join(timeout=8)

    def __enter__(self): return self.start()
    def __exit__(self,*args): self.close()


def compare_pair(target,gpu,hybrid):
    """Only compute speedup and structure metrics for matching successful runs; no invented acceptance thresholds."""
    result=dict(target=target,status='NOT_COMPUTED',gpu_status=gpu.get('status'),hybrid_status=hybrid.get('status'))
    if gpu.get('status')!='PASS' or hybrid.get('status')!='PASS':
        result['reason']='Both backend routes must pass'; return result
    try:
        from scripts.cross_platform_replay import read_json,checked_file,load_npz,compare_predictions
        dirs=[Path(r['outputs'])/'replay_bundle' for r in (gpu,hybrid)]; manifests=[read_json(d/'manifest.json') for d in dirs]
        keys=('format','target','length','model','seed','recycles','subbatch','templates','relaxation','processed_features_sha256','sequence_sha256','msa_sha256','weights_sha256','mac_source_commit','mac_source_dirty','mac_hardware')
        for k in keys:
            if k not in manifests[0] or manifests[0][k] is None or manifests[0][k]!=manifests[1].get(k): raise ValueError(f'Mismatched or missing manifest identity: {k}')
        if manifests[0]['target']!=target: raise ValueError('Target mismatch')
        for r,m in zip((gpu,hybrid),manifests):
            if r.get('processed_features_sha256')!=m['processed_features_sha256'] or r.get('weights_sha256')!=m['weights_sha256']: raise ValueError('Report/manifest identity mismatch')
        for name in ('model_config.json','processed_features.npz'):
            for d,m in zip(dirs,manifests): checked_file(d,m,name)
        if manifests[0]['files']['model_config.json']!=manifests[1]['files']['model_config.json']: raise ValueError('Model config mismatch')
        metrics={}
        for phase in ('cold','warm'):
            name=f'prediction_{phase}.npz'
            metrics[phase]=compare_predictions(*(load_npz(checked_file(d,m,name)) for d,m in zip(dirs,manifests)))
        g,h=gpu['warm_prediction_s'],hybrid['warm_prediction_s']; gc,hc=gpu['cold_prediction_and_compile_s'],hybrid['cold_prediction_and_compile_s']
        if min(g,h,gc,hc)<=0: raise ValueError('Invalid timing')
        if len(gpu['warm_samples_s'])!=len(hybrid['warm_samples_s']): raise ValueError('Warm sample count mismatch')
        result.update(status='COMPUTED',gpu_warm_s=g,hybrid_warm_s=h,gpu_over_hybrid_warm_ratio=g/h,gpu_cold_s=gc,hybrid_cold_s=hc,gpu_over_hybrid_cold_ratio=gc/hc,metrics=metrics,scientific_acceptance='NOT_ASSERTED',timing_note='Observed ratio; thermal and memory conditions may differ')
    except Exception as exc: result.update(status='COMPARISON_ERROR',reason=repr(exc))
    return result

# Purpose: observable one-command benchmark and paired replay metrics.
# Upstream: benchmark_runner.py, Core ML runtime call counters, cross_platform_replay.py.
# Environment: standard Python bootstrap; NumPy only imported by replay helpers after inference.
# Generated: 2026-12-02 America/New_York.
