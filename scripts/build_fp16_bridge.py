"""Checked native build with durable streams and task-local activation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure


def main():
  p=argparse.ArgumentParser();p.add_argument('--receipt',required=True);a=p.parse_args()
  build,_=configure();work=build/'parity-c5-fp16-bridge'
  from scripts.benchmark_macos_gfp_scale import HeartbeatTicker
  from scripts.native_thermal import thermal_state
  ticker=HeartbeatTicker('building');ticker.start()
  prefix=['/opt/homebrew/opt/python@3.12/bin/python3.12','-I',
      '/Volumes/WD/Codes/loop/state/aimtellect/releases/fd58ae76f25e4521e2f9daa1e0c4260d2c79261f/scripts/checked_step.py',
      '--context',str(ROOT/'.loop/runtime/gate-evidence/7cf7ffb4e1971ae0/5/context.json'),
      '--context-sha256','511cd794df2a9e90363ff19b628cc6022201184729a0bfee50b7ae9194799658',
      'run','--require',a.receipt,'--']
  report=dict(status='FAIL',commands=[],thermal_start=thermal_state(),
      storage_before={v:shutil.disk_usage(v)._asdict() for v in ('/',str(build))})
  sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
  try:
    gate=json.loads((work/'source-gate.json').read_text())
    if not all(gate['gates'].values()):raise ValueError('Source gate failed')
    if not all(sha(work/'source'/n)==h for n,h in gate['modified_hashes'].items()):raise ValueError('Source changed')
    cmds=[['/opt/homebrew/bin/cmake','-S',str(work/'source'),'-B',str(work/'native'),
           '-DCMAKE_BUILD_TYPE=Release','-DCMAKE_POLICY_VERSION_MINIMUM=3.5',
           '-DPYTHON_EXECUTABLE=/opt/homebrew/opt/python@3.12/bin/python3.12',
           '-DPYTHON_INCLUDE_DIR=/opt/homebrew/opt/python@3.12/Frameworks/Python.framework/Versions/3.12/include/python3.12',
           '-DCMAKE_OSX_ARCHITECTURES=arm64'],
          ['/opt/homebrew/bin/cmake','--build',str(work/'native'),'--target','coremlpython','-j','4']]
    for index,cmd in enumerate(cmds):
      start=time.perf_counter();item=dict(argv=prefix+cmd);report['commands'].append(item)
      with (work/f'build-{index}-stdout.log').open('wb') as out,(work/f'build-{index}-stderr.log').open('wb') as err:
        proc=subprocess.Popen(prefix+cmd,stdout=out,stderr=err,cwd=ROOT)
        try:item['exit_code']=proc.wait(timeout=600)
        except subprocess.TimeoutExpired:
          proc.terminate();item['term_sent']=True
          try:item['exit_after_term']=proc.wait(timeout=30)
          except subprocess.TimeoutExpired:item['exit_after_term']='UNVERIFIED'
          raise
      item.update(elapsed_s=time.perf_counter()-start,streams_closed=True)
      if item['exit_code']!=0:raise RuntimeError('Native build command failed')
    library=work/'native/libcoremlpython.dylib';target=work/'site/coremltools/libcoremlpython.so'
    shutil.copy2(library,target)
    report.update(status='PASS',gates=dict(native_build_exit_zero=True,task_local_copy_exact=sha(library)==sha(target)),
        binary_sha256=sha(target),binary=str(target))
    return 0
  except Exception as exc:report['error']=repr(exc);return 1
  finally:
    ticker.stop();report.update(thermal_end=thermal_state(),storage_after={v:shutil.disk_usage(v)._asdict() for v in ('/',str(build))})
    (work/'build-gate.json').write_text(json.dumps(report,indent=2));print(work/'build-gate.json')

if __name__=='__main__':raise SystemExit(main())
