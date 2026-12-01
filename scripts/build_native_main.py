"""Build isolated bridge via hash-bound checked native commands."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure
from scripts.prepare_native_main import digest

def main():
  p=argparse.ArgumentParser();p.add_argument('--receipt',required=True);a=p.parse_args()
  build,_=configure();work=build/'native-main'
  for key,name in [('CLANG_MODULE_CACHE_PATH','clang-cache'),('SWIFT_MODULECACHE_PATH','swift-cache')]:
    (build/name).mkdir(exist_ok=True);os.environ[key]=str(build/name)
  from scripts.benchmark_macos_gfp_scale import HeartbeatTicker
  from scripts.native_thermal import thermal_state
  ticker=HeartbeatTicker('building');ticker.start()
  prefix=['/opt/homebrew/opt/python@3.12/bin/python3.12','-I','/Volumes/WD/Codes/loop/state/aimtellect/releases/7c121964fa8243845c2e3b04db3cae6505786a04/scripts/checked_step.py',
    '--context',str(ROOT/'.loop/runtime/gate-evidence/917b612e7d61758f/1/context.json'),'--context-sha256','891953ba104bef47b03da56fdceeb612da5426b0cef163feba609e599887d984','run','--require',a.receipt,'--']
  report=dict(status='FAIL',commands=[],thermal_start=thermal_state(),storage_before={v:shutil.disk_usage(v)._asdict() for v in ('/',str(build))})
  try:
    gate=json.loads((work/'source-gate.json').read_text())
    if not all(gate['gates'].values()) or not all(digest(work/'source'/n)==h for n,h in gate['modified_hashes'].items()):raise ValueError('Source integrity failed')
    commands=[['/opt/homebrew/bin/cmake','-S',str(work/'source'),'-B',str(work/'native'),'-DCMAKE_BUILD_TYPE=Release','-DCMAKE_POLICY_VERSION_MINIMUM=3.5',
      '-DPYTHON_EXECUTABLE=/opt/homebrew/opt/python@3.12/bin/python3.12','-DPYTHON_INCLUDE_DIR=/opt/homebrew/opt/python@3.12/Frameworks/Python.framework/Versions/3.12/include/python3.12',
      '-DCMAKE_OSX_ARCHITECTURES=arm64','-DCMAKE_CXX_FLAGS=-fmodules-cache-path='+str(build/'clang-cache')],
      ['/opt/homebrew/bin/cmake','--build',str(work/'native'),'--target','coremlpython','-j','4']]
    for i,cmd in enumerate(commands):
      item=dict(argv=prefix+cmd);report['commands'].append(item);start=time.perf_counter()
      with (work/f'build-{i}-stdout.log').open('wb') as out,(work/f'build-{i}-stderr.log').open('wb') as err:
        proc=subprocess.Popen(prefix+cmd,cwd=ROOT,stdout=out,stderr=err)
        try:item['exit_code']=proc.wait(timeout=600)
        except subprocess.TimeoutExpired:
          proc.terminate();item['term_sent']=True
          try:item['exit_after_term']=proc.wait(timeout=30)
          except subprocess.TimeoutExpired:item['exit_after_term']='UNVERIFIED'
          raise
      item.update(elapsed_s=time.perf_counter()-start,streams_closed=True)
      if item['exit_code']!=0:raise RuntimeError('Native build failed')
    target=work/'site/coremltools/libcoremlpython.so';shutil.copy2(work/'native/libcoremlpython.dylib',target)
    report.update(status='PASS',gates=dict(native_build_exit_zero=True,binary_copy_exact=digest(target)==digest(work/'native/libcoremlpython.dylib')),
      binary=str(target),binary_sha256=digest(target),source_gate_sha256=digest(work/'source-gate.json'))
  except Exception as exc:report['error']=repr(exc)
  finally:
    ticker.stop();report.update(thermal_end=thermal_state(),storage_after={v:shutil.disk_usage(v)._asdict() for v in ('/',str(build))})
    (work/'build-gate.json').write_text(json.dumps(report,indent=2));print(work/'build-gate.json')
  return 0 if report['status']=='PASS' else 1
if __name__=='__main__':raise SystemExit(main())
