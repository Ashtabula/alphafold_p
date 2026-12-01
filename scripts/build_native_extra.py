"""Build the isolated Stage 2 bridge, preserving the Rank 1 binary."""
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
  p=argparse.ArgumentParser();p.add_argument('--receipt',required=True);p.add_argument('--revision',type=int,default=1);a=p.parse_args();build,_=configure();work=build/'native-extra';suffix='' if a.revision==1 else '-v'+str(a.revision)
  for key,name in [('CLANG_MODULE_CACHE_PATH','clang-cache'),('SWIFT_MODULECACHE_PATH','swift-cache')]:
    (build/name).mkdir(exist_ok=True);os.environ[key]=str(build/name)
  from scripts.benchmark_macos_gfp_scale import HeartbeatTicker
  ticker=HeartbeatTicker('building');ticker.start()
  prefix=['/opt/homebrew/opt/python@3.12/bin/python3.12','-I','/Volumes/WD/Codes/loop/state/aimtellect/releases/7c121964fa8243845c2e3b04db3cae6505786a04/scripts/checked_step.py','--context',str(ROOT/'.loop/runtime/gate-evidence/917b612e7d61758f/2/context.json'),'--context-sha256','14ec0777832b68259f5f110763aaaed36944f12d5b2c55eb00254fd6cd4313e1','run','--require',a.receipt,'--']
  report=dict(status='FAIL',gates={},commands=[],storage_before={v:shutil.disk_usage(v)._asdict() for v in ('/',str(build))})
  try:
    gate=json.loads((work/('source-gate'+suffix+'.json')).read_text())
    if gate['status']!='PASS' or not all(gate['gates'].values()) or not all(digest(work/'source'/n)==h for n,h in gate['modified_hashes'].items()):raise ValueError('Stage 2 source gate failed')
    commands=[['/opt/homebrew/bin/cmake','-S',str(work/'source'),'-B',str(work/'native'),'-DCMAKE_BUILD_TYPE=Release','-DCMAKE_POLICY_VERSION_MINIMUM=3.5','-DPYTHON_EXECUTABLE=/opt/homebrew/opt/python@3.12/bin/python3.12','-DPYTHON_INCLUDE_DIR=/opt/homebrew/opt/python@3.12/Frameworks/Python.framework/Versions/3.12/include/python3.12','-DCMAKE_OSX_ARCHITECTURES=arm64','-DCMAKE_CXX_FLAGS=-fmodules-cache-path='+str(build/'clang-cache')],['/opt/homebrew/bin/cmake','--build',str(work/'native'),'--target','coremlpython','-j','4']]
    for i,cmd in enumerate(commands):
      item=dict(argv=prefix+cmd);report['commands'].append(item);start=time.perf_counter()
      with (work/f'build-{i}{suffix}-stdout.log').open('wb') as out,(work/f'build-{i}{suffix}-stderr.log').open('wb') as err:
        proc=subprocess.Popen(prefix+cmd,cwd=ROOT,stdout=out,stderr=err)
        try:item['exit_code']=proc.wait(timeout=600)
        except subprocess.TimeoutExpired:
          proc.terminate();item['term_sent']=True
          try:item['exit_after_term']=proc.wait(timeout=30)
          except subprocess.TimeoutExpired:item['exit_after_term']='UNVERIFIED'
          raise
      item.update(elapsed_s=time.perf_counter()-start,streams_closed=True)
      if item['exit_code']:raise RuntimeError('Isolated Stage 2 bridge build failed')
    target=work/'site/coremltools/libcoremlpython.so';shutil.copy2(work/'native/libcoremlpython.dylib',target)
    report['gates']=dict(build_exit_zero=True,binary_copy_exact=digest(target)==digest(work/'native/libcoremlpython.dylib'),rank1_unchanged=digest(build/'native-main/site/coremltools/libcoremlpython.so')=='e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b')
    report.update(status='PASS' if all(report['gates'].values()) else 'FAIL',binary=str(target),binary_sha256=digest(target),source_gate_sha256=digest(work/('source-gate'+suffix+'.json')))
  except Exception as exc:report['error']=repr(exc)
  finally:
    ticker.stop();report['storage_after']={v:shutil.disk_usage(v)._asdict() for v in ('/',str(build))};(work/('build-gate'+suffix+'.json')).write_text(json.dumps(report,indent=2));print(work/('build-gate'+suffix+'.json'))
  return 0 if report['status']=='PASS' else 1
if __name__=='__main__':raise SystemExit(main())
