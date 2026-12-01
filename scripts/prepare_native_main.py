"""Verify retained inputs and prepare an isolated native handoff experiment."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure

ARCHIVE=ROOT.parent/'alphafold_ane_gpu_parity_20261201_015150_222388Z/.loop/runtime/runner/d3b0750b69640650cab32a4ce644fa32/build'
def digest(p):
  h=hashlib.sha256()
  with Path(p).open('rb') as f:
    for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
  return h.hexdigest()

def main():
  build,_=configure();work=build/'native-main';work.mkdir(exist_ok=False)
  report=dict(status='FAIL',gates={},archive=str(ARCHIVE),storage_before={p:shutil.disk_usage(p)._asdict() for p in ('/',str(build))})
  try:
    expected={'gfp_inputs/uniref.a3m':'880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94',
      'gfp_inputs/params/params_model_3_ptm.npz':'b53a724294cdd46a45d530b306bced8e429ffee74a4f9a2a897551b30966c415',
      'parity-c3-oracle/manifest.json':'8c98cb461f0c9168dd8a914677683fdd0aa035b096d6493c021ec6e0efbe1dd6',
      'parity-c5-fp16-bridge/site/coremltools/libcoremlpython.so':'0aed351d2d8a519d36789a157477c16caea3bd39e65fa8a06a2f4f12ef46b7ac'}
    report['verified_hashes']={n:digest(ARCHIVE/n) for n in expected}
    for n,h in expected.items():
      report['gates'][n]=report['verified_hashes'][n]==h
    manifest=json.loads((ARCHIVE/'parity-c3-oracle/manifest.json').read_text())
    report['gates']['oracle_files']=all(digest(ARCHIVE/'parity-c3-oracle'/n)==h for n,h in manifest.items())
    old=ARCHIVE/'parity-c5-fp16-bridge'
    source_gate=json.loads((old/'source-gate.json').read_text());binary_gate=json.loads((old/'build-gate.json').read_text())
    report['gates']['prior_source_gates']=all(source_gate['gates'].values()) and all(binary_gate['gates'].values())
    report['gates']['prior_source_hashes']=all(digest(old/'source'/n)==h for n,h in source_gate['modified_hashes'].items())
    if not all(report['gates'].values()):raise ValueError('Retained provenance verification failed')
    shutil.copytree(old/'source',work/'source')
    shutil.copytree(old/'site',work/'site')
    target=work/'source/coremlpython/CoreMLPython.mm';text=target.read_text()
    marker='void defineModel(py::module& m)'
    # Place class before the binding initializer, and bind in that initializer.
    idx=text.index('PYBIND11_PLUGIN') if 'PYBIND11_PLUGIN' in text else -1
    if idx<0:raise ValueError('Binding initializer not found')
    text=text[:idx]+'#include "NativeMainStack.inc"\n\n'+text[idx:]
    needle='py::class_<Model>(m, "_MLModelProxy")'
    assert text.count(needle)==1
    text=text.replace(needle,'bindNativeMainStack(m);\n    '+needle);target.write_text(text)
    shutil.copy2(ROOT/'scripts/native_main_stack.inc',work/'source/coremlpython/NativeMainStack.inc')
    cmake=work/'source/CMakeLists.txt';cmake.write_text(cmake.read_text().replace(str(ARCHIVE/'tmp'),str(build/'tmp')))
    for key,name in [('CLANG_MODULE_CACHE_PATH','clang-cache'),('SWIFT_MODULECACHE_PATH','swift-cache')]:
      (build/name).mkdir(exist_ok=True);os.environ[key]=str(build/name)
    if not (build/'gfp_inputs').exists():(build/'gfp_inputs').symlink_to(ARCHIVE/'gfp_inputs',target_is_directory=True)
    report['modified_hashes']={str(p.relative_to(work/'source')):digest(p) for p in [target,cmake,work/'source/coremlpython/NativeMainStack.inc']}
    report.update(status='PASS',source=str(work/'source'),original_source_gate=source_gate,original_build_gate=binary_gate)
  finally:
    report['storage_after']={p:shutil.disk_usage(p)._asdict() for p in ('/',str(build))}
    (work/'source-gate.json').write_text(json.dumps(report,indent=2));print(work/'source-gate.json')
if __name__=='__main__':main()
