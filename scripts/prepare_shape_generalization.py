"""Verify retained assets, stage the verified bridge, and record live resources."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from parity_environment import configure


def main():
  build, _ = configure()
  from native_thermal import thermal_state
  import psutil
  prior = ROOT.parent / 'alphafold_ane_further_reviewed_20261201_113037_343299Z/.loop/runtime/runner/c9129c340c178753cb600857a33d9c1f/build'
  expected = {
      'native-main/site/coremltools/libcoremlpython.so': 'e52538f002edef53ac70515d3634065de848c73fe2991cb2d3a001cb6f73701b',
      'gfp_inputs/params/params_model_3_ptm.npz': 'b53a724294cdd46a45d530b306bced8e429ffee74a4f9a2a897551b30966c415',
      'gfp_inputs/uniref.a3m': '880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94',
  }
  assets = {}
  for name, sha in expected.items():
    source = prior / name
    actual = hashlib.file_digest(source.open('rb'), 'sha256').hexdigest()
    assets[name] = dict(source=str(source), sha256=actual, matches=actual == sha)
  gates = {name: item['matches'] for name, item in assets.items()}
  if all(gates.values()):
    target = build / 'native-main/site'
    if not target.exists():
      shutil.copytree(prior / 'native-main/site', target)
    staged = target / 'coremltools/libcoremlpython.so'
    gates['staged_bridge_matches'] = hashlib.file_digest(staged.open('rb'), 'sha256').hexdigest() == expected['native-main/site/coremltools/libcoremlpython.so']
    # Symlinks expose frozen scientific inputs read-only to project code; no
    # writes to these targets are performed by this work order.
    link = build / 'gfp_inputs'
    if not link.exists():
      link.symlink_to(prior / 'gfp_inputs', target_is_directory=True)
  observations = {}
  for argv in (['/usr/bin/memory_pressure'], ['/usr/sbin/sysctl', 'vm.swapusage']):
    result = subprocess.run(argv, capture_output=True, text=True, timeout=15)
    observations[' '.join(argv)] = dict(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
  report = dict(status='PASS' if all(gates.values()) else 'FAIL', gates=gates,
      assets=assets, memory=psutil.virtual_memory()._asdict(), swap=psutil.swap_memory()._asdict(),
      thermal_state=thermal_state(), observations=observations,
      storage={p: shutil.disk_usage(p)._asdict() for p in ('/', '/Volumes/WD')},
      build_root=str(build), tmpdir=os.environ['TMPDIR'], engineering_acceptance='NOT_VERIFIED')
  path = build / 'shape-assets.json'
  path.write_text(json.dumps(report, indent=2))
  print(json.dumps(report, indent=2))
  return 0 if all(gates.values()) else 1


if __name__ == '__main__':
  raise SystemExit(main())
