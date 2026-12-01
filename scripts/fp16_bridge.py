"""Explicit opt-in selection of hash-bound, task-local native fp16 binding."""
import hashlib
import json
from pathlib import Path
import sys


def enable(build, *, native_main=False):
  if 'coremltools' in sys.modules:raise RuntimeError('Bridge must be selected before Core ML imports')
  work=Path(build)/('native-main' if native_main else 'parity-c5-fp16-bridge')
  gate=json.loads((work/'build-gate.json').read_text())
  if gate['status']!='PASS' or not all(gate['gates'].values()):raise ValueError('Native bridge build failed')
  target=work/'site/coremltools/libcoremlpython.so'
  if hashlib.sha256(target.read_bytes()).hexdigest()!=gate['binary_sha256']:raise ValueError('Native bridge hash mismatch')
  sys.path.insert(0,str(work/'site'))
  return dict(binary=str(target),sha256=gate['binary_sha256'],scope='Task-local experimental fp16 bridge; retained installation unchanged')
