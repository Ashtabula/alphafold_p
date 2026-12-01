"""Use the hash-verified retained installation; keep all explicit writes local."""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
from scripts.direct_config import load_config
CONFIG = load_config()
ARCHIVE = Path(CONFIG['control']).parent if CONFIG.get('control') else None

def digest(path):
  with Path(path).open('rb') as source:
    return hashlib.file_digest(source, 'sha256').hexdigest()

def configure():
  build = Path(CONFIG['build'])
  dependency = Path(CONFIG['dependency_build'])/'cleanroom/venv'
  if Path(sys.prefix).resolve() != dependency.resolve():
    raise ValueError('Use the verified retained cleanroom Python')
  if any('site-packages' in p and not Path(p).resolve().is_relative_to(dependency) for p in sys.path):
    raise ValueError('Unverified dependency site-packages on sys.path')
  sys.dont_write_bytecode = True
  os.environ.pop('PYTHONPATH', None)
  os.environ['LOOP_BUILD_ROOT'] = str(build)  # Legacy harness compatibility, explicit config.
  for key, name in [('TMPDIR','tmp'),('TMP','tmp'),('TEMP','tmp'),
                    ('XDG_CACHE_HOME','cache'),('MPLCONFIGDIR','matplotlib'),
                    ('CLANG_MODULE_CACHE_PATH','clang-cache'),('SWIFT_MODULECACHE_PATH','swift-cache')]:
    path=build/name; path.mkdir(parents=True,exist_ok=True); os.environ[key]=str(path)
  os.environ.setdefault('MPLBACKEND','Agg')
  return build, dependency
