"""Reuse the retained scientific environment read-only; write scratch locally."""
import os
from pathlib import Path
import sys
import site

ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT.parent / 'alphafold_ane_gpt_20261130_185010_650856Z'
if not PRIOR.is_dir():
  # A fresh remote source clone is nested below this task's runtime directory.
  PRIOR = next(parent / 'alphafold_ane_gpt_20261130_185010_650856Z'
               for parent in ROOT.parents
               if (parent / 'alphafold_ane_gpt_20261130_185010_650856Z').is_dir())
PRIOR_BUILD = PRIOR / '.loop/runtime/runner/8e932f85d1e5b6c3508f1abf50c3ed21/build'

def configure():
  sys.dont_write_bytecode = True
  sys.path.insert(0, str(ROOT))
  # Retained dependency code and patched Core ML binding, not prior project code.
  dependency_site = PRIOR / '.loop/runtime/venv/lib/python3.12/site-packages'
  site.addsitedir(str(dependency_site))
  sys.path.insert(1, str(dependency_site))
  build = Path(os.environ['LOOP_BUILD_ROOT'])
  for key, name in (('TMPDIR','tmp'),('TMP','tmp'),('TEMP','tmp'),
                    ('XDG_CACHE_HOME','cache'),('MPLCONFIGDIR','matplotlib'),
                    ('PIP_CACHE_DIR','pip-cache')):
    path=build/name
    path.mkdir(parents=True,exist_ok=True)
    os.environ[key]=str(path)
  os.environ.setdefault('MPLBACKEND','Agg')
  return build, dependency_site
