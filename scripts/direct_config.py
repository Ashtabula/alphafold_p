"""Machine-local installation paths; no Controller environment is required."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_config():
  path = Path(os.environ.get('ALPHAFOLD_DIRECT_CONFIG', ROOT/'direct_run.json')).expanduser().resolve()
  if not path.is_file():
    raise ValueError('Configure this clone with scripts/setup_direct_run.py first; see DIRECT_RUN.md')
  config = json.loads(path.read_text())
  for key in ('build', 'dependency_build', 'python', 'control'):
    if key in config:
      value = Path(config[key]).expanduser()
      value = value if value.is_absolute() else path.parent / value
      # Python uses the invoked venv path to find pyvenv.cfg.
      config[key] = os.path.abspath(value) if key == 'python' else str(value.resolve())
  if not Path(config['build']).is_relative_to(ROOT/'.loop/runtime'):
    raise ValueError('Explicit build/cache/output paths must stay inside this clone under .loop/runtime')
  return config
