"""Verify the actual reused interpreter, package origins and binary receipt."""
import hashlib
import importlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.cleanroom_environment import configure, CONFIG, digest
build,dependency=configure()
names=['numpy','jax','haiku','openmm','coremltools','alphafold.model.macos_coreml']
origins={n:str(Path(importlib.import_module(n).__file__).resolve()) for n in names}
from alphafold.model.macos_coreml_stack_builder import _native_main_bridge_hash
gates=dict(python312=sys.version_info[:2]==(3,12),
    current_project=Path(origins[names[-1]]).is_relative_to(ROOT),
    dependencies=all(Path(origins[n]).is_relative_to(dependency) for n in names[:-1]),
    custom_receipts=_native_main_bridge_hash(CONFIG['dependency_build'])=='c6b4801efbcf5e0054f3be2272983e2c15b8bf82d5088a4ac47fe14cdcfe110b',
    stock_binary=digest(Path(origins['coremltools']).parent/'libcoremlpython.so')=='db697fc302e794284e39fae5b178a26a60dc4e848080434567e3b68681119aee')
report=dict(status='PASS' if all(gates.values()) else 'FAIL',gates=gates,origins=origins,
    python=sys.version,executable=sys.executable,prefix=sys.prefix,executable_sha256=digest(Path(sys.executable)))
(build/'origins.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
raise SystemExit(int(not all(gates.values())))
