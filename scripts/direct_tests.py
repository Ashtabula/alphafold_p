"""Only affected contracts; no biological baselines or operator sweeps."""
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.cleanroom_environment import configure
build,_=configure()
import pytest
files=['alphafold/model/macos_coreml_shapes_test.py',
       'alphafold/model/macos_coreml_stack_builder_test.py',
       'alphafold/model/macos_coreml_native_stack_test.py','run_alphafold_test.py']
sources=[*ROOT.joinpath('alphafold').rglob('*.py'),*ROOT.joinpath('scripts').glob('*.py'),ROOT/'run_alphafold.py']
hashes=lambda:{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
before=hashes()
code=pytest.main(['--rootdir',str(ROOT),'-o','cache_dir='+str(build/'pytest'),
    '--basetemp',str(build/'pytest-tmp'),'-q',*files,
    '-k','not generalized_full_stages_against_haiku',
    '--junitxml='+str(build/'targeted.xml'),*sys.argv[1:]])
gates=dict(tests_exit_zero=code==0,source_unchanged_during_tests=before==hashes())
report=dict(status='PASS' if all(gates.values()) else 'FAIL',gates=gates,
    pytest_exit_code=int(code),source_sha256=before,excluded='Previously passed full-stage operator sweep')
(build/'targeted-gate.json').write_text(json.dumps(report,indent=2))
raise SystemExit(int(code) or int(not all(gates.values())))
