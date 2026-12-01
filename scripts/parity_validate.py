"""Run all current source tests, including notebooks, masks, fallback and CLI."""
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure
configure()
from scripts import run_macos_validation

if __name__=='__main__':
  label=sys.argv[1] if len(sys.argv)>1 else 'parity-c1-local'
  tests=sorted((ROOT/'alphafold').rglob('*_test.py'))+[ROOT/'run_alphafold_test.py']+sorted((ROOT/'scripts').glob('*_test.py'))
  sys.argv=[str(ROOT/'scripts/run_macos_validation.py'),'--label',label,*map(str,tests)]
  raise SystemExit(run_macos_validation.main())
