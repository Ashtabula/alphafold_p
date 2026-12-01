"""Preserve build failure and stage a bounded source repair for fresh checking."""
import json
from pathlib import Path
import shutil
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure
from scripts.prepare_native_main import digest
build,_=configure();work=build/'native-main';history=work/('history-'+str(time.time_ns()));history.mkdir()
for pattern in ('build-*.json','build-*.log','source-gate.json'):
  for path in work.glob(pattern):shutil.copy2(path,history/path.name)
for name in ('site/coremltools/libcoremlpython.so','native/libcoremlpython.dylib'):
  path=work/name
  if path.exists():shutil.copy2(path,history/path.name)
gate=json.loads((work/'source-gate.json').read_text())
shutil.copy2(work/'source/coremlpython/NativeMainStack.inc',history/'NativeMainStack.inc')
shutil.copy2(ROOT/'scripts/native_main_stack.inc',work/'source/coremlpython/NativeMainStack.inc')
gate['modified_hashes']['coremlpython/NativeMainStack.inc']=digest(work/'source/coremlpython/NativeMainStack.inc')
gate['repair_history']=str(history)
gate['gates']['repair_staged_exact']=digest(ROOT/'scripts/native_main_stack.inc')==gate['modified_hashes']['coremlpython/NativeMainStack.inc']
(work/'source-gate.json').write_text(json.dumps(gate,indent=2));print(work/'source-gate.json')
