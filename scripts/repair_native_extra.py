"""Preserve first failed Extra harness, then stage scoped byte-access repair."""
import json
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure
from scripts.prepare_native_main import digest
build,_=configure();work=build/'native-extra';history=work/'locked-buffer-history';history.mkdir(exist_ok=False)
for p in (work/'source/coremlpython/NativeExtraChunks.inc',work/'site/coremltools/libcoremlpython.so',work/'native/libcoremlpython.dylib'):
  shutil.copy2(p,history/p.name)
original=json.loads((work/'source-gate.json').read_text());new=dict(original)
shutil.copy2(ROOT/'scripts/native_extra_chunks.inc',work/'source/coremlpython/NativeExtraChunks.inc')
new['modified_hashes']={n:digest(work/'source'/n) for n in original['modified_hashes']}
new['repair']=dict(failed_report=str(work/'active-ne-serial/report.json'),failed_report_sha256=digest(work/'active-ne-serial/report.json'),original_source_gate_sha256=digest(work/'source-gate.json'),
  reason='Public scoped getBytesWithHandler/getMutableBytesWithHandler releases IOSurface locks before backing reuse',
  retained_original_binary_sha256=digest(history/'libcoremlpython.so'),graphs_and_inputs_unchanged=True)
new['gates']=dict(original['gates'],scoped_byte_access_only='dataPointer' not in (work/'source/coremlpython/NativeExtraChunks.inc').read_text(),original_binary_retained=digest(history/'libcoremlpython.so')==json.loads((work/'build-gate.json').read_text())['binary_sha256'])
new['status']='PASS' if all(new['gates'].values()) else 'FAIL'
(work/'source-gate-v2.json').write_text(json.dumps(new,indent=2));print(work/'source-gate-v2.json')
