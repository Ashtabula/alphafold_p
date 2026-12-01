"""Restore the exact retained test table; pinned upstream equivalence unverified."""
import hashlib
import json
import os
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]


def main():
  build=Path(os.environ['LOOP_BUILD_ROOT'])
  source=ROOT.parent/'alphafold_ane_further_reviewed_20261201_113037_343299Z/alphafold/common/stereo_chemical_props.txt'
  expected='24510899eeb49167cffedec8fa45363a4d08279c0c637a403b452f7d0ac09451'
  sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
  gates=dict(retained_table_exact=sha(source)==expected)
  if gates['retained_table_exact']:
    target=build/'testdata/stereo_chemical_props.txt';target.parent.mkdir(exist_ok=True)
    if not target.exists():shutil.copyfile(source,target)
    link=ROOT/'alphafold/common/stereo_chemical_props.txt'
    if not link.exists():link.symlink_to(target)
    gates['staged_table_exact']=sha(target)==expected
    gates['package_table_exact']=sha(link)==expected
  report=dict(status='PASS' if all(gates.values()) else 'FAIL',gates=gates,
      retained_source=str(source),sha256=expected,
      provenance='Previously accepted retained community fallback; equivalence to pinned original upstream bytes remains UNVERIFIED',
      engineering_acceptance='NOT_VERIFIED')
  path=build/'shape-testdata.json'
  if path.exists():raise FileExistsError('Preserve existing table evidence')
  path.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
  return 0 if all(gates.values()) else 1


if __name__=='__main__':raise SystemExit(main())
