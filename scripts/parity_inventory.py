"""Read-only runtime/input admission for the new ANE parity Goal."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import argparse
import importlib

from parity_environment import configure

ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT.parent / 'alphafold_ane_gpt_20261130_185010_650856Z'
PRIOR_BUILD = PRIOR / '.loop/runtime/runner/8e932f85d1e5b6c3508f1abf50c3ed21/build'

def sha(path):
  with path.open('rb') as stream:
    return hashlib.file_digest(stream, 'sha256').hexdigest()

def main():
  parser=argparse.ArgumentParser()
  parser.add_argument('--prepare-retained',action='store_true')
  parser.add_argument('--verify-imports',action='store_true')
  args=parser.parse_args()
  if args.prepare_retained:
    build, dependency_site=configure()
    inputs=build/'gfp_inputs'
    for name in ('uniref.a3m','gfp.fasta','params-receipt.json','msa-receipt.json',
                 'msa-result.tar.gz','params/params_model_3_ptm.npz'):
      target=inputs/name
      target.parent.mkdir(parents=True,exist_ok=True)
      original=PRIOR_BUILD/'gfp_inputs'/name
      if not target.exists(): shutil.copyfile(original,target)
      if sha(target)!=sha(original): raise ValueError('Retained copy mismatch: '+name)
    target=ROOT/'alphafold/common/stereo_chemical_props.txt'
    original=PRIOR/'alphafold/common/stereo_chemical_props.txt'
    if not target.exists(): shutil.copyfile(original,target)
    if sha(target)!=sha(original): raise ValueError('Chemical table copy mismatch')
  build = Path(os.environ['LOOP_BUILD_ROOT'])
  build.mkdir(parents=True, exist_ok=True)
  source = json.loads((ROOT / '.loop/checkout-source.json').read_text())
  packages = {}
  for name in ('jax','jaxlib','coremltools','tensorflow','numpy','pytest','openmm','pdbfixer'):
    try: packages[name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError: packages[name] = None
  inputs = PRIOR_BUILD / 'gfp_inputs'
  receipt = json.loads((inputs / 'params-receipt.json').read_text())
  baseline = json.loads((PRIOR_BUILD / 'cycle4-compact-r3/report.json').read_text())
  hashes = {name:sha(inputs/name) for name in
            ('uniref.a3m','gfp.fasta','params/params_model_3_ptm.npz','params-receipt.json')}
  gates = dict(admitted_commit=source['commit']=='6b37c3f5f5d293e37548d114e62a53b0356376c8',
      private_repository=source['repository']=='Ashtabula/alphafold_p',
      dependencies_present=all(packages.values()),
      retained_msa_matches_fastest_baseline=hashes['uniref.a3m']==baseline['msa_sha256'],
      retained_weights_match_receipt=hashes['params/params_model_3_ptm.npz']==receipt['parameter_sha256'],
      official_archive_receipt=receipt['archive_sha256']=='36d4b0220f3c735f3296d301152b738c9776d16981d054845a68a1370b26cfe3',
      chemical_table_present=(ROOT/'alphafold/common/stereo_chemical_props.txt').exists(),
      external_build_root=build.is_relative_to(ROOT) and str(build).startswith('/Volumes/WD/'))
  report = dict(status='PASS' if all(gates.values()) else 'FAIL',gates=gates,
      source=source,packages=packages,python=sys.executable,platform=platform.platform(),
      sys_path=sys.path,environment={k:os.environ.get(k) for k in
          ('LOOP_BUILD_ROOT','TMPDIR','TMP','TEMP','PYTHONPATH','CLANG_MODULE_CACHE_PATH','SWIFT_MODULECACHE_PATH')},
      retained_input_root=str(inputs),input_sha256=hashes,
      prior_report_sha256=sha(PRIOR_BUILD/'cycle4-compact-r3/report.json'),
      historical_baseline={k:baseline.get(k) for k in ('warm_predict_s','warm_mean_plddt','warm_ptm','msa_raw_rows','msa_unique_rows','settings')},
      storage={p:shutil.disk_usage(p)._asdict() for p in ('/',str(build))},
      engineering_acceptance='NOT_VERIFIED')
  report['reused_dependency_site']=str(dependency_site) if args.prepare_retained else None
  if args.verify_imports:
    imports={}
    for name in ('jax','coremltools','tensorflow','openmm','pdbfixer','alphafold.model.model'):
      try: imports[name]=dict(path=importlib.import_module(name).__file__,error=None)
      except Exception as exc: imports[name]=dict(error=repr(exc))
    gates['runtime_imports_work']=all(item['error'] is None for item in imports.values())
    report['imports']=imports
    report['status']='PASS' if all(gates.values()) else 'FAIL'
  report['chemical_table_equivalence']='Retained community fallback; original pinned upstream byte equivalence remains unverified'
  out=ROOT/('.loop/runtime/parity-input-admission-repaired.json' if args.prepare_retained else '.loop/runtime/parity-input-admission.json')
  if args.verify_imports: out=ROOT/'.loop/runtime/parity-runtime-admission-v2.json'
  out.write_text(json.dumps(report,indent=2))
  print(out.read_text())
  return 0 if all(gates.values()) else 1

if __name__=='__main__': raise SystemExit(main())
