"""Configure existing verified installation/assets without downloads or rebuilds."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]

def sha(path):
  with path.open('rb') as source:
    return hashlib.file_digest(source, 'sha256').hexdigest()

def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--dependency-build', required=True, type=Path,
      help='Verified build containing cleanroom/venv, native-main and bridge receipts')
  parser.add_argument('--inputs', required=True, type=Path,
      help='Directory containing gfp.fasta, uniref.a3m and params/params_model_3_ptm.npz')
  parser.add_argument('--stereo-properties', required=True, type=Path)
  parser.add_argument('--control', type=Path, help='Optional archived parity-c7-cli-gpu directory')
  parser.add_argument('--build-dir', type=Path, default=ROOT/'.loop/runtime/direct')
  args = parser.parse_args()
  config_path = ROOT/'direct_run.json'
  if config_path.exists():
    parser.error('direct_run.json already exists; preserve it and use a separate source clone')
  build = args.build_dir.expanduser().resolve()
  if not build.is_relative_to(ROOT/'.loop/runtime'):
    parser.error('--build-dir must be inside this clone under .loop/runtime')
  dependency = args.dependency_build.expanduser().resolve()
  inputs = args.inputs.expanduser().resolve()
  python = dependency/'cleanroom/venv/bin/python'
  if not python.is_file():
    parser.error('Verified Python installation is absent')
  checks = [
      (inputs/'gfp.fasta', 'b88d4d8468aa3e84aa727bb8a976053c2634392897b6ca117afd28c5f2bf5dc1'),
      (inputs/'uniref.a3m', '880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94'),
      (inputs/'params/params_model_3_ptm.npz', 'b53a724294cdd46a45d530b306bced8e429ffee74a4f9a2a897551b30966c415'),
      (args.stereo_properties.resolve(), '24510899eeb49167cffedec8fa45363a4d08279c0c637a403b452f7d0ac09451'),
      (dependency/'native-main/site/coremltools/libcoremlpython.so', 'c6b4801efbcf5e0054f3be2272983e2c15b8bf82d5088a4ac47fe14cdcfe110b'),
      (dependency/'cleanroom/venv/lib/python3.12/site-packages/coremltools/libcoremlpython.so', 'db697fc302e794284e39fae5b178a26a60dc4e848080434567e3b68681119aee')]
  for name, expected in [
      ('source-gate.json', '5bb7b050b59beed099a81ab1704e2fadaf9c1a7c27b4e25eb6576532e85ffbed'),
      ('build-gate.json', '40a97dea0fabfac545f7ea95c2935839a8df82986eb5966fc865436774019e14'),
      ('activation-gate.json', '2821e27e77e4877a5e03cf23e8a9d9dab99606f2c70d9d64fee9fc9619e67b20')]:
    checks.append((dependency/'cleanroom/bridge'/name, expected))
  records = []
  for path, expected in checks:
    actual = sha(path)
    if actual != expected:
      raise ValueError(f'Asset SHA256 mismatch: {path}')
    records.append(dict(path=str(path), sha256=actual))
  sys.path.insert(0, str(ROOT))
  from alphafold.model.macos_coreml_stack_builder import _native_main_bridge_hash
  _native_main_bridge_hash(dependency)
  destination = ROOT/'alphafold/common/stereo_chemical_props.txt'
  if destination.exists() and sha(destination) != checks[3][1]:
    raise ValueError('Existing stereo properties differ; refusing to overwrite')
  if (build/'gfp_inputs').exists():
    raise ValueError('Input destination exists; choose a new build directory')
  build.mkdir(parents=True, exist_ok=True)
  (build/'gfp_inputs').symlink_to(inputs, target_is_directory=True)
  if not destination.exists():
    shutil.copyfile(args.stereo_properties, destination)
  config = dict(build=str(build), dependency_build=str(dependency), python=str(python))
  if args.control:
    config['control'] = str(args.control.expanduser().resolve())
  config_path.write_text(json.dumps(config, indent=2))
  (build/'setup-assets.json').write_text(json.dumps(dict(
      status='PASS', gates={'asset_hashes': True, 'receipt_chain': True},
      assets=records, executable_reuse=True, fresh_native_build=False), indent=2))
  print('Configured', config_path)
  print('Next: python3 scripts/direct_run.py --mode verify')
  print('Then: python3 scripts/direct_run.py')

if __name__ == '__main__':
  main()
