"""Run current-checkout tests with durable evidence and task-local scratch."""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = Path(os.environ.get('LOOP_BUILD_ROOT', ROOT / '.loop/runtime/build')) / 'test-evidence'


def write_json(path, value):
  temporary = path.with_suffix(path.suffix + '.tmp')
  temporary.write_text(json.dumps(value, indent=2))
  temporary.replace(path)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--preflight', action='store_true')
  parser.add_argument('--retained-environment', action='store_true')
  parser.add_argument('--native-fp16-bridge', action='store_true')
  parser.add_argument('--summarize', action='store_true')
  parser.add_argument('--label', default='targeted')
  parser.add_argument('tests', nargs='*')
  args = parser.parse_args()
  if args.retained_environment:
    from parity_environment import configure
    configure()
  if args.native_fp16_bridge:
    from fp16_bridge import enable
    enable(Path(os.environ['LOOP_BUILD_ROOT']))
  RUNTIME.mkdir(parents=True, exist_ok=True)
  build = Path(os.environ.get('LOOP_BUILD_ROOT', RUNTIME / 'build'))
  if not args.preflight and not args.summarize:
    build = build / ('validation-' + args.label)
    os.environ['LOOP_BUILD_ROOT'] = str(build)
  for key, subdir in (('TMPDIR', 'tmp'), ('TMP', 'tmp'), ('TEMP', 'tmp'),
                      ('MPLCONFIGDIR', 'matplotlib'), ('XDG_CACHE_HOME', 'cache')):
    path = build / subdir
    path.mkdir(parents=True, exist_ok=True)
    os.environ[key] = str(path)
  os.environ.setdefault('MPLBACKEND', 'Agg')
  sys.path.insert(0, str(ROOT))
  if args.summarize:
    xml_path = RUNTIME / (args.label + '.xml')
    cases = ET.parse(xml_path).findall('.//testcase')
    failed = [case.attrib['name'] for case in cases if
              case.find('failure') is not None or case.find('error') is not None]
    gates = dict(tests_collected=bool(cases), no_test_failures=not failed)
    result = dict(status='PASS' if all(gates.values()) else 'FAIL', gates=gates,
                  tests=len(cases), failures=failed, junitxml=str(xml_path),
                  skipped=sum(case.find('skipped') is not None for case in cases),
                  engineering_acceptance='NOT_VERIFIED')
    write_json(RUNTIME / (args.label + '-gate.json'), result)
    print(json.dumps(result, indent=2))
    return 0 if all(gates.values()) else 1
  storage = lambda: {p: shutil.disk_usage(p)._asdict() for p in ('/', str(ROOT))}
  if args.preflight:
    packages = {}
    for name in ('jax', 'jaxlib', 'coremltools', 'tensorflow', 'numpy', 'pytest',
                 'openmm', 'pdbfixer'):
      try:
        packages[name] = importlib.metadata.version(name)
      except importlib.metadata.PackageNotFoundError:
        packages[name] = None
    source = json.loads((ROOT / '.loop/checkout-source.json').read_text())
    gates = {
        'admitted_commit': source['commit'] == '0bd8fa7e34aec0f8f8ad635f574274d845964dfa',
        'private_repository': source['repository'] == 'Ashtabula/alphafold_p',
        'dependencies_present': all(packages.values()),
        'external_storage_available': shutil.disk_usage(ROOT).free > 10 * 1024**3,
        'chemical_properties_present': (ROOT / 'alphafold/common/stereo_chemical_props.txt').exists(),
    }
    report = dict(status='PASS' if all(gates.values()) else 'FAIL', gates=gates,
                  packages=packages, storage=storage(), source=source,
                  tmpdir=os.environ['TMPDIR'], engineering_acceptance='NOT_VERIFIED')
    write_json(RUNTIME / 'source-runtime-preflight.json', report)
    print(json.dumps(report, indent=2))
    return 0 if all(gates.values()) else 1
  import pytest
  stop = threading.Event()
  def heartbeat():
    while not stop.is_set():
      hb = os.environ.get('LOOP_TASK_HEARTBEAT_PATH')
      if hb:
        import psutil
        write_json(Path(hb), dict(
            run_id=os.environ['LOOP_TASK_HEARTBEAT_RUN_ID'],
            cycle=int(os.environ['LOOP_TASK_HEARTBEAT_CYCLE']),
            attempt_id=os.environ['LOOP_TASK_HEARTBEAT_ATTEMPT_ID'],
            timestamp=int(time.time()), stage='testing',
            rss_bytes=psutil.Process().memory_info().rss))
      stop.wait(30)
  ticker = threading.Thread(target=heartbeat, daemon=True)
  before = storage()
  source_paths = sorted((ROOT / 'alphafold').rglob('*.py')) + sorted((ROOT / 'scripts').glob('*.py')) + [
      ROOT / 'run_alphafold.py', ROOT / 'run_alphafold_test.py', ROOT / 'conftest.py']
  chemical=ROOT/'alphafold/common/stereo_chemical_props.txt'
  if chemical.is_file():source_paths.append(chemical)
  source_hashes = lambda: {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in source_paths}
  source_before = source_hashes()
  start = time.monotonic()
  ticker.start()
  code = None
  # Preserve native C/C++ output as well as Python logging, even on success.
  sys.stdout.flush()
  sys.stderr.flush()
  saved_fds = (os.dup(1), os.dup(2))
  logs = [open(RUNTIME / (args.label + suffix), 'wb')
          for suffix in ('-stdout.log', '-stderr.log')]
  for fd, log in zip((1, 2), logs):
    os.dup2(log.fileno(), fd)
  try:
    code = int(pytest.main([
        '--rootdir', str(ROOT), '-o', f'cache_dir={RUNTIME / "pytest"}',
        '--basetemp', str(build / f'pytest-{args.label}'), '-q', '-s',
        f'--junitxml={RUNTIME / (args.label + ".xml")}',
        *args.tests]))
    return code
  finally:
    sys.stdout.flush()
    sys.stderr.flush()
    for fd, saved in zip((1, 2), saved_fds):
      os.dup2(saved, fd)
      os.close(saved)
    for log in logs:
      log.close()
    print(f'pytest exit={code}; full streams: {RUNTIME}/{args.label}-stdout.log and -stderr.log', flush=True)
    stop.set()
    ticker.join(timeout=2)
    write_json(RUNTIME / (args.label + '-execution.json'), dict(
        pytest_exit_code=code, elapsed_s=time.monotonic() - start,
        native_ane_compile_failed_occurrences=sum((RUNTIME/(args.label+suffix)).read_bytes().count(b'ANECCompile() FAILED')
            for suffix in ('-stdout.log','-stderr.log')),
        storage_before=before, storage_after=storage(),
        source_sha256=source_before,
        tmpdir=os.environ['TMPDIR'],
        coreml_binding_sha256=hashlib.sha256((Path(importlib.util.find_spec('coremltools').origin).parent /
            'libcoremlpython.so').read_bytes()).hexdigest(),
        engineering_acceptance='NOT_VERIFIED'))
    xml_path = RUNTIME / (args.label + '.xml')
    cases = ET.parse(xml_path).findall('.//testcase') if xml_path.exists() else []
    gates = {
        'pytest_exit_zero': code == 0,
        'tests_collected': bool(cases),
        'no_test_failures': bool(cases) and not any(
            case.find('failure') is not None or case.find('error') is not None
            for case in cases),
        'source_unchanged_during_tests': source_before == source_hashes(),
    }
    origins={name:module.__file__ for name,module in sys.modules.items()
        if (name.startswith(('alphafold.','scripts.')) or name=='run_alphafold')
        and getattr(module,'__file__',None)}
    gates['project_imports_from_current_checkout']=bool(origins) and all(
        Path(path).resolve().is_relative_to(ROOT.resolve()) for path in origins.values())
    write_json(RUNTIME/(args.label+'-origins.json'),origins)
    write_json(RUNTIME / (args.label + '-gate.json'), dict(
        status='PASS' if all(gates.values()) else 'FAIL', gates=gates,
        tests=len(cases), skipped=sum(case.find('skipped') is not None for case in cases),
        junitxml=str(xml_path), engineering_acceptance='NOT_VERIFIED'))


if __name__ == '__main__':
  raise SystemExit(main())
