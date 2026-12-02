"""Run current-checkout tests with durable evidence and task-local scratch."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / '.loop' / 'runtime'


def write_json(path, value):
  temporary = path.with_suffix(path.suffix + '.tmp')
  temporary.write_text(json.dumps(value, indent=2))
  temporary.replace(path)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--preflight', action='store_true')
  parser.add_argument('--expected-commit', help='Optional exact Git commit for preflight validation')
  parser.add_argument('--summarize', action='store_true')
  parser.add_argument('--label', default='targeted')
  parser.add_argument('tests', nargs='*')
  args = parser.parse_args()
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
    try:
      commit = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
      commit = None
    source = {'commit': commit}
    gates = {
        'source_commit_identified': bool(commit),
        'expected_commit_matches': args.expected_commit is None or commit == args.expected_commit,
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
  source_paths = sorted((ROOT / 'alphafold').rglob('*.py')) + [
      ROOT / 'run_alphafold.py', ROOT / 'run_alphafold_test.py', ROOT / 'conftest.py']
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
        storage_before=before, storage_after=storage(),
        source_sha256=source_before,
        tmpdir=os.environ['TMPDIR'],
        coreml_binding_sha256=hashlib.sha256((Path(sys.prefix) /
            'lib/python3.12/site-packages/coremltools/libcoremlpython.so').read_bytes()).hexdigest(),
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
    write_json(RUNTIME / (args.label + '-gate.json'), dict(
        status='PASS' if all(gates.values()) else 'FAIL', gates=gates,
        tests=len(cases), skipped=sum(case.find('skipped') is not None for case in cases),
        junitxml=str(xml_path), engineering_acceptance='NOT_VERIFIED'))


if __name__ == '__main__':
  raise SystemExit(main())

# 2026-12-01 change: optional preflight reads the actual checkout commit
# and optionally validates --expected-commit, without a private remote or
# controller receipt dependency. Existing dependency/resource checks remain.
