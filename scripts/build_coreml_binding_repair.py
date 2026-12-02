"""Build the verified ownership repair with each native step checked and logged.

The same trusted checked_step.py routes BOTH CMake commands. This harness does
not grant commands, alter policy or infer acceptance from native completion.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import threading
import time

def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--checked-step', required=True, type=Path, help='Explicit trusted legacy checked-step script; not needed for the managed installer')
  parser.add_argument('--build-python', type=Path, help='Python from the legacy build environment')
  parser.add_argument('--context', required=True)
  parser.add_argument('--context-sha256', required=True)
  args = parser.parse_args()
  root = Path(__file__).resolve().parents[1]
  sys.path.insert(0, str(root))
  from scripts.native_thermal import thermal_state
  build = Path(os.environ['LOOP_BUILD_ROOT'])
  work = build / 'coreml-binding-repair-corrected'
  output = build / 'coreml-binding-build'
  output.mkdir(exist_ok=True)
  env = os.environ.copy()
  for key, name in (('TMPDIR', 'tmp'), ('TMP', 'tmp'), ('TEMP', 'tmp'),
                    ('XDG_CACHE_HOME', 'cache'), ('MPLCONFIGDIR', 'matplotlib')):
    path = build / name
    path.mkdir(exist_ok=True)
    env[key] = str(path)
  trusted = args.checked_step.expanduser().resolve()
  build_python = (args.build_python or root / '.loop/runtime/venv/bin/python').expanduser().absolute()
  cmake = shutil.which('cmake')
  if not trusted.is_file() or not build_python.is_file() or not cmake:
    raise RuntimeError('Legacy build requires an explicit checked-step script, build Python and CMake; use python3 run.py install for a managed install')
  include = subprocess.check_output([str(build_python), '-c', 'import sysconfig; print(sysconfig.get_path("include"))'], text=True, env=env).strip()
  if not Path(include).is_dir(): raise RuntimeError('Build Python headers unavailable')
  prefix = [sys.executable, '-I', str(trusted), '--context', args.context,
            '--context-sha256', args.context_sha256]
  gate = work / 'source-gate.json'
  report = dict(status='FAIL', commands=[], source_gate=str(gate),
                storage_before={p: shutil.disk_usage(p)._asdict() for p in ('/', str(build))},
                source_gate_sha256=hashlib.sha256(gate.read_bytes()).hexdigest(),
                environment={k: env.get(k) for k in ('TMPDIR', 'TMP', 'TEMP',
                    'CLANG_MODULE_CACHE_PATH', 'SWIFT_MODULECACHE_PATH', 'XDG_CACHE_HOME')},
                engineering_acceptance='NOT_VERIFIED')
  stop = threading.Event()
  def heartbeat():
    while not stop.is_set():
      target = os.environ.get('LOOP_TASK_HEARTBEAT_PATH')
      if target:
        p = Path(target)
        tmp = p.with_suffix('.tmp')
        payload = dict(run_id=os.environ['LOOP_TASK_HEARTBEAT_RUN_ID'],
            cycle=int(os.environ['LOOP_TASK_HEARTBEAT_CYCLE']),
            attempt_id=os.environ['LOOP_TASK_HEARTBEAT_ATTEMPT_ID'],
            timestamp=int(time.time()), stage='building')
        state = thermal_state()
        if state is not None:
          payload['thermal_state'] = state
        tmp.write_text(json.dumps(payload))
        tmp.replace(p)
      stop.wait(30)
  ticker = threading.Thread(target=heartbeat, daemon=True)
  def run(label, command):
    out, err = output / (label + '.stdout.log'), output / (label + '.stderr.log')
    item = dict(argv=command, stdout=str(out), stderr=str(err))
    report['commands'].append(item)
    with out.open('wb') as stdout, err.open('wb') as stderr:
      proc = subprocess.Popen(command, cwd=root, env=env, stdout=stdout, stderr=stderr)
      try:
        item['exit_code'] = proc.wait(timeout=600)
      except subprocess.TimeoutExpired:
        item['timeout'] = True
        proc.terminate()  # owned live Popen instance, bounded TERM, no PID reuse
        item['term_sent'] = True
        try:
          item['exit_after_term'] = proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
          item['exit_after_term'] = 'UNVERIFIED'
        raise
    item['streams_closed'] = True
    if item['exit_code'] != 0:
      raise RuntimeError(f'{label} exit {item["exit_code"]}; see retained streams')
    return out
  ticker.start()
  try:
    checked = run('source-check', prefix + ['check', '--artifact', str(gate)])
    receipt = next(json.loads(line)['receipt'] for line in checked.read_text().splitlines()
                   if json.loads(line).get('type') == 'LOOP_GATE_CHECK')
    source = json.loads(gate.read_text())['source']
    expected = json.loads(gate.read_text())
    for name, key in (('coremlpython/CoreMLPythonArray.mm', 'patched_array_sha256'),
                      ('CMakeLists.txt', 'patched_cmake_sha256')):
      if hashlib.sha256((Path(source) / name).read_bytes()).hexdigest() != expected[key]:
        raise ValueError('Verified source changed before build: ' + name)
    base = prefix + ['run', '--require', receipt, '--', cmake]
    run('configure', base + ['-S', source, '-B', str(output), '-DCMAKE_BUILD_TYPE=Release',
        '-DCMAKE_POLICY_VERSION_MINIMUM=3.5', '-DPYTHON_EXECUTABLE=' + str(build_python),
        '-DPYTHON_INCLUDE_DIR=' + include,
        '-DCMAKE_OSX_ARCHITECTURES=arm64'])
    run('compile', base + ['--build', str(output), '--target', 'coremlpython', '-j', '4'])
    library = output / 'libcoremlpython.dylib'
    report['gates'] = dict(all_commands_exit_zero=all(c['exit_code'] == 0 for c in report['commands']),
        binary_present=library.exists(), source_gate_unchanged=report['source_gate_sha256'] ==
            hashlib.sha256(gate.read_bytes()).hexdigest())
    report['binary_sha256'] = hashlib.sha256(library.read_bytes()).hexdigest()
    report['status'] = 'PASS' if all(report['gates'].values()) else 'FAIL'
    return 0 if report['status'] == 'PASS' else 1
  except Exception as exc:
    report['error'] = repr(exc)
    raise
  finally:
    stop.set()
    ticker.join(timeout=2)
    report['storage_after'] = {p: shutil.disk_usage(p)._asdict() for p in ('/', str(build))}
    (output / 'build-gate.json').write_text(json.dumps(report, indent=2))
    print(output / 'build-gate.json')


if __name__ == '__main__':
  raise SystemExit(main())

# 2026-12-01 change: this optional legacy harness uses explicit checked-step
# and Python inputs, runtime Python headers and PATH-discovered CMake. The
# source hash checks, gate protocol and checked execution remain required.
