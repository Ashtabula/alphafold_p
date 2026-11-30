"""Prepare an official coremltools 9.0 source build with upstream GIL fix.

Only task-local source and evidence are written. CMake/build/activation are
separate checked steps. Original installed binaries are preserved on activation.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import time
import urllib.request


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--activate', action='store_true')
  parser.add_argument('--built-library', type=Path,
                      help='Explicit existing task-local binding output to activate.')
  parser.add_argument('--work-label', default='coreml-binding-repair')
  args = parser.parse_args()
  root = Path(__file__).resolve().parents[1]
  build = Path(os.environ['LOOP_BUILD_ROOT'])
  work = build / args.work_label
  if not work.resolve().is_relative_to(build.resolve()):
    raise ValueError('Repair work directory must be inside LOOP_BUILD_ROOT')
  work.mkdir(exist_ok=True)
  report = dict(status='FAIL', gates={}, sources={},
                storage_before={p: shutil.disk_usage(p)._asdict() for p in ('/', str(work))})
  def sha(path):
    with path.open('rb') as f:
      return hashlib.file_digest(f, 'sha256').hexdigest()
  if args.activate:
    # Environment repair only; neither weights nor model behavior is changed.
    source = args.built_library or Path(os.environ['LOOP_BUILD_ROOT']) / 'coreml-binding-build/libcoremlpython.dylib'
    if not source.resolve().is_relative_to((root / '.loop/runtime').resolve()):
      raise ValueError('Only task-local binding outputs can be activated')
    target = root / '.loop/runtime/venv/lib/python3.12/site-packages/coremltools/libcoremlpython.so'
    backup = work / ('original-' + sha(target) + '.so')
    if not backup.exists():
      shutil.copy2(target, backup)
    pending = work / ('binding-' + str(time.time_ns()) + '.so')
    shutil.copy2(source, pending)
    pending.replace(target)
    report.update(original_binary=str(backup), installed_binary=str(target),
                  installed_sha256=sha(target))
    report['gates']['copied_exact_binary'] = sha(source) == sha(target)
  else:
    api = 'https://api.github.com/repos/apple/coremltools/commits/'
    def get(url):
      with urllib.request.urlopen(urllib.request.Request(url, headers={
          'User-Agent': 'alphafold-macos-coreml-binding-repair'}), timeout=60) as r:
        return r.read()
    revisions = {'9.0': '428d4b2658dfc44194f27f4f36870751be402ff7',
                 'a207b1a': 'a207b1a3452eafe02f2d870f486287834af2c82d'}
    for revision in revisions.values():
      if json.loads(get(api + revision))['sha'] != revision:
        raise ValueError('Official source revision readback mismatch')
    report['revisions'] = revisions
    base = revisions['9.0']
    url = f'https://codeload.github.com/apple/coremltools/tar.gz/{base}'
    archive = work / (base + '.tar.gz')
    if not archive.exists():
      archive.write_bytes(get(url))
    report['sources'][url] = sha(archive)
    source = work / ('coremltools-' + base)
    if not source.exists():
      with tarfile.open(archive) as tar:
        tar.extractall(work, filter='data')
    fixurl = ('https://raw.githubusercontent.com/apple/coremltools/' +
              revisions['a207b1a'] + '/coremlpython/CoreMLPythonArray.mm')
    fix = get(fixurl)
    fixed = work / 'CoreMLPythonArray.upstream.mm'
    fixed.write_bytes(fix)
    report['sources'][fixurl] = sha(fixed)
    target = source / 'coremlpython/CoreMLPythonArray.mm'
    original = work / 'CoreMLPythonArray.original.mm'
    if not original.exists():
      shutil.copy2(target, original)
    # Apply only the upstream dealloc method; retain every other 9.0 byte.
    method = fix[fix.index(b'- (void)dealloc {'):fix.rindex(b'@end')]
    target.write_bytes(original.read_bytes().replace(b'@end', method + b'@end'))
    cmake = source / 'CMakeLists.txt'
    cmake_original = work / 'CMakeLists.original.txt'
    if not cmake_original.exists():
      shutil.copy2(cmake, cmake_original)
    text = cmake_original.read_text()
    # Avoid upstream's python -c and unrelated kmeans packaging generation.
    start = text.index('  execute_process(', text.index('if (APPLE AND'))
    end = text.index('  include_directories(', start)
    numpy_include = root / '.loop/runtime/venv/lib/python3.12/site-packages/numpy/core/include'
    text = text[:start] + f'  set(NUMPY_INCLUDE "{numpy_include}")\n' + text[end:]
    start, end = text.index('# Build kmeans-1d'), text.index('set(PYTHON_TAG')
    text = text[:start] + text[end:]
    task_tmp = build / 'tmp'
    task_tmp.mkdir(exist_ok=True)
    # Set configure-time compiler scratch before project() probes the compiler.
    text = ''.join(f'set(ENV{{{k}}} "{task_tmp}")\n' for k in
                   ('TMPDIR', 'TMP', 'TEMP')) + text
    cmake.write_text(text)
    report.update(source=str(source), patched_array_sha256=sha(target),
                  patched_cmake_sha256=sha(cmake), original_array_sha256=sha(original))
    report['gates'] = dict(official_revisions_resolved=all(len(v) == 40 for v in revisions.values()),
        gil_fix_present=b'py::gil_scoped_acquire gil;' in target.read_bytes(),
        python_dash_c_removed='-c "import numpy' not in text,
        numpy_headers_present=numpy_include.exists(),
        vendored_pybind_present=(source / 'deps/pybind11/include/pybind11/pybind11.h').exists(),
        vendored_protobuf_present=(source / 'deps/protobuf/src/google/protobuf/message.h').exists())
  report['status'] = 'PASS' if all(report['gates'].values()) else 'FAIL'
  report['storage_after'] = {p: shutil.disk_usage(p)._asdict() for p in ('/', str(work))}
  path = work / ('activation.json' if args.activate else 'source-gate.json')
  path.write_text(json.dumps(report, indent=2))
  print(json.dumps(report, indent=2))
  return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
  raise SystemExit(main())
