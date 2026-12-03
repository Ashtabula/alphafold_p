"""Focused subprocess contracts for the delivered launcher and native stream tee."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import sys
import ast
import subprocess
import time
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import direct_run
from scripts.direct_process import failure_status


class LauncherContracts(unittest.TestCase):
  def setUp(self):
    scratch = Path(os.environ.get('LOOP_BUILD_ROOT', ROOT/'.loop/runtime'))/'launcher-contracts'
    scratch.mkdir(parents=True, exist_ok=True)
    self.root = Path(tempfile.mkdtemp(dir=scratch))
    (self.root/'scripts').mkdir()
    self.build = self.root/'build'

  def invoke(self, code, signaled=False):
    entry = self.root/'entry.py'
    entry.write_text(
        'import os, signal, sys\n'
        'os.write(1, b"native stdout\\n")\n'
        'os.write(2, b\'{"diagnostic":"actual child"}\\n\')\n' +
        ('signal.raise_signal(signal.SIGTERM)\n' if signaled else f'raise SystemExit({code})\n'))
    # Exercise the same entrypoint/status/tee functions as validate_gfp_cli.py.
    (self.root/'scripts/validate_gfp_cli.py').write_text(
        'import sys\nfrom pathlib import Path\n'
        f'sys.path.insert(0, {str(ROOT)!r})\n'
        'from scripts.direct_process import native_streams, run_entrypoint, failure_status\n'
        f'out=Path({str(self.root)!r})\n' +
        ('code=run_entrypoint(out/"entry.py")\n' if signaled else
         'with native_streams(out):\n  code=run_entrypoint(out/"entry.py")\n') +
        'raise SystemExit(code)\n')
    with mock.patch.object(direct_run, 'ROOT', self.root), \
         mock.patch.object(direct_run, 'BUILD', self.build), \
         mock.patch.object(direct_run, 'CONFIG', {'python': sys.executable}), \
         mock.patch.object(sys, 'argv', ['direct_run.py']), \
         mock.patch.dict(os.environ, {k:v for k,v in os.environ.items() if not k.startswith('LOOP_')}, clear=True):
      result = direct_run.main()
    logs = next(self.build.glob('supervisor-gfp-*'))
    receipt = json.loads((logs/'execution.json').read_text())
    self.assertTrue(receipt['target_exit_verified'])
    self.assertTrue(receipt['streams_closed'])
    self.assertIsNone(receipt['oom_evidence'])
    self.assertFalse(receipt['resource_reclassification'])
    self.assertIn(b'native stdout', (logs/'stdout.log').read_bytes())
    self.assertIn(b'"diagnostic":"actual child"', (logs/'stderr.log').read_bytes())
    return result, receipt

  def test_exit75_and_diagnostic(self):
    result, receipt = self.invoke(75)
    self.assertEqual((result, receipt['returncode']), (75, 75))
    self.assertEqual(failure_status(result), 'NOT_RUN_CAPACITY')

  def test_exit65_and_diagnostic(self):
    result, receipt = self.invoke(65)
    self.assertEqual((result, receipt['returncode']), (65, 65))
    self.assertEqual(failure_status(result), 'FAIL_NUMERICAL_RANGE')

  def test_other_exit_and_diagnostic(self):
    result, receipt = self.invoke(2)
    self.assertEqual((result, receipt['returncode']), (2, 2))
    self.assertEqual(failure_status(result), 'FAIL')

  def test_success_without_loop_caller_environment(self):
    result, receipt = self.invoke(0)
    self.assertEqual((result, receipt['returncode']), (0, 0))

  def test_signal_is_not_invented_oom(self):
    result, receipt = self.invoke(0, signaled=True)
    self.assertEqual(result, 128 + signal.SIGTERM)
    self.assertEqual(receipt['returncode'], -signal.SIGTERM)
    self.assertEqual(receipt['signal'], signal.SIGTERM)

  def test_actual_harness_preserves_nonzero_status_and_streams(self):
    # Load real dependencies/bridge and execute the real harness, injecting only
    # the CLI outcome. No biological model or allocation stress run is performed.
    for code, expected in [(75, 'NOT_RUN_CAPACITY'), (65, 'FAIL_NUMERICAL_RANGE'), (2, 'FAIL')]:
      label = f'cycle2-injected-{code}-{time.time_ns()}'
      script = self.root/f'injected_{code}.py'
      script.write_text(
          'import sys, os\n'
          f'sys.path.insert(0, {str(ROOT)!r})\n'
          'from scripts import direct_process, validate_gfp_cli\n'
          'def injected(path, run_name):\n'
          '  assert str(path).endswith("run_alphafold.py")\n'
          '  os.write(1, b"actual harness stdout\\n")\n'
          f'  os.write(2, b\'{{"exit_code":{code}}}\\n\')\n'
          f'  raise SystemExit({code})\n'
          'direct_process.runpy.run_path = injected\n'
          f'sys.argv=["validate_gfp_cli.py", "--native-main", "--label", {label!r}]\n'
          'raise SystemExit(validate_gfp_cli.main())\n')
      child = subprocess.run([direct_run.CONFIG['python'], '-B', str(script)],
          cwd=ROOT, env=direct_run.environment(), capture_output=True)
      self.assertEqual(child.returncode, code, child.stderr.decode(errors='replace'))
      self.assertIn(b'actual harness stdout', child.stdout)
      self.assertIn(f'{{"exit_code":{code}}}'.encode(), child.stderr)
      report = json.loads((direct_run.BUILD/label/'report.json').read_text())
      self.assertEqual(report['entrypoint_exit_code'], code)
      self.assertEqual(report['status'], expected)

  def test_native_main_flag_bootstraps_before_model_imports(self):
    tree = ast.parse((ROOT/'run_alphafold.py').read_text())
    bootstrap = next(node for node in tree.body if isinstance(node, ast.If))
    from types import ModuleType
    builder = ModuleType('alphafold.model.macos_coreml_stack_builder')
    builder.bridge_build_root = lambda: '/verified/build'
    builder.enable_native_fp16_bridge = mock.Mock(return_value={'binary': 'verified'})
    for option in ('--coreml_experimental_native_main', '--coreml_experimental_native_main=true'):
      with mock.patch.dict(sys.modules, {builder.__name__: builder}), \
           mock.patch.object(sys, 'argv', ['run_alphafold.py', option]):
        sys.modules.pop('coremltools', None)
        exec(compile(ast.Module(body=[bootstrap], type_ignores=[]), '<bootstrap>', 'exec'),
            {'__name__': '__main__', 'sys': sys})
      builder.enable_native_fp16_bridge.assert_called_with('/verified/build', native_main=True)

  def test_native_retained_fd_does_not_block_stream_shutdown(self):
    script = self.root/'retained_fd.py'
    script.write_text(
        'import sys, os\n'
        f'sys.path.insert(0, {str(ROOT)!r})\n'
        'from scripts.direct_process import native_streams\n'
        f'with native_streams({str(self.root)!r}):\n'
        '  retained=os.dup(2)\n'
        '  os.write(retained, b"retained native descriptor\\n")\n'
        'os.close(retained)\n')
    child = subprocess.run([sys.executable, '-B', str(script)], cwd=ROOT,
        env=direct_run.environment(), capture_output=True, timeout=10)
    self.assertEqual(child.returncode, 0, child.stderr)
    self.assertIn(b'retained native descriptor', child.stderr)
    self.assertEqual((self.root/'stderr.log').read_bytes(), child.stderr)


if __name__ == '__main__':
  unittest.main()
