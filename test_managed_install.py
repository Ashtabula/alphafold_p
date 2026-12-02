"""Public launcher compatibility after consolidating the managed installer."""
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from scripts import managed_install as install


class ManagedInstallTests(unittest.TestCase):
    def launcher(self):
        path=Path(__file__).resolve().parent/'run.py'
        spec=importlib.util.spec_from_file_location('root_launcher_test',path)
        module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        return module

    def test_positional_install_uses_current_isolated_installer(self):
        launcher=self.launcher()
        with patch('sys.argv',['run.py','install','--device','gpu']), patch.object(install,'ensure',return_value=Path('/unused/python')) as ensure:
            self.assertEqual(launcher.main(),0)
            self.assertEqual(ensure.call_args.args[:2],(launcher.ROOT,'gpu'))

    def test_automatic_backend_and_no_interactive_prompt(self):
        launcher=self.launcher()
        for host,expected,args in [('Darwin-arm64','npu',[]),('Linux-x86_64','gpu',[]),('Darwin-arm64','gpu',['--device','gpu','--target','gfp','--no-fetch-msas'])]:
            with self.subTest(host=host,args=args), tempfile.TemporaryDirectory() as d, patch.object(launcher,'ROOT',Path(d)), patch.object(install,'host_key',return_value=host), patch.object(install,'installation_lock',return_value=__import__('contextlib').nullcontext(7)), patch.object(install,'ensure',return_value=Path('/unused/python')) as ensure, patch.object(launcher.subprocess,'call',return_value=0) as call, patch('sys.argv',['run.py']+args), patch('sys.stdin.isatty',return_value=True), patch('builtins.input',side_effect=AssertionError('unexpected prompt')):
                installed=Path(d)/'.alphafold/installation.json'
                installed.parent.mkdir(); installed.touch()
                self.assertEqual(launcher.main(),0)
                self.assertEqual(ensure.call_args.args[:2],(Path(d),expected))
                self.assertEqual(call.call_args.args[0][3:],['--device',expected]+(args[2:] if args else []))
                self.assertEqual(call.call_args.kwargs['pass_fds'],(7,))

    def test_missing_installation_requires_explicit_preparation(self):
        launcher=self.launcher()
        with tempfile.TemporaryDirectory() as d, patch.object(launcher,'ROOT',Path(d)), patch.object(install,'host_key',return_value='Darwin-arm64'), patch.object(install,'installation_lock',return_value=__import__('contextlib').nullcontext(7)), patch.object(install,'ensure',return_value=Path('/unused/python')) as ensure, patch.object(launcher.subprocess,'call',return_value=0) as call:
            with patch('sys.argv',['run.py']):
                with self.assertRaisesRegex(FileNotFoundError,'--prepare'):
                    launcher.main()
            ensure.assert_not_called()
            call.assert_not_called()
            with patch('sys.argv',['run.py','--prepare']):
                self.assertEqual(launcher.main(),0)
            self.assertIn('--prepare',call.call_args.args[0])

    def test_positional_uninstall_does_not_import_installed_environment(self):
        launcher=self.launcher()
        with patch('sys.argv',['run.py','uninstall','--dry-run','--all']), patch.object(install,'ensure') as ensure, patch.object(install,'uninstall') as remove:
            self.assertEqual(launcher.main(),0)
            ensure.assert_not_called(); remove.assert_called_once_with(launcher.ROOT,True,True)

    def test_contaminating_environment_is_removed_without_mutating_caller(self):
        with tempfile.TemporaryDirectory() as d:
            original=dict(PYTHONPATH='/bad',LOOP_BUILD_ROOT='/bad',VIRTUAL_ENV='/bad',CONDA_PREFIX='/bad',LD_PRELOAD='/bad',DYLD_INSERT_LIBRARIES='/bad')
            with patch.dict(os.environ,original):
                env=install.isolated_env(Path(d))
                for key,value in original.items():
                    self.assertNotIn(key,env); self.assertEqual(os.environ[key],value)
                for key in ('TMPDIR','PIP_CACHE_DIR','XDG_CACHE_HOME','CLANG_MODULE_CACHE_PATH','SWIFT_MODULECACHE_PATH'):
                    Path(env[key]).relative_to(d)


if __name__=='__main__': unittest.main()

# 2026-12-01: Add no-prompt backend/default and explicit override regression test (lines 24).
