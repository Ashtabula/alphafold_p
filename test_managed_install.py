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
