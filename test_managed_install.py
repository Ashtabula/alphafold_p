"""Offline bootstrap/uninstall contract tests, not accelerator acceptance."""
import ast
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
from scripts import managed_install as install, benchmark_assets as assets


class ManagedTests(unittest.TestCase):
    def test_launcher_parses_as_python38(self):
        for path in ('run.py','scripts/managed_install.py','scripts/managed_bridge.py','scripts/benchmark_assets.py'):
            ast.parse((install.ROOT/path).read_text(),feature_version=(3,8))

    def test_uninstall_owned_only(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/'checkout'; root.mkdir(); external=Path(t)/'outside'; external.mkdir(); (external/'keep').write_text('keep')
            managed=install.managed_root(root,create=True); (managed/'assets').mkdir(); (managed/'assets/stereo_chemical_props.txt').write_text('generated'); (managed/'foreign-link').symlink_to(external,target_is_directory=True)
            stereo=root/'alphafold/common/stereo_chemical_props.txt'; stereo.parent.mkdir(parents=True); stereo.symlink_to(managed/'assets/stereo_chemical_props.txt')
            old=root/'assets'; old.mkdir(); (old/'user-file').write_text('preserve'); results=root/'benchmark_results'; results.mkdir(); own=results/'owned'; own.mkdir(); install.mark_results(own,root); (own/'report.json').write_text('{}'); other=results/'user'; other.mkdir(); (other/'keep').write_text('keep')
            install.uninstall(root); self.assertFalse(managed.exists()); self.assertFalse(stereo.is_symlink()); self.assertTrue((external/'keep').is_file()); self.assertTrue((old/'user-file').is_file()); self.assertTrue(own.exists())
            install.uninstall(root,purge_results=True); self.assertFalse(own.exists()); self.assertTrue((other/'keep').exists()); install.uninstall(root,purge_results=True)

    def test_unowned_and_symlink_refused(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/'root'; root.mkdir(); outside=Path(t)/'outside'; outside.mkdir(); (outside/'keep').write_text('x'); p=root/'.alphafold'; p.symlink_to(outside,target_is_directory=True)
            with self.assertRaises(ValueError): install.uninstall(root)
            self.assertTrue((outside/'keep').exists()); p.unlink(); p.mkdir(); (p/'keep').write_text('x')
            with self.assertRaises(ValueError): install.uninstall(root)
            self.assertTrue((p/'keep').exists())

    def test_exclusive_lock(self):
        with tempfile.TemporaryDirectory() as t, install.operation_lock(Path(t)):
            with self.assertRaises(RuntimeError):
                with install.operation_lock(Path(t)): pass
            self.assertTrue(install.inherited_lock())
        self.assertEqual(install.inherited_lock(),())

    def test_environment_paths(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); managed=install.managed_root(root,create=True)
            with patch.dict(os.environ,{'UV_CACHE_DIR':'/bad','PYTHONPATH':'/bad','LOOP_BUILD_ROOT':'/bad'}):
                env=install.subprocess_env(managed)
                for key in ('HOME','UV_CACHE_DIR','UV_PYTHON_INSTALL_DIR','UV_PYTHON_BIN_DIR','PIP_CACHE_DIR','TMPDIR','XDG_CACHE_HOME','PYTHONPYCACHEPREFIX'):
                    Path(env[key]).relative_to(managed)
                self.assertNotIn('PYTHONPATH',env); self.assertNotIn('LOOP_BUILD_ROOT',env); self.assertEqual(os.environ['UV_CACHE_DIR'],'/bad')

    def test_offline_does_not_install(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); managed=install.managed_root(root,create=True)
            with patch.object(install,'platform_key',return_value=('linux','x86_64')), patch.object(install,'uv_binary') as uv:
                with self.assertRaises(FileNotFoundError): install.ensure_environment(managed,offline=True)
                uv.assert_not_called()

    def test_install_selects_managed_runtime(self):
        for osname,arch,minor in [('darwin','arm64','3.12'),('linux','x86_64','3.11')]:
            with self.subTest(osname=osname), tempfile.TemporaryDirectory() as t:
                managed=install.managed_root(Path(t),create=True); calls=[]; python=managed/'install/cleanroom/venv/bin/python'
                def fake_run(args,env,cwd=install.ROOT,capture=False):
                    args=list(map(str,args)); calls.append(args)
                    if 'venv' in args: python.parent.mkdir(parents=True); python.write_text('fixture, not an interpreter')
                    if capture: return minor+'\n'+arch+'\n' if '-c' in args else 'fixture==1\n'
                with patch.object(install,'platform_key',return_value=(osname,arch)),patch.object(install,'install_recipe',return_value={'test':'fixture'}),patch.object(install,'uv_binary',return_value=managed/'bin/uv'),patch.object(install,'run',side_effect=fake_run):
                    b,p=install.ensure_environment(managed); self.assertEqual(p,python); self.assertEqual(json.loads((b/'installation.json').read_text())['python_minor'],minor); self.assertTrue(any('--managed-python' in c and minor in c for c in calls)); self.assertTrue(any('check' in c for c in calls))

    def test_weight_extraction_selected_member(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); asset=root/'assets'; archive=root/'weights.tar'; data=b'fixture'
            with tarfile.open(archive,'w') as tar:
                for name,contents in [('params/params_model_3_ptm.npz',data),('../do-not-extract',b'outside')]:
                    info=tarfile.TarInfo(name); info.size=len(contents); tar.addfile(info,io.BytesIO(contents))
            with patch.object(assets,'WEIGHTS_SHA256',__import__('hashlib').sha256(data).hexdigest()),patch.object(install,'download',return_value=archive):
                p=assets.stage_weights(asset,[],root/'download'); self.assertEqual(p.read_bytes(),data); self.assertFalse((root/'do-not-extract').exists())

    def test_new_real_alignment_freeze_not_archived(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            def acquire(directory,seq):
                (directory/'msa.a3m').write_text('>q\n'+seq+'\n>h\n'+seq[:-1]+'A\n');return {'source':'test fixture'}
            with patch.object(assets,'public_msa',side_effect=acquire):
                result=assets.prepare_target(root,'gfp',[],True)
                self.assertFalse(result['archived_msa_match']); self.assertEqual(result,assets.prepare_target(root,'gfp',[],False))


if __name__=='__main__': unittest.main()
