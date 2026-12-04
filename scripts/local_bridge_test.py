"""Stdlib integrity contracts; native behavior is checked by real smoke probes."""
import io
import json
import os
from pathlib import Path
import struct
import tarfile
import tempfile
import unittest
from unittest import mock

from scripts import local_bridge as b
from scripts import local_bridge_activation as a
from scripts import install_macos_bridge as installer


class RecipeTest(unittest.TestCase):
    def setUp(self):
        default = Path(__file__).resolve().parents[1]/'.loop/runtime'
        self.temporary_root = Path(os.environ.get('LOOP_BUILD_ROOT', default))/'bridge-tests'
        self.temporary_root.mkdir(parents=True, exist_ok=True)

    def test_retained_recipe_bytes_and_no_historical_paths(self):
        b.recipe_identity()
        for path in b.RECIPE.iterdir():
            if path.is_file():
                self.assertNotIn(b'/Volumes/', path.read_bytes())

    def test_strict_patch_applies_and_rejects_context_change(self):
        patch = '--- upstream/a\n+++ local/a\n@@ -1,2 +1,2 @@\n a\n-b\n+c\n'
        self.assertEqual(b.apply_patch('a\nb\n', patch), 'a\nc\n')
        with self.assertRaisesRegex(ValueError, 'context mismatch'):
            b.apply_patch('a\ntampered\n', patch)
        with self.assertRaisesRegex(ValueError, 'count mismatch'):
            b.apply_patch('a\nb\n', patch.replace('-1,2', '-1,3'))

    def test_recipe_file_replacement_rejected(self):
        with tempfile.TemporaryDirectory(dir=self.temporary_root) as name:
            root = Path(name)
            for file in b.RECIPE.iterdir():
                (root/file.name).write_bytes(file.read_bytes())
            (root/'NativeMainStack.inc').write_text('replacement')
            with mock.patch.object(b, 'RECIPE', root), self.assertRaisesRegex(ValueError, 'Integrity mismatch'):
                b.recipe_identity()

    def test_archive_traversal_and_links_rejected(self):
        for target, link in [('../outside',False),('/outside',False),('coremltools-'+b.BASE+'/link',True)]:
            with self.subTest(target=target), tempfile.TemporaryDirectory(dir=self.temporary_root) as name:
                path = Path(name)/'bad.tar'
                with tarfile.open(path, 'w') as tar:
                    member = tarfile.TarInfo(target)
                    if link:
                        member.type = tarfile.SYMTYPE; member.linkname = '/outside'
                    tar.addfile(member, io.BytesIO(b''))
                with self.assertRaisesRegex(ValueError, 'Unsafe'):
                    b.extract(path, Path(name)/'extract')

    def test_macho_rejects_wrong_architecture(self):
        with tempfile.TemporaryDirectory(dir=self.temporary_root) as name:
            p = Path(name)/'binary'
            p.write_bytes(struct.pack('<II',0xfeedfacf,0x100000c))
            self.assertTrue(b.macho_arm64(p))
            p.write_bytes(struct.pack('<II',0xfeedfacf,0x1000007))
            self.assertFalse(b.macho_arm64(p))

    def test_pass_receipt_alone_cannot_admit_binary(self):
        with tempfile.TemporaryDirectory(prefix='bridge candidate ',dir=self.temporary_root) as name:
            work = Path(name)
            (work/'activation.json').write_text(json.dumps(dict(status='PASS', gates={'all':True})))
            with self.assertRaises((FileNotFoundError,ValueError,KeyError)):
                a.verify_install(work,'native')

    def test_missing_compilation_objects_rejected(self):
        with tempfile.TemporaryDirectory(dir=self.temporary_root) as name:
            with self.assertRaisesRegex(ValueError, 'Missing completed'):
                a.build_inventory(Path(name))

    def test_interrupted_prepare_is_not_skipped(self):
        with tempfile.TemporaryDirectory(dir=self.temporary_root) as name:
            work = Path(name)
            (work/'downloads').mkdir()
            with mock.patch.object(b,'prepare',side_effect=RuntimeError('prepare resumed')) as prepare:
                with self.assertRaisesRegex(RuntimeError,'prepare resumed'):
                    installer.install(work,'unused')
                prepare.assert_called_once_with(work)

    def test_source_hash_diff_distinguishes_missing_extra_changed(self):
        diff = b.describe_hash_diff({'a':'old','b':'same','c':'gone'}, {'a':'new','b':'same','d':'extra'})
        self.assertIn("missing=1 ['c']", diff)
        self.assertIn("extra=1 ['d']", diff)
        self.assertIn("changed=1 [('a', 'old', 'new')]", diff)

    def test_existing_partial_gate_is_rechecked_before_build(self):
        with tempfile.TemporaryDirectory(dir=self.temporary_root) as name:
            work = Path(name)
            (work/'source-gate.json').write_text('{}')
            with mock.patch.object(b,'prepare',side_effect=RuntimeError('recheck partial')) as prepare:
                with self.assertRaisesRegex(RuntimeError,'recheck partial'):
                    installer.install(work,'unused')
                prepare.assert_called_once_with(work)

    def test_failed_smoke_retries_without_rebuild(self):
        with tempfile.TemporaryDirectory(dir=self.temporary_root) as name:
            work=Path(name)/'bridge'; work.mkdir()
            (work/'activation.json').write_text('{}')
            (work/'source-gate.json').write_text('{}')
            count=[0]
            def verify(*args,**kwargs):
                if kwargs.get('require_smoke') is not False and count[0]==0:
                    count[0]+=1
                    raise ValueError('failed previous smoke')
            calls=[]
            with mock.patch.object(a,'verify_install',side_effect=verify), mock.patch.object(installer,'build_commands',side_effect=AssertionError('must not rebuild')):
                installer.install(work,'unused',command_runner=lambda label,argv:calls.append(label))
            self.assertEqual(calls,['stock-smoke','native-smoke'])

    def test_installation_smoke_verifies_before_scientific_import(self):
        import builtins
        import sys
        from scripts import installation_smoke
        with tempfile.TemporaryDirectory(dir=self.temporary_root) as name:
            managed=Path(name)
            real_import=builtins.__import__
            attempted=[]
            def guard(module,*args,**kwargs):
                if module.split('.')[0] in ('numpy','tensorflow','jax','coremltools','alphafold'):
                    attempted.append(module)
                    raise AssertionError('scientific import before rejection')
                return real_import(module,*args,**kwargs)
            with mock.patch.object(sys,'argv',['smoke','--managed',name]), mock.patch.object(sys,'prefix',str(managed/'env')), mock.patch.object(sys,'platform','darwin'), mock.patch.object(sys,'path',[str(managed)]), mock.patch.object(a,'verify_install',side_effect=ValueError('replaced binary')), mock.patch('builtins.__import__',side_effect=guard):
                with self.assertRaisesRegex(ValueError,'replaced binary'):
                    installation_smoke.main()
            self.assertEqual(attempted,[])


if __name__ == '__main__':
    unittest.main()
