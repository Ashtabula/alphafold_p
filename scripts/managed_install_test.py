"""Safety and recovery contracts exercised only in disposable clones."""
import io
import json
import os
from pathlib import Path
import tarfile
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from scripts import managed_install as m


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        base = os.environ.get('LOOP_BUILD_ROOT') or str(Path(__file__).resolve().parents[1]/'.loop/runtime')
        Path(base).mkdir(parents=True,exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(prefix='uninstall safety ',dir=base)
        self.base = Path(self.tmp.name); self.root = self.base/'clone with spaces'; self.root.mkdir()
        (self.root/'run.py').write_text('# source sentinel\n')
        self.external = self.base/'external'; self.external.mkdir(); (self.external/'sentinel').write_text('keep')

    def tearDown(self):
        self.assertEqual((self.external/'sentinel').read_text(),'keep')
        self.assertEqual((self.root/'run.py').read_text(),'# source sentinel\n')
        self.tmp.cleanup()

    def test_partial_install_dry_run_idempotence_and_reinstall(self):
        first = m.ownership(self.root,True)
        p = self.root/'.alphafold/downloads'; p.mkdir(); (p/'partial').write_text('incomplete')
        m.uninstall(self.root,True); self.assertTrue(p.exists())
        m.uninstall(self.root); self.assertFalse(p.parent.exists())
        self.assertEqual(m.uninstall(self.root),[])
        second = m.ownership(self.root,True)
        self.assertNotEqual(first['install_id'],second['install_id'])
        m.uninstall(self.root)

    def test_nested_symlink_removed_without_traversal(self):
        m.ownership(self.root,True)
        env = self.root/'.alphafold/env'; env.mkdir(); (env/'external-link').symlink_to(self.external,target_is_directory=True)
        m.uninstall(self.root); self.assertFalse(env.exists())

    def test_root_and_top_entry_symlink_refusal(self):
        state = self.root/'.alphafold'; state.symlink_to(self.external,target_is_directory=True)
        with self.assertRaises(ValueError): m.uninstall(self.root)
        state.unlink(); m.ownership(self.root,True)
        (state/'env').symlink_to(self.external,target_is_directory=True)
        with self.assertRaises(ValueError): m.uninstall(self.root)

    def test_corrupt_manifest_and_unknown_paths_refused(self):
        m.ownership(self.root,True); state = self.root/'.alphafold'
        record = json.loads((state/'ownership.json').read_text()); record['owned'].append('../external')
        (state/'ownership.json').write_text(json.dumps(record))
        with self.assertRaises(ValueError): m.uninstall(self.root)
        record['owned'] = list(m.OWNED); (state/'ownership.json').write_text(json.dumps(record))
        (state/'unknown').write_text('unowned')
        with self.assertRaises(ValueError): m.uninstall(self.root)

    def test_foreign_project_manifest_refused(self):
        m.ownership(self.root,True); manifest = self.root/'.alphafold/ownership.json'
        record = json.loads(manifest.read_text()); record['project'] = str(self.external); manifest.write_text(json.dumps(record))
        with self.assertRaises(ValueError): m.uninstall(self.root)

    def test_lock_refuses_active_install_or_benchmark(self):
        with m.installation_lock(self.root):
            with self.assertRaises(RuntimeError):
                with m.installation_lock(self.root): m.uninstall(self.root)
        with m.installation_lock(self.root): pass

    def test_inherited_lock_survives_parent_handle_close(self):
        child = self.root/'lock_child.py'
        child.write_text('import sys\nprint("ready",flush=True)\nsys.stdin.buffer.read(1)\n')
        with m.installation_lock(self.root) as fd:
            proc = subprocess.Popen([sys.executable,'-B',str(child)],pass_fds=(fd,),stdin=subprocess.PIPE,stdout=subprocess.PIPE)
            self.assertEqual(proc.stdout.readline(),b'ready\n')
        try:
            with self.assertRaises(RuntimeError):
                with m.installation_lock(self.root): pass
        finally:
            proc.stdin.write(b'x'); proc.stdin.close(); self.assertEqual(proc.wait(timeout=10),0); proc.stdout.close()
        with m.installation_lock(self.root): pass

    def test_result_preservation_and_explicit_purge(self):
        m.ownership(self.root,True)
        owned = self.root/'benchmark_results/owned'; owned.mkdir(parents=True)
        m.save(owned/'.alphafold-result.json',dict(project=str(self.root),kind='alphafold-results'))
        (owned/'prediction').write_text('data')
        foreign = owned.parent/'foreign'; foreign.mkdir(); (foreign/'prediction').write_text('keep')
        m.uninstall(self.root); self.assertTrue(owned.exists())
        m.uninstall(self.root,purge_results=True)
        self.assertFalse(owned.exists()); self.assertTrue(foreign.exists())

    def test_archive_escape_rejected_before_extraction(self):
        archive = self.base/'unsafe.tar'
        with tarfile.open(archive,'w') as tar:
            item = tarfile.TarInfo('python/../../external/sentinel'); content = b'changed'; item.size = len(content); tar.addfile(item,io.BytesIO(content))
        with self.assertRaises(ValueError): m.extract_python(archive,self.root/'python')
        self.assertFalse((self.root/'python').exists())

    def test_archive_link_traversal_rejected(self):
        archive = self.base/'unsafe.tar'
        with tarfile.open(archive,'w') as tar:
            link = tarfile.TarInfo('python/escape'); link.type = tarfile.SYMTYPE; link.linkname = '../../external'; tar.addfile(link)
        with self.assertRaises(ValueError): m.extract_python(archive,self.root/'python')

    def test_wrong_download_hash_not_executed(self):
        cached = self.root/'archive'; cached.write_text('bad')
        with self.assertRaises(ValueError): m.download(cached,dict(sha256='0'*64,url='https://example.invalid'))

    def test_portable_bytecode_discarded_and_source_tampering_rejected(self):
        m.ownership(self.root,True); managed = self.root/'.alphafold'; (managed/'downloads').mkdir()
        archive = managed/'downloads/python.tar.gz'
        with tarfile.open(archive,'w:gz') as tar:
            directory = tarfile.TarInfo('python'); directory.type = tarfile.DIRTYPE; directory.mode = 0o755; tar.addfile(directory)
            for name,content in [('python/source.py',b'print("verified")\n'),('python/source.pyc',b'shipped cache')]:
                item = tarfile.TarInfo(name); item.size = len(content); tar.addfile(item,io.BytesIO(content))
        m.extract_python(archive,managed/'python')
        bytecode = managed/'python/python/source.pyc'; self.assertFalse(bytecode.exists())
        bytecode.write_bytes(b'untrusted regenerated cache')
        pin = dict(sha256=m.digest(archive)); m.verify_python(managed,pin)
        self.assertFalse(bytecode.exists())
        (managed/'python/python/source.py').write_text('modified')
        with self.assertRaisesRegex(ValueError,'file changed'): m.verify_python(managed,pin)


    def test_default_uninstall_removes_owned_result_scratch_preserves_evidence(self):
        result=self.root/'benchmark_results/owned'; target=result/'GFP'; target.mkdir(parents=True)
        m.save(result/'.alphafold-result.json',dict(kind='alphafold-results',project=str(self.root)))
        m.save(target/'job.json',dict(out=str(target)))
        (target/'report.json').write_text('{}'); (target/'unrelaxed.pdb').write_text('prediction')
        for name in ('coreml_cache','tmp','cache','matplotlib','scratch'):
            directory=target/name; directory.mkdir(); (directory/'generated').write_text('cache')
        m.uninstall(self.root)
        self.assertTrue((target/'report.json').is_file()); self.assertTrue((target/'unrelaxed.pdb').is_file())
        for name in ('coreml_cache','tmp','cache','matplotlib','scratch'): self.assertFalse((target/name).exists())
        m.uninstall(self.root)


if __name__ == '__main__': unittest.main()
