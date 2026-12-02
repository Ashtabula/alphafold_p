"""Standard-library frontend tests (no accelerator or model weights needed)."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import run
from scripts import benchmark_assets as assets


class FrontendTests(unittest.TestCase):
    def test_reuse_roots_are_checkout_local_or_explicit(self):
        with tempfile.TemporaryDirectory() as d:
            parent = Path(d); root = parent/'fresh-clone'; local = root/'assets'; external = parent/'external-assets'; hidden = parent/'unrelated-assets'
            for path in (local, external, hidden): path.mkdir(parents=True)
            legacy = external/'previous-run/.loop/runtime/runner/example/build'; legacy.mkdir(parents=True)
            with patch.object(assets,'ROOT',root), patch.dict(assets.os.environ,{},clear=True):
                self.assertEqual(assets.find_builds([]),[local.resolve()])
                self.assertEqual(set(assets.find_builds([external])),{local.resolve(),external.resolve(),legacy.resolve()})
                with patch.dict(assets.os.environ,{'ALPHAFOLD_REUSE_ROOT':str(external)}):
                    self.assertEqual(set(assets.find_builds([])),{local.resolve(),external.resolve(),legacy.resolve()})
                (root/'direct_run.json').write_text(json.dumps({'build':str(legacy)}))
                self.assertEqual(set(assets.find_builds([])),{local.resolve(),legacy.resolve()})
                self.assertNotIn(hidden.resolve(),assets.find_builds([]))

    def test_fixed_targets(self):
        self.assertEqual([x[1] for x in assets.TARGETS.values()], [238,505,949,1531,2180])
        self.assertEqual(assets.check_sequence(assets.GFP,'gfp'),assets.GFP)
        with self.assertRaises(ValueError): assets.check_sequence('A'*238,'gfp')

    def test_msa_identity_and_width(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'msa.a3m'; p.write_text('>query\nACDE\n>homolog\nACx-E\n')
            h,n=assets.check_msa(p,'ACDE'); self.assertEqual(n,2)
            self.assertEqual(assets.check_msa(p,'ACDE',h),(h,2))
            with self.assertRaises(ValueError): assets.check_msa(p,'AAAA')
            p.write_text('>q\nACDE\n>h\nACD\n')
            with self.assertRaises(ValueError): assets.check_msa(p,'ACDE')

    def test_manifest_freezes(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); path=root/'targets/GFP'; path.mkdir(parents=True)
            (path/'target.fasta').write_text('>GFP\n'+assets.GFP+'\n')
            msa=path/'msa.a3m'; msa.write_text('>q\n'+assets.GFP+'\n>h\n'+assets.GFP[:-1]+'A\n')
            entry=(*assets.TARGETS['gfp'][:4],None)
            with patch.dict(assets.TARGETS,{'gfp':entry}):
                first=assets.prepare_target(root,'gfp',[])
                self.assertEqual(assets.prepare_target(root,'gfp',[]),first)
                msa.write_text(msa.read_text().replace('>h','>changed'))
                with self.assertRaises(ValueError): assets.prepare_target(root,'gfp',[])

    def test_status_and_csv(self):
        self.assertEqual(run.terminal_code(-9),137); self.assertEqual(run.terminal_code(75),75)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); rec=[dict(target='GFP',length=238,status='PASS',exit_code=0,warm_prediction_s=43.0,input={'msa_sha256':'a'}),dict(target='T1079',status='RESOURCE_ERROR',exit_code=75)]
            run.write_results(p,rec); self.assertEqual(json.loads((p/'benchmark.json').read_text()),rec)
            with (p/'benchmark.csv').open() as f: rows=list(csv.DictReader(f))
            self.assertEqual(rows[0]['msa_sha256'],'a'); self.assertEqual(rows[1]['exit_code'],'75')


if __name__ == '__main__': unittest.main()
