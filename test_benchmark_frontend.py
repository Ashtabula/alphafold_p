"""Standard-library frontend tests (no accelerator or model weights needed)."""
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import tarfile
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from scripts import benchmark_runner as run
from scripts import benchmark_assets as assets


class FrontendTests(unittest.TestCase):
    def test_reuse_roots_are_checkout_local_or_explicit(self):
        with tempfile.TemporaryDirectory() as d:
            parent=Path(d); root=parent/'fresh clone'; local=root/'assets'
            external=parent/'external'; hidden=parent/'unrelated'
            for path in (local,external,hidden): path.mkdir(parents=True)
            with patch.object(assets,'ROOT',root), patch.dict(os.environ,{},clear=True):
                self.assertEqual(assets.find_builds([]),[local.resolve()])
                self.assertEqual(set(assets.find_builds([external])),{local.resolve(),external.resolve()})
                self.assertNotIn(hidden.resolve(),assets.find_builds([]))

    def test_fixed_targets(self):
        self.assertEqual([x[1] for x in assets.TARGETS.values()], [238,505,949,1531,2180])
        self.assertEqual(assets.check_sequence(assets.GFP,'gfp'),assets.GFP)
        with self.assertRaises(ValueError): assets.check_sequence('A'*238,'gfp')

    def test_automatic_suite_and_explicit_overrides(self):
        for args,keys in [([],list(assets.TARGETS)),(['--target','gfp','--no-fetch-msas'],['gfp']),(['--target','500','--fetch-msas'],['500'])]:
            with self.subTest(args=args), tempfile.TemporaryDirectory() as d, patch.object(run,'ROOT',Path(d)), patch.object(run,'find_builds',return_value=[]), patch.object(run,'stage_weights') as weights, patch.object(run,'select_dependency',return_value='/unused/bridge'), patch.object(run,'command',return_value='fixture'), patch.object(run,'prepare_target',side_effect=lambda root,key: dict(target=assets.TARGETS[key][0],length=assets.TARGETS[key][1])) as prepare, patch.object(run,'run_one',return_value=dict(status='PASS',exit_code=0)) as execute, patch('sys.argv',['benchmark_runner.py','--device','gpu','--asset-dir',d+'/assets']+args), patch('sys.stdin.isatty',return_value=True), patch('builtins.input',side_effect=AssertionError('unexpected prompt')):
                self.assertEqual(run.main(),0)
                self.assertEqual([c.args[1] for c in prepare.call_args_list],keys)
                self.assertIs(weights.call_args.kwargs['allow_download'],True)
                self.assertEqual(execute.call_count,len(keys))
                self.assertTrue(all(c.args[0]['warm_runs']==1 for c in execute.call_args_list))
                self.assertTrue(all(c.args[0]['backend']=='gpu' for c in execute.call_args_list))

    def test_dual_backend_serial_and_comparison_is_not_acceptance(self):
        with tempfile.TemporaryDirectory() as d, patch.object(run.sys,'platform','darwin'), patch.object(run,'ROOT',Path(d)), patch.object(run,'find_builds',return_value=[]), patch.object(run,'stage_weights'), patch.object(run,'select_dependency',return_value='/fixture/bridge'), patch.object(run,'command',return_value='fixture'), patch.object(run,'prepare_target',side_effect=lambda root,key: dict(target=assets.TARGETS[key][0],length=assets.TARGETS[key][1])), patch.object(run,'run_one',return_value=dict(status='PASS',exit_code=0)) as execute, patch.object(run,'compare_pair',return_value=dict(status='COMPARISON_ERROR',reason='fixture')) as compare, patch('sys.argv',['benchmark_runner.py','--target','gfp','--asset-dir',d+'/assets','--out-dir',d+'/suite','--scratch-root',d+'/scratch']):
            self.assertEqual(run.main(),0)
            self.assertEqual([c.args[0]['backend'] for c in execute.call_args_list],['gpu','npu'])
            self.assertEqual([Path(c.args[0]['out']).relative_to(Path(d)/'suite').as_posix() for c in execute.call_args_list],['gpu/GFP','npu/GFP'])
            self.assertEqual([Path(c.args[0]['scratch']).relative_to(Path(d)/'scratch').as_posix() for c in execute.call_args_list],['gpu/GFP','npu/GFP'])
            self.assertEqual(compare.call_count,1)
            self.assertEqual(json.loads((Path(d)/'suite/comparison.json').read_text())[0]['status'],'COMPARISON_ERROR')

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
            root=Path(d)
            source=root/'bundle/GFP'; source.mkdir(parents=True)
            fasta=source/'target.fasta'; fasta.write_text('>GFP\n'+assets.GFP+'\n')
            raw=('>q\n'+assets.GFP+'\n>h\n'+assets.GFP[:-1]+'A\n').encode()
            archive=source/'msa.a3m.gz'; archive.write_bytes(gzip.compress(raw, mtime=0))
            manifest=dict(target='GFP',length=238,sequence_sha256=hashlib.sha256(assets.GFP.encode()).hexdigest(),
                          fasta_sha256=assets.digest(fasta),msa_sha256=hashlib.sha256(raw).hexdigest(),
                          historical_msa_sha256=None,msa_bytes=len(raw),msa_rows=2,msa_gzip_sha256=assets.digest(archive))
            assets.save(source/'manifest.json',manifest)
            entry=(*assets.TARGETS['gfp'][:4],None)
            with patch.dict(assets.TARGETS,{'gfp':entry}), patch.object(assets,'BUNDLED_INPUTS',source.parent):
                first=assets.prepare_target(root/'cache','gfp')
                self.assertEqual(assets.prepare_target(root/'cache','gfp'),first)
                msa=Path(first['msa']); msa.write_text(msa.read_text().replace('>h','>changed'))
                with self.assertRaisesRegex(ValueError,'MSA SHA256 mismatch'):
                    assets.prepare_target(root/'cache','gfp')
                archive.write_bytes(b'corrupt bundle')
                with self.assertRaisesRegex(ValueError,'bundle.*archive SHA256 mismatch'):
                    assets.prepare_target(root/'fresh','gfp')

    def test_status_and_csv(self):
        self.assertEqual(run.terminal_code(-9),137); self.assertEqual(run.terminal_code(75),75)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); rec=[dict(target='GFP',length=238,status='PASS',exit_code=0,warm_prediction_s=43.0,input={'msa_sha256':'a'}),dict(target='T1079',status='RESOURCE_ERROR',exit_code=75)]
            run.write_results(p,rec); self.assertEqual(json.loads((p/'benchmark.json').read_text()),rec)
            with (p/'benchmark.csv').open() as f: rows=list(csv.DictReader(f))
            self.assertEqual(rows[0]['msa_sha256'],'a'); self.assertEqual(rows[1]['exit_code'],'75')

    def test_prediction_accounting_across_stack_and_runtime_replacements(self):
        def stack():
            return dict(calls=0, executed_layers=0, native_loop=True,
                        cache_events=[], retired_specializations=[], native_timings=[],
                        fallbacks=[])

        def runtime(generation=1, failed=False):
            current = stack()
            return SimpleNamespace(
                preparation_generation=generation, surgical_main_stack=SimpleNamespace(report=lambda: current),
                fallback_counts={}, call_counts={}, stage_timings={}, compute_plans={},
                compile_stats={'failed_subgraphs': ['Extra preparation failed'] if failed else []}), current

        rt, current = runtime(0)
        runner = SimpleNamespace(_coreml_runtime=rt)
        total, predictions = {}, []
        for i in range(4):
            before = run.runtime_snapshot(runner)
            if i in (0, 2):
                current = stack()
                rt.surgical_main_stack = SimpleNamespace(report=lambda: current)
                rt.preparation_generation += 1
            if i == 3:
                rt, current = runtime()
                runner._coreml_runtime = rt
            rt.call_counts['path/fused_extra_block'] = rt.call_counts.get('path/fused_extra_block', 0) + 16
            rt.stage_timings['extra_block_total_s'] = rt.stage_timings.get('extra_block_total_s', 0) + 2
            current['calls'] += 4
            current['executed_layers'] += 192
            for _ in range(4):
                current['native_timings'].append({'native_wall_s': 0.25})
                current['cache_events'].append({'event': 'pass_release'})
                current['retired_specializations'].append({'report': {'preparation': {'models': [
                    {'stage': 'msa', 'rank1_7_of_7_ne_preference': True}]}}})
            observation = run.prediction_runtime(before, run.runtime_snapshot(runner))
            self.assertEqual(observation['call_counts']['path/fused_extra_block'], 16)
            self.assertEqual(observation['stage_timings']['extra_block_total_s'], 2)
            main = observation['main']
            self.assertEqual(main['calls'], 4)
            self.assertEqual(main['executed_layers'], 192)
            self.assertEqual(run._aggregate_native_stages(main['native_timings'])['native_wall_s'], 1)
            run.accumulate_runtime(total, observation)
            predictions.append(dict(native_calls=main['calls'], executed_layers=main['executed_layers']))

        self.assertEqual(total['main']['calls'], 16)
        self.assertEqual(total['main']['executed_layers'], 768)
        self.assertEqual(len(total['main']['retired_specializations']), 16)
        self.assertEqual(len(total['main']['cache_events']), 16)
        self.assertEqual(len(total['main']['native_timings']), 16)
        self.assertEqual(total['stage_timings']['extra_block_total_s'], 8)
        self.assertEqual([entry['generation'] for entry in total['preparation_generations']], [1, 2, 1])
        self.assertEqual(run.route_mismatch(total, predictions, True, 4), (False, True))
        self.assertEqual(run.route_mismatch(total, predictions[:3], True, 4), (True, True))
        before = run.runtime_snapshot(runner)
        runner._coreml_runtime, _ = runtime(failed=True)
        run.accumulate_runtime(total, run.prediction_runtime(before, run.runtime_snapshot(runner)))
        before = run.runtime_snapshot(runner)
        runner._coreml_runtime, _ = runtime()
        run.accumulate_runtime(total, run.prediction_runtime(before, run.runtime_snapshot(runner)))
        self.assertEqual(total['compile_stats']['failed_subgraphs'], ['Extra preparation failed'])
        self.assertTrue(run.route_mismatch(total, predictions, False, 4)[0])

    def test_native_timing_delta_with_lru_reordering(self):
        a, b, c = ({'native_wall_s': t} for t in (1, 2, 3))
        before = {'main': {'native_timings': [a, b]}}
        after = {'main': {'native_timings': [b, c, a]}}
        self.assertEqual(run.prediction_runtime(before, after)['main']['native_timings'], [c])

    def test_selected_verified_weight_member_and_tampering(self):
        # Small controlled archive tests extraction, not official download success.
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); (root/'downloads').mkdir()
            payload=b'controlled model member fixture'
            archive=root/'downloads/alphafold_params_2022-12-06.tar'
            with tarfile.open(archive,'w') as tar:
                member=tarfile.TarInfo('params_model_3_ptm.npz'); member.size=len(payload)
                tar.addfile(member,io.BytesIO(payload))
            with patch('scripts.managed_install.download') as download, patch.object(assets,'WEIGHTS_SHA256',hashlib.sha256(payload).hexdigest()):
                with self.assertRaisesRegex(FileNotFoundError,'Verified model weights are missing'):
                    assets.stage_weights(root,[])
                download.assert_not_called()
                target=assets.stage_weights(root,[],allow_download=True)
                self.assertEqual(target.read_bytes(),payload)
                self.assertEqual(download.call_count,1)
                self.assertEqual(assets.stage_weights(root,[]),target)
                self.assertEqual(download.call_count,1)
                target.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError,'weights SHA256 mismatch'):
                    assets.stage_weights(root,[])

    def test_all_packaged_datasets_extract_offline(self):
        with tempfile.TemporaryDirectory() as d, patch('socket.create_connection', side_effect=AssertionError('network access')):
            for key,(name,length,*_) in assets.TARGETS.items():
                with self.subTest(target=name):
                    result=assets.prepare_target(Path(d),key)
                    self.assertEqual(result['length'],length)
                    self.assertEqual(assets.digest(result['msa']),result['msa_sha256'])
                    self.assertGreater(result['msa_rows'],1)
                    self.assertEqual(result['historical_msa_match'], name in ('GFP','T1079'))

    def test_cuda_lock_requires_gpu_runtime_and_pinned_hashes(self):
        root=Path(__file__).resolve().parent
        entries=(root/'scripts/requirements-Linux-x86_64.lock').read_text().splitlines()
        packages={line.split('==')[0].lower().replace('_','-'):line for line in entries if line and not line.startswith('#')}
        for name in ('jax','jaxlib','jax-cuda12-plugin','jax-cuda12-pjrt','nvidia-cublas-cu12','nvidia-cudnn-cu12','tensorflow-cpu','numpy'):
            self.assertIn(name,packages)
        for line in packages.values():
            self.assertIn('==',line)
            self.assertRegex(line,r'--hash=sha256:[0-9a-f]{64}')
        self.assertIn('jax==0.4.38',packages['jax'])
        self.assertIn('numpy==1.26.4',packages['numpy'])
        self.assertIn("jax.default_backend() != 'gpu'",(root/'scripts/installation_smoke.py').read_text())

    def test_worker_temp_aliases_share_owned_directory(self):
        from scripts import direct_process
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'GFP'
            execution=dict(returncode=2,signal=None,target_exit_verified=True,streams_closed=True)
            def supervise(argv,root,env,output,**kwargs):
                self.assertEqual(env['TMPDIR'],env['TMP'])
                self.assertEqual(env['TMPDIR'],env['TEMP'])
                self.assertTrue(Path(env['TMPDIR']).is_dir())
                for name in ('stderr.log','stdout.log'): (output/name).write_text('')
                return execution
            with patch.object(direct_process,'supervise',side_effect=supervise):
                result=run.run_one(dict(out=str(out),input=dict(target='GFP',length=238),dependency_build=None,cuda_device='0'),'/unused/python')
            self.assertEqual(result['exit_code'],2)

    def test_actual_root_preserves_child_exit_contracts(self):
        # These are synthetic subprocess contracts, never real OOM evidence.
        root=Path(__file__).resolve().parent
        scratch=root/'.loop/runtime/root-contracts'; scratch.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch,prefix='root with spaces ') as d:
            candidate=Path(d); (candidate/'scripts').mkdir()
            (candidate/'run.py').write_bytes((root/'run.py').read_bytes())
            (candidate/'scripts/benchmark_progress.py').write_bytes((root/'scripts/benchmark_progress.py').read_bytes())
            (candidate/'.alphafold').mkdir()
            # No pre-existing installation marker: ordinary run must provision.
            (candidate/'scripts/managed_install.py').write_text(
                'import contextlib, os, sys\n'
                'def ensure(root, device, **kwargs): print("provision", device); return sys.executable\n'
                'def host_key(): return os.getenv("FIXTURE_PLATFORM", "Darwin-arm64")\n'
                '@contextlib.contextmanager\n'
                'def installation_lock(root):\n'
                '    with (root/"run.py").open("rb") as f: yield f.fileno()\n'
                'def isolated_env(managed): return os.environ.copy()\n')
            for code in (0,2,65,75,'signal'):
                (candidate/'scripts/benchmark_runner.py').write_text(
                    'import os,signal\nos.write(1,b"child stdout\\n")\nos.write(2,b"child stderr\\n")\n'+
                    ('signal.raise_signal(signal.SIGTERM)\n' if code=='signal' else 'raise SystemExit(%s)\n' % code))
                result=subprocess.run([sys.executable,str(candidate/'run.py'),'--device','gpu'],capture_output=True,timeout=10)
                self.assertEqual(result.returncode,143 if code=='signal' else code)
                self.assertIn(b'child stdout',result.stdout); self.assertIn(b'child stderr',result.stderr)
            (candidate/'scripts/benchmark_runner.py').write_text(
                'import sys\nprint("dispatch", *sys.argv[1:])\n')
            for args, platform, forwarded, provisioned in [
                (['--device','npu','--target','gfp','--warm-runs','1'], 'Darwin-arm64',
                 '--device npu --target gfp --warm-runs 1', 'npu'),
                ([], 'Darwin-arm64', '--device both', 'npu'),
                ([], 'Linux-x86_64', '--device gpu', 'gpu'),
            ]:
                with self.subTest(args=args, platform=platform):
                    result = subprocess.run(
                        [sys.executable, 'run.py', *args], cwd=candidate,
                        env={**os.environ, 'FIXTURE_PLATFORM': platform},
                        capture_output=True, text=True, timeout=10)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual([line for line in result.stdout.splitlines() if line.startswith('dispatch ')],
                                     [f'dispatch {forwarded}'])
                    self.assertIn(f'provision {provisioned}', result.stdout)
            result = subprocess.run([sys.executable, 'run.py', '--help'], cwd=candidate,
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0)
            self.assertIn('python3 run.py --device npu --target gfp --warm-runs 1', result.stdout)
            self.assertIn('gfp|500|1000|1500|2000|all', result.stdout)
            self.assertNotIn('dispatch ', result.stdout)

    def test_native_progress_is_forwarded_before_exit(self):
        from scripts.direct_process import supervise
        scratch=Path(__file__).resolve().parent/'.loop/runtime/stream-contracts'; scratch.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as d:
            out=Path(d); script=out/'progress.py'
            script.write_text('import time\nprint("ready",flush=True)\ntime.sleep(1)\n')
            result=[]
            def run(): result.append(supervise([sys.executable,str(script)],out,os.environ.copy(),out))
            with patch.object(sys,'stdout',SimpleNamespace(buffer=io.BytesIO())),patch.object(sys,'stderr',SimpleNamespace(buffer=io.BytesIO())):
                child=threading.Thread(target=run); child.start()
                deadline=time.monotonic()+3
                while time.monotonic()<deadline and child.is_alive():
                    if (out/'stdout.log').exists() and (out/'stdout.log').stat().st_size: break
                    time.sleep(.01)
                forwarded_while_running=child.is_alive() and (out/'stdout.log').read_bytes()==b'ready\n'
                child.join(5)
            self.assertTrue(forwarded_while_running)
            self.assertFalse(child.is_alive()); self.assertTrue(result[0]['streams_closed'])

    def test_cross_platform_replay_export_round_trip(self):
        try:
            import numpy as np
            from alphafold.common import residue_constants
            from scripts import cross_platform_replay as replay
        except ImportError as exc:
            self.skipTest(f'replay dependency unavailable: {exc}')
        n_res = 5
        aatype = np.array([0, 1, 2, 3, 4], dtype=np.int32)
        residue_index = np.arange(n_res, dtype=np.int32)
        features = {
            'aatype': np.tile(aatype[None, :], (4, 1)),
            'residue_index': np.tile(residue_index[None, :], (4, 1)),
            'msa_mask': np.ones((4, 8, n_res), dtype=np.float32),
            'extra_msa_mask': np.zeros((4, 16, n_res), dtype=np.float32),
        }
        atom_mask = np.zeros((n_res, residue_constants.atom_type_num), dtype=np.float32)
        atom_mask[:, 1] = 1.0  # CA present on every residue
        coords = np.zeros((n_res, residue_constants.atom_type_num, 3), dtype=np.float32)
        coords[:, 1, :] = np.array(
            [[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [7.6, 1.0, 0.0], [11.4, 0.0, 0.0], [15.2, 1.0, 0.0]],
            dtype=np.float32,
        )
        pred_cold = {
            'plddt': np.array([91.0, 92.5, 93.0, 94.5, 95.0], dtype=np.float32),
            'ptm': np.float32(0.875),
            'predicted_aligned_error': np.full((n_res, n_res), 1.25, dtype=np.float32),
            'structure_module': {'final_atom_positions': coords, 'final_atom_mask': atom_mask},
        }
        pred_warm = {
            'plddt': pred_cold['plddt'].copy(),
            'ptm': np.float32(0.875),
            'predicted_aligned_error': pred_cold['predicted_aligned_error'].copy(),
            'structure_module': {'final_atom_positions': coords.copy(), 'final_atom_mask': atom_mask.copy()},
        }
        feat_sha = replay.feature_digest(features)
        report = {
            'input': {'target': 'SYN5', 'length': n_res, 'sequence_sha256': 'a' * 64, 'msa_sha256': 'b' * 64},
            'model': 'model_3_ptm', 'seed': 42, 'recycles': 3, 'subbatch': 16,
            'templates': False, 'relaxation': False,
            'processed_features_sha256': feat_sha,
            'weights_sha256': 'c' * 64,
            'backend': 'Core ML CPU_AND_GPU + JAX CPU',
            'precision': 'Core ML FP16',
            'hardware': {'cpu': 'fixture'},
            'versions': {'python': '3.12'},
        }
        cfg = SimpleNamespace(to_dict=lambda: {'model': {'num_recycle': 3, 'global_config': {'subbatch_size': 16}}})
        with tempfile.TemporaryDirectory() as d:
            bundle = Path(d) / 'replay_bundle'
            manifest = replay.export_input(bundle, features, cfg, report, Path(__file__).resolve().parent)
            self.assertEqual(manifest['processed_features_sha256'], feat_sha)
            replay.export_prediction(bundle, features, pred_cold, 'cold')
            replay.export_prediction(bundle, features, pred_warm, 'warm')
            final_manifest = replay.read_json(bundle / 'manifest.json')
            for name in ('processed_features.npz', 'model_config.json', 'prediction_cold.npz', 'prediction_warm.npz'):
                self.assertTrue(replay.checked_file(bundle, final_manifest, name).is_file())
            reloaded_features = replay.load_npz(bundle / 'processed_features.npz')
            self.assertEqual(replay.feature_digest(reloaded_features), feat_sha)
            cold_arrs = replay.load_npz(bundle / 'prediction_cold.npz')
            warm_arrs = replay.load_npz(bundle / 'prediction_warm.npz')
            for key in ('atom_positions', 'atom_mask', 'aatype', 'residue_index', 'plddt', 'ptm', 'pae'):
                self.assertTrue(np.array_equal(cold_arrs[key], warm_arrs[key]), f'round-trip mismatch for {key}')
            cmp_metrics = replay.compare_predictions(cold_arrs, warm_arrs)
            self.assertEqual(cmp_metrics['ca_count'], n_res)
            self.assertAlmostEqual(cmp_metrics['ca_rmsd_A'], 0.0, places=12)
            self.assertEqual(cmp_metrics['plddt_mae'], 0.0)
            self.assertEqual(cmp_metrics['ptm_abs_difference'], 0.0)
            self.assertEqual(cmp_metrics['pae_mae_A'], 0.0)

    def test_benchmark_worker_exercises_replay_exports_outside_timed_predict(self):
        try:
            import numpy as np
            import coremltools as ct
            from alphafold.common import residue_constants
            from alphafold.data import pipeline as af_pipeline
            from alphafold.model import config as af_config, data as af_data, model as af_model
            from scripts import cross_platform_replay as replay
            from scripts import local_bridge_activation as bridge_act
        except ImportError as exc:
            self.skipTest(f'worker replay fixture dependency unavailable: {exc}')
        if sys.platform != 'darwin':
            self.skipTest('Mac replay export path requires darwin')
        n_res = 5
        aatype = np.array([0, 1, 2, 3, 4], dtype=np.int32)
        residue_index = np.arange(n_res, dtype=np.int32)
        features = {
            'aatype': np.tile(aatype[None, :], (4, 1)),
            'residue_index': np.tile(residue_index[None, :], (4, 1)),
            'msa_mask': np.ones((4, 8, n_res), dtype=np.float32),
            'extra_msa_mask': np.zeros((4, 16, n_res), dtype=np.float32),
        }
        atom_mask = np.zeros((n_res, residue_constants.atom_type_num), dtype=np.float32)
        atom_mask[:, 1] = 1.0
        coords = np.zeros((n_res, residue_constants.atom_type_num, 3), dtype=np.float32)
        coords[:, 1, :] = np.array(
            [[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [7.6, 1.0, 0.0], [11.4, 0.0, 0.0], [15.2, 1.0, 0.0]],
            dtype=np.float32,
        )
        pred_template = {
            'plddt': np.array([90.0, 91.0, 92.0, 93.0, 94.0], dtype=np.float32),
            'ptm': np.float32(0.85),
            'predicted_aligned_error': np.full((n_res, n_res), 1.5, dtype=np.float32),
            'structure_module': {'final_atom_positions': coords, 'final_atom_mask': atom_mask},
        }
        events = []
        orig_export_input = replay.export_input
        orig_export_prediction = replay.export_prediction

        def spy_export_input(*args, **kwargs):
            events.append('export_input')
            return orig_export_input(*args, **kwargs)

        def spy_export_prediction(directory, feat, pred, phase):
            events.append(f'export_prediction_{phase}')
            time.sleep(0.05)
            return orig_export_prediction(directory, feat, pred, phase)

        class FakeDataPipeline:
            def __init__(self, use_precomputed_msas=True):
                pass
            def process(self, input_fasta_path, msa_output_dir):
                return {'msa': np.zeros((2, n_res), dtype=np.int32)}

        class FakeRuntime:
            progress_hook = None
            surgical_main_stack = None
            preparation_generation = 0
            def __init__(self):
                self.fallback_counts = {}
                self.call_counts = {}
                self.compile_stats = {}
                self.compute_plans = {}
                self.stage_timings = {}

        class FakeRunModel:
            fail_preparation = False
            def __init__(self, cfg, params, **kwargs):
                self.config = cfg
                self._coreml_runtime = FakeRuntime()
                self.last_coreml_prepare_s = 0.0
                self._predict_idx = 0
            def process_features(self, raw, random_seed=42):
                events.append('process_features')
                return dict(features)
            def predict(self, feat, random_seed=42):
                events.append(f'predict_{self._predict_idx}')
                self._predict_idx += 1
                start = time.perf_counter()
                self._coreml_runtime.preparation_generation = 1
                time.sleep(0.001)
                self.last_coreml_prepare_s = time.perf_counter() - start
                if self.fail_preparation:
                    self._coreml_runtime.compile_stats['failed_subgraphs'] = ['Extra preparation failed']
                return pred_template
            def close(self):
                pass

        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            out = base / 'out'; out.mkdir()
            scratch = base / 'scratch'; scratch.mkdir()
            assets_dir = base / 'assets'; (assets_dir / 'params').mkdir(parents=True)
            weights_path = assets_dir / 'params/params_model_3_ptm.npz'
            weights_path.write_bytes(b'fixture-weights')
            fasta_path = base / 'target.fasta'; fasta_path.write_text('>SYN5\nARNDC\n')
            msa_path = base / 'msa.a3m'; msa_path.write_text('>q\nARNDC\n')
            job = {
                'out': str(out),
                'scratch': str(scratch),
                'assets': str(assets_dir),
                'backend': 'gpu',
                'warm_runs': 1,
                'subbatch': 16,
                'dependency_build': str(base / 'bridge'),
                'input': {
                    'target': 'SYN5',
                    'length': n_res,
                    'fasta': str(fasta_path),
                    'msa': str(msa_path),
                    'sequence_sha256': hashlib.sha256(b'ARNDC').hexdigest(),
                    'msa_sha256': hashlib.sha256(msa_path.read_bytes()).hexdigest(),
                },
            }
            job_path = out / 'job.json'
            job_path.write_text(json.dumps(job))
            ct_pkg_dir = Path(ct.__file__).resolve().parent
            with patch.object(run.sys, 'prefix', str(base / 'env')), \
                 patch.object(bridge_act, 'verify_install', return_value=ct_pkg_dir), \
                 patch.object(af_pipeline, 'DataPipeline', FakeDataPipeline), \
                 patch.object(af_data, 'get_model_haiku_params', return_value={}), \
                 patch.object(af_model, 'RunModel', FakeRunModel), \
                 patch.object(replay, 'export_input', side_effect=spy_export_input), \
                 patch.object(replay, 'export_prediction', side_effect=spy_export_prediction):
                code = run.worker(job_path)
                failed_out = base / 'failed'
                failed_out.mkdir()
                failed_job_path = failed_out / 'job.json'
                failed_job_path.write_text(json.dumps({**job, 'out': str(failed_out), 'warm_runs': 2}))
                FakeRunModel.fail_preparation = True
                self.assertEqual(run.worker(failed_job_path), 1)
                failed = json.loads((failed_out / 'worker.json').read_text())
                self.assertEqual(failed['status'], 'ROUTE_MISMATCH')
                self.assertEqual(failed['runtime']['failed_subgraphs'], ['Extra preparation failed'])
                self.assertEqual(len(failed['predictions']), 3)
            self.assertEqual(code, 0)
            self.assertEqual(
                events[:6],
                ['process_features', 'export_input', 'predict_0', 'export_prediction_cold', 'predict_1', 'export_prediction_warm'],
            )
            worker_report = json.loads((out / 'worker.json').read_text())
            self.assertEqual(worker_report['status'], 'PASS')
            self.assertEqual(worker_report['replay_bundle'], 'replay_bundle')
            self.assertGreater(worker_report['replay_input_export_s'], 0.0)
            self.assertEqual(len(worker_report['replay_prediction_export_s']), 2)
            # Export spies sleep 50ms; timed predictions must exclude export durations.
            self.assertGreaterEqual(worker_report['replay_prediction_export_s'][0], 0.04)
            self.assertGreaterEqual(worker_report['replay_prediction_export_s'][1], 0.04)
            self.assertLess(worker_report['cold_prediction_and_compile_s'], 0.03)
            self.assertLess(worker_report['warm_samples_s'][0], 0.03)
            for prediction in worker_report['predictions']:
                self.assertGreater(prediction['coreml_prepare_s'], 0.0)
                self.assertAlmostEqual(prediction['seconds'] - prediction['coreml_prepare_s'],
                                       prediction['unattributed_residual_s'], places=6)
            bundle = out / 'replay_bundle'
            manifest = replay.read_json(bundle / 'manifest.json')
            for name in ('processed_features.npz', 'model_config.json', 'prediction_cold.npz', 'prediction_warm.npz'):
                self.assertTrue(replay.checked_file(bundle, manifest, name).is_file())


if __name__ == '__main__': unittest.main()

# 2026-12-01: Add all-target, MSA override and unchanged warm-run regression tests (lines 37).

# 2026-12-02: Cover bundled input integrity, offline staging and explicit provisioning.
