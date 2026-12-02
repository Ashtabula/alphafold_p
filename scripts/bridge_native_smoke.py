"""Small real Core ML/native stack probe, no biological/performance claim."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--flavor', choices=('stock','native'), required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from scripts.local_bridge import sha, write_json
    from scripts.local_bridge_activation import verify_install
    work = args.work.resolve()
    package = verify_install(work, args.flavor, require_smoke=False)
    for key, name in [('TMPDIR','tmp'), ('TMP','tmp'), ('TEMP','tmp'),('XDG_CACHE_HOME','cache')]:
        os.environ[key] = str(work.parent / name)
    # No inherited historical data or environment is used by this process.
    for key in list(os.environ):
        if key.startswith(('LOOP_', 'ALPHAFOLD_', 'PYTHONPATH')):
            os.environ.pop(key)
    if args.flavor == 'native':
        sys.path.insert(0, str(package.parent))
    output = work / (args.flavor + '-smoke-assets') / ('attempt-' + str(time.time_ns()))
    output.mkdir(parents=True, exist_ok=False)
    report = dict(status='FAIL', gates={}, binary_sha256=sha(package/'libcoremlpython.so'),
        biological_acceptance='NOT_RUN', ane_utilization='UNMEASURED',
        os_managed_caches='Core ML may write system caches outside explicit project scratch; not removed.',
        storage_before={p:shutil.disk_usage(p)._asdict() for p in ('/',str(work))})
    streams = [(output/name).open('wb') for name in ('stdout.log','stderr.log')]
    saved = [os.dup(1),os.dup(2)]
    sys.stdout.flush(); sys.stderr.flush()
    for descriptor, stream in zip((1,2),streams):
        os.dup2(stream.fileno(),descriptor)
    report['stdout'] = str(output/'stdout.log')
    report['stderr'] = str(output/'stderr.log')
    try:
        import numpy as np
        import coremltools as ct
        from coremltools import libcoremlpython as lib
        from coremltools.converters.mil import Builder as mb
        from coremltools.converters.mil.mil import types
        report['python'] = sys.version
        report['origins'] = dict(numpy=np.__file__, coremltools=ct.__file__, bridge=lib.__file__)
        report['gates']['isolated_origins'] = (Path(ct.__file__).resolve().parent == package and
            Path(np.__file__).resolve().is_relative_to(work.parent/'env'))
        paths = []
        for index in range(3 if args.flavor == 'native' else 1):
            if args.flavor == 'stock':
                @mb.program(input_specs=[mb.TensorSpec(shape=(2,2), dtype=types.fp32)], opset_version=ct.target.macOS15)
                def program(x):
                    return mb.add(x=x, y=x, name='out')
                inputs = [ct.TensorType(name='x', shape=(2,2), dtype=np.float32)]
                dtype = np.float32
            elif index < 2:
                @mb.program(input_specs=[mb.TensorSpec(shape=(2,2), dtype=types.fp16)], opset_version=ct.target.macOS15)
                def program(msa_act):
                    if index == 0:
                        return mb.mul(x=msa_act, y=np.float16(2), name='out')
                    return mb.add(x=msa_act, y=np.float16(1), name='out')
                inputs = [ct.TensorType(name='msa_act', shape=(2,2), dtype=np.float16)]
                dtype = np.float16
            else:
                @mb.program(input_specs=[mb.TensorSpec(shape=(2,2), dtype=types.fp16), mb.TensorSpec(shape=(2,2), dtype=types.fp16)], opset_version=ct.target.macOS15)
                def program(msa_act, pair_act):
                    return mb.add(x=pair_act, y=msa_act, name='out')
                inputs = [ct.TensorType(name=n, shape=(2,2), dtype=np.float16) for n in ('msa_act','pair_act')]
                dtype = np.float16
            model = ct.convert(program, convert_to='mlprogram', inputs=inputs,
                outputs=[ct.TensorType(name='out',dtype=dtype)], minimum_deployment_target=ct.target.macOS15,
                compute_units=ct.ComputeUnit.CPU_AND_GPU)
            path = output / ('stage%d.mlpackage' % index); model.save(str(path))
            paths.append(ct.models.utils.compile_model(str(path), destination_path=str(output/('stage%d.mlmodelc'%index))))
        x = np.arange(4, dtype=np.float16).reshape(2,2)
        if args.flavor == 'stock':
            runner = ct.models.CompiledMLModel(paths[0], compute_units=ct.ComputeUnit.CPU_AND_GPU)
            for _ in range(8):
                result = runner.predict({'x':x.astype(np.float32)})['out']
                np.testing.assert_array_equal(result, x*2)
            report['gates']['stock_predict'] = True
        else:
            runner = lib._NativeMainStack(paths, [[{}, {}, {}], [{}, {}, {}]], False, False, False, False)
            feed = dict(msa_act=x, pair_act=x.copy(), msa_mask=np.ones((2,2),np.float32), pair_mask=np.ones((2,2),np.float32))
            before = {k:v.copy() for k,v in feed.items()}
            result = runner.predict(feed)
            first = result
            held = {k:result[k].copy() for k in ('msa_out','pair_out')}
            for _ in range(8):
                result = runner.predict(feed)
                np.testing.assert_array_equal(result['msa_out'], x*4+3)
                np.testing.assert_array_equal(result['pair_out'], x*7+4)
                assert result['msa_out'].dtype == result['pair_out'].dtype == np.float16
            raised = False
            try:
                runner.predict(feed, 2)
            except RuntimeError as exc:
                raised = 'Injected native stage failure' in str(exc)
            recovered = runner.predict(feed)
            report['gates'].update(fp16_exact=True, six_stage_calls=len(result['stage_s']) == 6,
                injected_error=raised, recovery=all(np.array_equal(recovered[k],v) for k,v in held.items()),
                output_lifetime=all(np.array_equal(first[k],v) and not np.shares_memory(first[k],result[k]) for k,v in held.items()),
                inputs_unchanged=all(np.array_equal(feed[k],v) for k,v in before.items()))
        report['status'] = 'PASS' if all(report['gates'].values()) else 'FAIL'
    except BaseException as exc:
        report['error'] = repr(exc)
        report['traceback'] = traceback.format_exc()
        traceback.print_exc()
    finally:
        report['storage_after'] = {p:shutil.disk_usage(p)._asdict() for p in ('/',str(work))}
        sys.stdout.flush(); sys.stderr.flush()
        for descriptor, old in zip((1,2),saved):
            os.dup2(old,descriptor); os.close(old)
        for stream in streams:
            stream.close()
        report['reported_ane_compiler_failures'] = (output/'stderr.log').read_bytes().count(b'ANECCompile() FAILED')
        report['gates']['no_reported_ane_compiler_failure'] = report['reported_ane_compiler_failures'] == 0
        if not all(report['gates'].values()):
            report['status'] = 'FAIL'
        write_json(output/'report.json',report)
        write_json(work / (args.flavor+'-smoke.json'), report)
    print(work/(args.flavor+'-smoke.json'), flush=True)
    if report['status'] != 'PASS':
        raise RuntimeError('Bridge smoke failed; see retained report and streams')


if __name__ == '__main__':
    main()
