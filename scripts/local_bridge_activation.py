"""Activate locally built bridges only after checking inputs and build artifacts.

The trust root is this source checkout and the pinned recipe. This detects
replacement/corruption of installation files; it is not a security boundary
against an actor able to rewrite the trusted installer and all build state.
"""
import json
from pathlib import Path
import shutil
import sys
import sysconfig
import time

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.local_bridge import (BASE, RECIPE, apply_patch, checked, macho_arm64,
                                  recipe_identity, sha, verify_sources, write_json)


def build_inventory(work):
    result = {}
    for flavor in ('stock', 'native'):
        folder = work / flavor / 'build'
        for path in sorted(folder.rglob('*')):
            if path.is_file() and (path.suffix in ('.o', '.a') or path.name in
                    ('link.txt', 'flags.make', 'build.make', 'CMakeCache.txt', 'libcoremlpython.dylib')):
                result[str(path.relative_to(work))] = sha(path)
        if not any(name.startswith(flavor + '/') and name.endswith('CoreMLPython.mm.o') for name in result):
            raise ValueError('Missing completed bridge compilation objects')
    return result


def verify_build(work):
    work = Path(work).resolve()
    gate = verify_sources(work)
    record = json.loads((work / 'build.json').read_text())
    if (record['recipe'] != recipe_identity() or
            record['source_gate'] != sha(work / 'source-gate.json') or
            record['abi'] != sysconfig.get_config_var('SOABI')):
        raise ValueError('Build recipe/ABI provenance mismatch')
    for flavor in ('stock', 'native'):
        binary = work / flavor / 'build/libcoremlpython.dylib'
        if not macho_arm64(binary):
            raise ValueError('Expected arm64 binary')
        checked(binary, record['outputs'][flavor]['binary'])
        checked(work / flavor / 'build/CMakeCache.txt', record['outputs'][flavor]['cmake_cache'])
    return record


def stage(work, package):
    """Called only after successful local builds; retain wheel originals."""
    work, package = Path(work).resolve(), Path(package).resolve()
    verify_build(work)
    managed = work.parent
    if not package.is_relative_to(managed / 'env') or package.name != 'coremltools':
        raise ValueError('Only this installation environment can be modified')
    pristine = work / 'wheel-original'
    pristine.mkdir(exist_ok=True)
    for source, target in ((package/'libcoremlpython.so', pristine/'libcoremlpython.so'),
                           (package/'models/model.py', pristine/'model.py')):
        if not target.exists():
            pending = target.with_suffix('.pending')
            shutil.copyfile(source, pending)
            pending.replace(target)
    # Verify Python wrapper against the pinned Apple archive source, not a receipt.
    source_wrapper = work / 'stock' / ('coremltools-' + BASE) / 'coremltools/models/model.py'
    checked(package / 'models/model.py', sha(source_wrapper))
    site = work / 'native/site'
    site.mkdir(exist_ok=True)
    native = site / 'coremltools'
    pending = site / ('staging-' + str(time.time_ns()))
    shutil.copytree(package, pending, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copyfile(work / 'native/build/libcoremlpython.dylib', pending / 'libcoremlpython.so')
    wrapper = apply_patch(source_wrapper.read_text(), (RECIPE / 'python-model.patch').read_text())
    (pending / 'models/model.py').write_text(wrapper)
    if native.exists():
        native.rename(site / ('interrupted-' + str(time.time_ns())))
    pending.rename(native)
    stock_pending = package / 'libcoremlpython.pending'
    shutil.copyfile(work / 'stock/build/libcoremlpython.dylib', stock_pending)
    stock_pending.replace(package / 'libcoremlpython.so')
    record = dict(version=1, recipe=recipe_identity(), build=sha(work / 'build.json'),
                  artifacts=build_inventory(work),
                  packages={'stock':str(package.relative_to(managed)),
                            'native':str(native.relative_to(managed))})
    write_json(work / 'activation.json', record)
    native = verify_install(work, 'native', require_smoke=False)
    verify_install(work, 'stock', require_smoke=False)
    write_json(work / 'stage-gate.json', dict(status='PASS', gates=dict(
        verified_build_inputs=True, compilation_objects_retained=True,
        installed_binary_identities=True, wrapper_identity=True),
        activation_sha256=sha(work/'activation.json')))
    return native


def verify_install(work, flavor, require_smoke=True):
    work = Path(work).resolve()
    build = verify_build(work)
    record = json.loads((work / 'activation.json').read_text())
    if (record['recipe'] != recipe_identity() or record['build'] != sha(work / 'build.json') or
            record['artifacts'] != build_inventory(work)):
        raise ValueError('Local compilation provenance changed')
    relative = Path(record['packages'][flavor])
    package = work.parent / relative
    expected_parent = work / 'native/site' if flavor == 'native' else work.parent / 'env'
    if relative.is_absolute() or '..' in relative.parts or not package.resolve().is_relative_to(expected_parent.resolve()):
        raise ValueError('Package escapes owned installation')
    package = package.resolve()
    checked(package / 'libcoremlpython.so', build['outputs'][flavor]['binary'])
    original = work / 'stock' / ('coremltools-' + BASE) / 'coremltools/models/model.py'
    expected = original.read_text()
    if flavor == 'native':
        expected = apply_patch(expected, (RECIPE / 'python-model.patch').read_text())
    if (package / 'models/model.py').read_text() != expected:
        raise ValueError('Python wrapper integrity mismatch')
    if require_smoke:
        report = json.loads((work / (flavor + '-smoke.json')).read_text())
        if (report['status'] != 'PASS' or not report['gates'] or not all(report['gates'].values()) or
                report['binary_sha256'] != sha(package / 'libcoremlpython.so')):
            raise ValueError('Missing matching native smoke evidence')
    return package


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--work', type=Path, required=True)
    args = parser.parse_args()
    stage(args.work, Path(sysconfig.get_path('purelib')) / 'coremltools')
