"""Reproducible Core ML 9 bridge recipe (stdlib; Python 3.8+ frontend).

Run prepare with the selected environment's Python, then configure/build each
source with CMake, then seal. No historical installation is an input.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import struct
import sys
import sysconfig
import tarfile
import time
import urllib.request

BASE = '428d4b2658dfc44194f27f4f36870751be402ff7'
FIX = 'a207b1a3452eafe02f2d870f486287834af2c82d'
ARCHIVE_SHA = '575888d3f2de2ff4da73b6e229f28b943642503f973888362e5d59870983e5d2'
FIX_SHA = '10a9a6147d1667a285db573cb9455cfb53058107659a5ae884bbcaebac18981a'
PINS = {
    'NativeMainStack.inc': 'e93fd127176613daa9c04d5f8fb5a5edb599b4ed7b910e9b76b20dd78e3e25ce',
    'bridge.patch': '18dc5f8d3ce0c023c72089a1acea65f0cbefb9ea0518f36eab3dd5eb8748b1ac',
    'stock.patch': '084b8279319505a9f5d4a12a4701b7d39936aed4cd66ba26cc6da65d8d239d46',
    'python-model.patch': '12256cfef745b03eda06662c6e2411f2d49afec6aecd127ed211513c96bb7e12',
}
RECIPE = Path(__file__).resolve().parent / 'bridge_recipe'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def checked(path, digest):
    if not Path(path).is_file() or sha(path) != digest:
        raise ValueError('Integrity mismatch: ' + str(path))
    return Path(path)


def write_json(path, data):
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(data, indent=2) + '\n')
    pending.replace(path)


def recipe_identity():
    for name, digest in PINS.items():
        checked(RECIPE / name, digest)
    return dict(archive=ARCHIVE_SHA, upstream_repair=FIX_SHA,
                patches=PINS, implementation=sha(__file__))


def apply_patch(original, patch):
    """Strict unified single-file patch, with no fuzzy matching or shell tools."""
    source = original.splitlines(True)
    lines = patch.splitlines(True)
    out, cursor, index = [], 0, 2
    while index < len(lines):
        header = re.fullmatch(r'@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@.*\n', lines[index])
        if not header:
            raise ValueError('Invalid patch hunk')
        start = int(header[1]) - 1
        if start < cursor:
            raise ValueError('Overlapping patch')
        out.extend(source[cursor:start]); cursor = start; index += 1
        old_count = new_count = 0
        while index < len(lines) and not lines[index].startswith('@@ '):
            line = lines[index]; index += 1
            if line[:1] in (' ', '-'):
                if cursor >= len(source) or source[cursor] != line[1:]:
                    raise ValueError('Patch context mismatch')
                cursor += 1; old_count += 1
            if line[:1] in (' ', '+'):
                out.append(line[1:]); new_count += 1
            elif line[:1] != '-':
                raise ValueError('Invalid patch operation')
        if old_count != int(header[2] or 1) or new_count != int(header[4] or 1):
            raise ValueError('Patch count mismatch')
    return ''.join(out + source[cursor:])


def patch_tree(source, name):
    text = (RECIPE / name).read_text()
    for block in text.split('--- ')[1:]:
        block = '--- ' + block
        target = block.splitlines()[0][4:]
        target = target.split('/', 1)[1]
        # stock patch uses the short historical filename.
        if '/' not in target:
            target = 'coremlpython/' + target
        path = source / target
        if '..' in Path(target).parts or not path.is_file():
            raise ValueError('Invalid patch target')
        path.write_text(apply_patch(path.read_text(), block))


def acquire(path, url, digest, fixture=None):
    if path.exists():
        return checked(path, digest)
    pending = path.with_suffix('.partial')
    if fixture:
        shutil.copyfile(checked(fixture, digest), pending)
    else:
        request = urllib.request.Request(url, headers={'User-Agent': 'alphafold-local-bridge'})
        with urllib.request.urlopen(request, timeout=120) as response, pending.open('wb') as output:
            shutil.copyfileobj(response, output)
    checked(pending, digest).replace(path)
    return path


def extract(archive, destination):
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        total = 0
        for member in members:
            parts = Path(member.name).parts
            total += member.size
            if (Path(member.name).is_absolute() or '..' in parts or
                    not parts or parts[0] != 'coremltools-' + BASE or
                    not (member.isfile() or member.isdir()) or total > 1024 ** 3):
                raise ValueError('Unsafe or oversized Apple archive member')
        tar.extractall(destination, members=members)


def tree_hashes(source):
    return {str(p.relative_to(source)): sha(p) for p in sorted(source.rglob('*')) if p.is_file()}


def portable_cmake(source):
    path = source / 'CMakeLists.txt'
    path.write_text(cmake_text(path.read_text()))


def cmake_text(text):
    start = text.index('  execute_process(', text.index('if (APPLE AND'))
    end = text.index('  include_directories(', start)
    text = text[:start] + '  if(NOT IS_DIRECTORY "${NUMPY_INCLUDE}")\n    message(FATAL_ERROR "NUMPY_INCLUDE required")\n  endif()\n' + text[end:]
    start, end = text.index('# Build kmeans-1d'), text.index('set(PYTHON_TAG')
    text = text[:start] + text[end:]
    # Upstream raw LINK_FLAGS split the export-list filename at spaces.
    old = 'set_property(TARGET coremlpython APPEND_STRING PROPERTY LINK_FLAGS " -Wl,-exported_symbols_list,${osx_export_file} ")'
    if text.count(old) != 1:
        raise ValueError('Unexpected upstream export-list flags')
    return text.replace(old, 'target_link_options(coremlpython PRIVATE "-Wl,-exported_symbols_list,${osx_export_file}")')


def expected_sources(archive, flavor):
    """Derive trusted file identities from pinned bytes, never a writable gate."""
    checked(archive, ARCHIVE_SHA)
    result, changed = {}, {}
    patch = (RECIPE / ('stock.patch' if flavor == 'stock' else 'bridge.patch')).read_text()
    for block in patch.split('--- ')[1:]:
        name = block.splitlines()[0].split('/', 1)[1]
        if '/' not in name:
            name = 'coremlpython/' + name
        changed[name] = '--- ' + block
    with tarfile.open(archive) as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = member.name.split('/', 1)[1]
            data = tar.extractfile(member).read()
            if name in changed:
                data = apply_patch(data.decode(), changed[name]).encode()
            elif name == 'CMakeLists.txt':
                data = cmake_text(data.decode()).encode()
            result[name] = hashlib.sha256(data).hexdigest()
    if flavor == 'native':
        result['coremlpython/NativeMainStack.inc'] = PINS['NativeMainStack.inc']
    return result


def prepare(work, archive_fixture=None, fix_fixture=None):
    identity = recipe_identity()
    if platform.system() != 'Darwin' or platform.machine() != 'arm64' or sys.version_info[:2] != (3, 12):
        raise ValueError('Bridge requires macOS arm64 CPython 3.12')
    if sys.prefix == sys.base_prefix:
        raise ValueError('Selected Python must be an isolated environment')
    import numpy
    import importlib.metadata
    if numpy.__version__ != '1.26.4' or importlib.metadata.version('coremltools') != '9.0':
        raise ValueError('Bridge requires numpy 1.26.4 and coremltools 9.0')
    work.mkdir(parents=True, exist_ok=True)
    if (work / 'source-gate.json').exists():
        try:
            return verify_sources(work)
        except ValueError as error:
            # A failed, owned preparation can be rebuilt from authenticated
            # inputs; never repair an already sealed or activated bridge.
            if (work / 'build.json').exists() or (work / 'activation.json').exists():
                raise
            owner_path = work / 'ownership.json'
            if owner_path.is_symlink() or not owner_path.is_file():
                raise
            owner = json.loads(owner_path.read_text())
            if (owner.get('version') != 1 or owner.get('component') != 'coreml-bridge' or
                    owner.get('root') != str(work.resolve()) or
                    owner.get('project') != str(Path(__file__).resolve().parents[1])):
                raise
            checked(work / 'downloads/coremltools.tar.gz', ARCHIVE_SHA)
            checked(work / 'downloads/CoreMLPythonArray.mm', FIX_SHA)
            print('Rebuilding incomplete bridge sources: ' + str(error), file=sys.stderr, flush=True)
            (work / 'source-gate.json').rename(work / ('source-gate-interrupted-' + str(time.time_ns()) + '.json'))
    # Ownership exists before any download/build so partial installs remain tracked.
    write_json(work / 'ownership.json', dict(version=1, component='coreml-bridge',
        root=str(work.resolve()), project=str(Path(__file__).resolve().parents[1]),
        owned=['downloads', 'stock', 'native', 'source-gate.json', 'build.json', 'ownership.json']))
    downloads = work / 'downloads'; downloads.mkdir(exist_ok=True)
    archive = acquire(downloads / 'coremltools.tar.gz',
        'https://codeload.github.com/apple/coremltools/tar.gz/' + BASE, ARCHIVE_SHA, archive_fixture)
    repair = acquire(downloads / 'CoreMLPythonArray.mm',
        'https://raw.githubusercontent.com/apple/coremltools/' + FIX + '/coremlpython/CoreMLPythonArray.mm', FIX_SHA, fix_fixture)
    report = dict(status='FAIL', gates={}, recipe=identity, sources={},
        python=dict(executable=sys.executable, include=sysconfig.get_path('include'),
                    numpy_include=numpy.get_include(), abi=sysconfig.get_config_var('SOABI')))
    upstream = repair.read_text()
    method = upstream[upstream.index('- (void)dealloc {'):upstream.rindex('@end')]
    for flavor in ('stock', 'native'):
        folder = work / flavor
        if folder.exists():
            # Preserve incomplete extraction/builds for diagnosis. Downloads
            # survive and are rechecked rather than fetched again.
            folder.rename(work / (flavor + '-interrupted-' + str(time.time_ns())))
        folder.mkdir()
        extract(archive, folder)
        source = folder / ('coremltools-' + BASE)
        patch_tree(source, 'stock.patch' if flavor == 'stock' else 'bridge.patch')
        if method not in (source / 'coremlpython/CoreMLPythonArray.mm').read_text():
            raise ValueError('Patch differs from pinned upstream ownership repair')
        if flavor == 'native':
            shutil.copyfile(RECIPE / 'NativeMainStack.inc', source / 'coremlpython/NativeMainStack.inc')
        portable_cmake(source)
        report['sources'][flavor] = tree_hashes(source)
    report['gates'] = dict(pinned_inputs=True, isolated_python=True,
        headers_present=Path(report['python']['include']).is_dir() and Path(numpy.get_include()).is_dir())
    report['status'] = 'PASS' if all(report['gates'].values()) else 'FAIL'
    write_json(work / 'source-gate.json', report)
    return verify_sources(work)


def macho_arm64(path):
    with Path(path).open('rb') as f:
        header = f.read(8)
    return len(header) == 8 and struct.unpack('<II', header) == (0xfeedfacf, 0x100000c)


def describe_hash_diff(expected, actual):
    missing = sorted(expected.keys() - actual.keys())
    extra = sorted(actual.keys() - expected.keys())
    changed = sorted(name for name in expected.keys() & actual.keys() if expected[name] != actual[name])
    return 'missing=%d %r; extra=%d %r; changed=%d %r' % (
        len(missing), missing[:20], len(extra), extra[:20], len(changed),
        [(name, expected[name], actual[name]) for name in changed[:20]])


def verify_sources(work, refresh=False):
    gate = json.loads((work / 'source-gate.json').read_text())
    identity = recipe_identity()
    if gate['status'] != 'PASS' or not all(gate['gates'].values()) or (not refresh and gate['recipe'] != identity):
        raise ValueError('Invalid source provenance')
    # Reconstruct from pinned archive and patch inputs independently of receipts.
    checked(work / 'downloads/coremltools.tar.gz', ARCHIVE_SHA)
    checked(work / 'downloads/CoreMLPythonArray.mm', FIX_SHA)
    for flavor in ('stock', 'native'):
        hashes = expected_sources(work / 'downloads/coremltools.tar.gz', flavor)
        actual = tree_hashes(work / flavor / ('coremltools-' + BASE))
        # CMake's upstream POST_BUILD writes this one generated file to source.
        actual.pop('coremltools/libcoremlpython.so', None)
        if actual != hashes:
            raise ValueError('Build source changed (%s, extracted tree): %s' % (flavor, describe_hash_diff(hashes, actual)))
        if not refresh and gate['sources'][flavor] != hashes:
            raise ValueError('Build source changed (%s, source receipt): %s' % (flavor, describe_hash_diff(hashes, gate['sources'][flavor])))
        if refresh:
            gate['sources'][flavor] = hashes
    if refresh:
        gate['recipe'] = identity
        write_json(work / 'source-gate.json', gate)
    return gate


def seal(work):
    gate = verify_sources(work)
    records = {}
    for flavor in ('stock', 'native'):
        binary = work / flavor / 'build/libcoremlpython.dylib'
        if not macho_arm64(binary):
            raise ValueError('Expected arm64 Mach-O bridge')
        cache = work / flavor / 'build/CMakeCache.txt'
        tools = {}
        cache_text = cache.read_text()
        for key in ('CMAKE_CXX_COMPILER','CMAKE_MAKE_PROGRAM','CMAKE_COMMAND'):
            match = re.search(r'^'+key+r':[^=]+=(.+)$',cache_text,re.M)
            if not match or not Path(match[1]).is_file():
                raise ValueError('Missing actual build toolchain input: '+key)
            tools[key] = dict(path=str(Path(match[1]).resolve()),sha256=sha(Path(match[1])))
        sdk = re.search(r'^CMAKE_OSX_SYSROOT:[^=]+=(.+)$',cache_text,re.M)
        records[flavor] = dict(binary=sha(binary), cmake_cache=sha(cache),
            toolchain=tools, sdk=sdk[1] if sdk else None)
    # This records completed artifacts; smoke-gate is separately required for activation.
    write_json(work / 'build.json', dict(version=1, recipe=recipe_identity(),
        source_gate=sha(work / 'source-gate.json'), abi=gate['python']['abi'], outputs=records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'verify', 'refresh', 'repair-cmake', 'seal'))
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--archive-fixture', type=Path)
    parser.add_argument('--fix-fixture', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.work, args.archive_fixture, args.fix_fixture)
    elif args.action in ('verify', 'refresh'):
        verify_sources(args.work, refresh=args.action == 'refresh')
    elif args.action == 'repair-cmake':
        # Bounded source-only portability repair from authenticated original bytes.
        archive = checked(args.work / 'downloads/coremltools.tar.gz', ARCHIVE_SHA)
        with tarfile.open(archive) as tar:
            original = tar.extractfile('coremltools-' + BASE + '/CMakeLists.txt').read().decode()
        for flavor in ('stock', 'native'):
            (args.work / flavor / ('coremltools-' + BASE) / 'CMakeLists.txt').write_text(cmake_text(original))
        verify_sources(args.work, refresh=True)
    else:
        seal(args.work)


if __name__ == '__main__':
    main()
