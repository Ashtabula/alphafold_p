"""Install the reproducible bridge component using an already selected env.

This component requires CPython 3.12 arm64 with the bridge wheel lock installed.
The top-level bootstrap will select/provision that environment separately.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import local_bridge as recipe


def build_commands(work, cmake):
    work = Path(work).resolve()
    gate = recipe.verify_sources(work)
    python = gate['python']
    for flavor in ('stock','native'):
        source = work / flavor / ('coremltools-' + recipe.BASE)
        output = work / flavor / 'build'
        yield flavor+'-configure', [str(cmake), '-S', str(source), '-B', str(output),
            '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_POLICY_VERSION_MINIMUM=3.5',
            '-DPYTHON_EXECUTABLE='+python['executable'], '-DPYTHON_INCLUDE_DIR='+python['include'],
            '-DNUMPY_INCLUDE='+python['numpy_include'], '-DCMAKE_OSX_ARCHITECTURES=arm64']
        yield flavor+'-compile', [str(cmake), '--build', str(output), '--target', 'coremlpython', '-j', '4']


def install(work, cmake, command_runner=None):
    """Optional runner routes each native command through host-specific controls."""
    work = Path(work).resolve()
    from scripts.local_bridge_activation import verify_install
    from scripts.managed_install import lock_fds
    if (work/'activation.json').exists():
        verify_install(work,'stock',require_smoke=False); verify_install(work,'native',require_smoke=False)
        try:
            verify_install(work,'stock'); verify_install(work,'native')
            return
        except (FileNotFoundError, ValueError, KeyError):
            pass  # Valid artifacts with incomplete smoke must run smoke again.
    if not (work/'source-gate.json').exists():
        recipe.prepare(work)
    env = os.environ.copy()
    env.pop('PYTHONPATH', None); env.pop('PYTHONHOME', None)
    for key, name in [('TMPDIR','tmp'),('TMP','tmp'),('TEMP','tmp'),
                      ('CLANG_MODULE_CACHE_PATH','cache/clang'),('SWIFT_MODULECACHE_PATH','cache/swift'),
                      ('XDG_CACHE_HOME','cache')]:
        directory = work.parent / name; directory.mkdir(parents=True, exist_ok=True)
        env[key] = str(directory)
    logs = work / ('build-logs-' + str(__import__('time').time_ns())); logs.mkdir()
    results = []
    def run(label, argv):
        stdout, stderr = logs/(label+'.stdout'), logs/(label+'.stderr')
        with stdout.open('wb') as out, stderr.open('wb') as err:
            code = subprocess.call(argv, env=env, stdout=out, stderr=err,
                                   pass_fds=lock_fds(Path(__file__).resolve().parents[1],env))
        results.append(dict(argv=argv, exit_code=code, stdout=str(stdout), stderr=str(stderr)))
        if code:
            raise RuntimeError('%s exit %s; see %s' % (label,code,stderr))
    try:
        if not (work/'activation.json').exists():
            for label, argv in build_commands(work, cmake):
                (command_runner or run)(label, argv)
            recipe.seal(work)
            from scripts.local_bridge_activation import stage
            import sysconfig
            stage(work, Path(sysconfig.get_path('purelib'))/'coremltools')
        for flavor in ('stock','native'):
            (command_runner or run)(flavor+'-smoke', [sys.executable, '-I', '-B',
                str(Path(__file__).with_name('bridge_native_smoke.py')),
                '--work',str(work),'--flavor',flavor])
        verify_install(work,'stock'); verify_install(work,'native')
    finally:
        recipe.write_json(logs/'commands.json', results)


if __name__ == '__main__':
    import importlib.util
    spec = importlib.util.find_spec('cmake')
    local_cmake = Path(spec.origin).parent/'data/bin/cmake' if spec else None
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=Path(__file__).resolve().parents[1]/'.alphafold/bridge')
    parser.add_argument('--cmake', default=str(local_cmake) if local_cmake and local_cmake.is_file() else None)
    args = parser.parse_args()
    if not args.cmake:
        parser.error('Pinned project CMake wheel missing; install the platform dependency lock. Apple SDK/compiler is an external prerequisite.')
    # Injectable command executor for embedding/auditing; normal users require
    # no adapter. All preparation, build, activation and smoke logic is shared.
    install(args.work,args.cmake,command_runner=globals().get('INSTALL_COMMAND_RUNNER'))
