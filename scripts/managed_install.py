"""Project-owned bootstrap and uninstall; launcher requires only CPython 3.8+.

No global package install, shell modification, or system Python replacement.
"""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MANAGED = ROOT / '.alphafold'
OWNER = 'alphafold-managed-install-v1'
UV_VERSION = '0.8.22'
UV_WHEELS = {
    ('darwin', 'arm64'): ('macosx_11_0_arm64', '6706b782ad75662df794e186d16b9ffa4946d57c88f21d0eadfd43425794d1b0'),
    ('linux', 'x86_64'): ('manylinux_2_17_x86_64.manylinux2014_x86_64', '8efec4ef5acddc35f0867998c44e0b15fc4dace1e4c26d01443871a2fbb04bf6'),
    ('linux', 'aarch64'): ('manylinux_2_17_aarch64.manylinux2014_aarch64.musllinux_1_1_aarch64', 'd6a33bd5309f8fb77d9fc249bb17f77a23426e6153e43b03ca1cd6640f0a423d'),
}
PARAMS_URL = 'https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar'
PARAMS_SHA = '36d4b0220f3c735f3296d301152b738c9776d16981d054845a68a1370b26cfe3'
STEREO_SHA = '24510899eeb49167cffedec8fa45363a4d08279c0c637a403b452f7d0ac09451'
STEREO_URLS = (
    'https://git.scicore.unibas.ch/schwede/openstructure/-/raw/7102c63615b64735c4941278d92b554ec94415f8/modules/mol/alg/src/stereo_chemical_props.txt',
    'https://raw.githubusercontent.com/sokrypton/alphafold/main/alphafold/common/stereo_chemical_props.txt',
)
LOCK_FD = None


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024**2), b''): h.update(block)
    return h.hexdigest()


def save(path, obj):
    path = Path(path); tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True)+'\n'); tmp.replace(path)


def owner_record(root):
    return {'owner': OWNER, 'checkout': str(Path(root).resolve())}


def managed_root(root=ROOT, create=False):
    root = Path(root).resolve(); path = root/'.alphafold'
    if path.is_symlink(): raise ValueError('Refusing a symlinked .alphafold installation')
    if path.exists():
        marker = path/'owner.json'
        if not path.is_dir() or not marker.is_file() or marker.is_symlink() or json.loads(marker.read_text()) != owner_record(root): raise ValueError('Refusing an unowned or moved .alphafold directory; inspect it manually')
    elif create:
        path.mkdir(mode=0o700); save(path/'owner.json', owner_record(root))
    return path


@contextlib.contextmanager
def operation_lock(root=ROOT):
    """Lock the checkout directory itself, leaving no lock file to uninstall."""
    global LOCK_FD
    previous = LOCK_FD; fd = os.open(str(Path(root).resolve()), os.O_RDONLY)
    try:
        try: fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError('Another install, benchmark or uninstall is active in this checkout')
        LOCK_FD = fd
        yield
    finally:
        LOCK_FD = previous; os.close(fd)


def inherited_lock():
    return () if LOCK_FD is None else (LOCK_FD,)


def platform_key():
    osname, machine = sys.platform, platform.machine().lower()
    if osname == 'darwin' and machine == 'x86_64':
        try:
            if subprocess.check_output(['/usr/sbin/sysctl','-n','hw.optional.arm64'], text=True).strip() == '1': machine = 'arm64'
        except (OSError, subprocess.SubprocessError): pass
    if (osname, machine) not in UV_WHEELS: raise RuntimeError('Supported hosts: Apple Silicon macOS, Linux/WSL2 x86_64 or aarch64 with NVIDIA CUDA; no native Windows')
    return osname, machine


def subprocess_env(managed, scratch=None):
    managed = Path(managed); scratch = Path(scratch or managed/'scratch'); scratch.mkdir(parents=True, exist_ok=True)
    env = {k:v for k,v in os.environ.items() if not k.startswith(('LOOP_','UV_','PIP_')) and k not in ('PYTHONPATH','PYTHONHOME','VIRTUAL_ENV','CONDA_PREFIX','LD_PRELOAD','DYLD_INSERT_LIBRARIES','ALPHAFOLD_DIRECT_CONFIG','ALPHAFOLD_BRIDGE_BUILD_ROOT')}
    dirs = {'HOME':managed/'home', 'XDG_CACHE_HOME':managed/'cache', 'XDG_DATA_HOME':managed/'data', 'XDG_CONFIG_HOME':managed/'config', 'XDG_STATE_HOME':managed/'state', 'UV_CACHE_DIR':managed/'uv-cache', 'UV_PYTHON_INSTALL_DIR':managed/'python', 'UV_PYTHON_BIN_DIR':managed/'bin', 'UV_TOOL_DIR':managed/'tools', 'UV_TOOL_BIN_DIR':managed/'bin', 'PIP_CACHE_DIR':managed/'pip-cache', 'PYTHONPYCACHEPREFIX':managed/'pycache', 'TMPDIR':scratch/'tmp', 'TMP':scratch/'tmp', 'TEMP':scratch/'tmp', 'MPLCONFIGDIR':scratch/'matplotlib', 'CLANG_MODULE_CACHE_PATH':scratch/'clang-cache', 'SWIFT_MODULECACHE_PATH':scratch/'swift-cache'}
    for key, path in dirs.items(): path.mkdir(parents=True, exist_ok=True); env[key] = str(path)
    env.update(UV_NO_CONFIG='1', UV_NO_MODIFY_PATH='1', PIP_CONFIG_FILE=os.devnull, PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg', JAX_ENABLE_COMPILATION_CACHE='false', GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL=os.devnull)
    return env


def run(args, env, cwd=ROOT, capture=False):
    print('+', ' '.join(str(a) for a in args), flush=True)
    result = subprocess.run([str(a) for a in args], cwd=cwd, env=env, check=True, text=True, stdout=subprocess.PIPE if capture else None, pass_fds=inherited_lock())
    return result.stdout if capture else result


def download(url, target, expected):
    target = Path(target); target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        if digest(target) != expected: raise ValueError('Existing download hash mismatch: '+str(target))
        return target
    partial = target.with_suffix(target.suffix+'.partial'); h = hashlib.sha256(); size = 0; next_log = 128*1024**2
    print('Downloading', url, flush=True)
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent':'AlphaFold-managed-install/1'}), timeout=120) as src, partial.open('wb') as out:
        for block in iter(lambda: src.read(8*1024**2), b''):
            out.write(block); h.update(block); size += len(block)
            if size >= next_log: print('Downloaded %.1f MiB' % (size/1024**2), flush=True); next_log += 128*1024**2
    if h.hexdigest() != expected: raise ValueError('Download SHA256 mismatch: '+url)
    partial.replace(target); return target


def uv_binary(managed, key, env, offline=False):
    tag, expected = UV_WHEELS[key]; name = 'uv-'+UV_VERSION+'-py3-none-'+tag+'.whl'; binary = managed/'bin/uv'; receipt = managed/'uv.json'
    if binary.is_file() and receipt.is_file():
        obj = json.loads(receipt.read_text())
        if obj.get('wheel_sha256') != expected or obj.get('binary_sha256') != digest(binary): raise ValueError('Managed uv integrity mismatch')
        return binary
    if offline: raise FileNotFoundError('Managed uv unavailable in offline mode')
    with urllib.request.urlopen('https://pypi.org/pypi/uv/'+UV_VERSION+'/json', timeout=60) as src: data = json.load(src)
    wheel = next((item for item in data['urls'] if item['filename'] == name), None)
    if not wheel or wheel['digests']['sha256'] != expected: raise ValueError('Pinned uv wheel identity mismatch')
    archive = download(wheel['url'], managed/'downloads'/name, expected)
    with zipfile.ZipFile(archive) as z:
        paths = [p for p in z.namelist() if p.endswith('.data/scripts/uv')]
        if len(paths) != 1: raise ValueError('Expected one uv executable in wheel')
        with z.open(paths[0]) as src, binary.open('wb') as dst: shutil.copyfileobj(src, dst)
    binary.chmod(0o755); run([binary,'--version'],env); save(receipt, {'wheel_sha256':expected,'binary_sha256':digest(binary),'version':UV_VERSION}); return binary


def install_recipe(key):
    paths = ['requirements-managed-macos.txt','scripts/managed_bridge.py','scripts/native_main_stack.inc'] if key[0]=='darwin' else ['requirements-managed-cuda.txt']
    return {p:digest(ROOT/p) for p in paths}


def ensure_environment(managed, offline=False):
    key = platform_key(); mac = key[0]=='darwin'; minor = '3.12' if mac else '3.11'; env = subprocess_env(managed); build = managed/'install'; venv = build/'cleanroom/venv'; python = venv/'bin/python'; marker = build/'installation.json'; recipe = install_recipe(key)
    if marker.is_file():
        obj = json.loads(marker.read_text())
        if obj.get('recipe') != recipe or obj.get('platform') != list(key) or obj.get('python_minor') != minor or not python.is_file(): raise RuntimeError('Managed installation recipe changed; run.py uninstall then install again')
        if mac:
            from scripts.managed_bridge import verify_managed_native
            verify_managed_native(build)
        print('Reusing managed Python', python, flush=True); return build,python
    if offline: raise FileNotFoundError('No completed managed environment; cannot install in offline mode')
    if mac:
        run(['/usr/bin/xcrun','--find','clang'],env)
    uv = uv_binary(managed,key,env); venv.parent.mkdir(parents=True, exist_ok=True)
    if not python.is_file(): run([uv,'venv','--managed-python','--python',minor,venv],env)
    version = run([python,'-c','import sys,platform; print(str(sys.version_info.major)+"."+str(sys.version_info.minor)); print(platform.machine())'],env,capture=True).splitlines()
    if version != [minor,key[1]]: raise RuntimeError('Managed interpreter version/architecture mismatch: '+repr(version))
    req = ROOT/('requirements-managed-macos.txt' if mac else 'requirements-managed-cuda.txt')
    run([uv,'pip','install','--python',python,'--index-url','https://pypi.org/simple','--link-mode','copy','-r',req],env)
    run([uv,'pip','check','--python',python],env); freeze = run([uv,'pip','freeze','--python',python],env,capture=True); (build/'requirements-installed.txt').write_text(freeze)
    if mac: run([python,ROOT/'scripts/managed_bridge.py','build',build],env)
    smoke = 'import sys, numpy, jax, jaxlib, haiku, tensorflow, openmm, pdbfixer; from alphafold.model import model; print(sys.version, jax.__version__, tensorflow.__version__)'
    # CPU import probe verifies Python dependencies, not CUDA/ANE availability.
    run([python,'-B','-c',smoke],dict(env,JAX_PLATFORMS='cpu'))
    save(marker, {'status':'INSTALLED','platform':list(key),'python_minor':minor,'recipe':recipe,'python':str(python),'freeze_sha256':digest(build/'requirements-installed.txt')}); return build,python


def stage_stereo(managed, builds, offline=False):
    target = ROOT/'alphafold/common/stereo_chemical_props.txt'
    if target.is_file(): return target  # Existing owner data are never modified.
    if target.is_symlink(): raise ValueError('Existing stereo properties link is broken; inspect it manually')
    local = managed/'assets/stereo_chemical_props.txt'; local.parent.mkdir(parents=True,exist_ok=True)
    if not local.is_file():
        for build in builds:
            for p in (build/'stereo_chemical_props.txt',build/'gfp_inputs/stereo_chemical_props.txt'):
                if p.is_file() and digest(p)==STEREO_SHA: shutil.copyfile(p,local); break
            if local.is_file(): break
    if not local.is_file():
        if offline: raise FileNotFoundError('Missing stereo properties in offline mode')
        errors=[]
        for url in STEREO_URLS:
            try: download(url,local,STEREO_SHA); break
            except Exception as exc: errors.append(repr(exc)); print(exc,flush=True)
        if not local.is_file(): raise RuntimeError('Stereo chemistry data unavailable: '+'; '.join(errors))
    if digest(local)!=STEREO_SHA: raise ValueError('Stereo chemistry reference hash mismatch')
    target.symlink_to(local); return target


def mark_results(path, root=ROOT):
    save(Path(path)/'.alphafold-generated.json',owner_record(root))


def uninstall(root=ROOT, purge_results=False):
    root = Path(root).resolve(); managed = managed_root(root); stereo = root/'alphafold/common/stereo_chemical_props.txt'
    if managed.exists() and stereo.is_symlink() and stereo.resolve() == managed/'assets/stereo_chemical_props.txt': stereo.unlink(); print('Removed managed chemistry link', flush=True)
    if managed.exists(): shutil.rmtree(managed); print('Removed',managed,flush=True)
    else: print('No managed environment installed',flush=True)
    if purge_results:
        results = root/'benchmark_results'
        if results.is_symlink(): raise ValueError('Refusing symlinked results directory')
        if results.is_dir():
            for path in results.iterdir():
                marker = path/'.alphafold-generated.json'
                if not path.is_symlink() and path.is_dir() and marker.is_file() and not marker.is_symlink():
                    try: owned=json.loads(marker.read_text())==owner_record(root)
                    except (OSError,ValueError): owned=False
                    if owned: shutil.rmtree(path); print('Removed result',path,flush=True)
            if not any(results.iterdir()): results.rmdir()
    else: print('Preserved benchmark_results and external assets; use uninstall --purge-results for this installer\'s generated runs',flush=True)
    return 0
