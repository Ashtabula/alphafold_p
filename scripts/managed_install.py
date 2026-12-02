"""Clone-owned installation; stdlib-only, bootstrap Python 3.8+."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import uuid

OWNED = ('env','python','downloads','bridge','cache','tmp','logs','assets')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def save(path,value):
    tmp = path.with_suffix('.pending')
    tmp.write_text(json.dumps(value,indent=2)+'\n'); tmp.replace(path)


def host_key():
    key = platform.system()+'-'+platform.machine()
    if key not in ('Darwin-arm64','Linux-x86_64'):
        raise ValueError('Unsupported OS/architecture %s; supported: macOS arm64, Linux/WSL x86_64 CUDA' % key)
    return key


@contextlib.contextmanager
def installation_lock(root):
    # The source inode survives uninstall, avoiding the unlink/recreate race
    # of a lock inside the deleted directory. No process is killed.
    import fcntl
    with (root/'run.py').open('rb') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Installation or benchmark is active; retry after it exits')
        try:
            yield lock.fileno()
        finally:
            # Closing releases the flock after the last inherited child exits.
            # Explicit LOCK_UN would also unlock a still-running child.
            pass


def lock_fds(root,env):
    value = env.get('ALPHAFOLD_INSTALL_LOCK_FD')
    if value is None: return ()
    fd = int(value)
    expected = (root/'run.py').stat(); actual = os.fstat(fd)
    if (expected.st_dev,expected.st_ino) != (actual.st_dev,actual.st_ino):
        raise ValueError('Invalid inherited installation lock')
    return (fd,)


def ownership(root,create=False):
    root = root.resolve(); managed = root/'.alphafold'
    if managed.is_symlink():
        raise ValueError('Refusing symlink installation root')
    if not managed.exists():
        if not create:
            return None
        managed.mkdir()
        save(managed/'ownership.json',dict(version=1,project=str(root),install_id=uuid.uuid4().hex,owned=list(OWNED),state='preparing'))
    if (managed/'ownership.json').is_symlink():
        raise ValueError('Refusing symlink ownership manifest')
    record = json.loads((managed/'ownership.json').read_text())
    if record.get('version') != 1 or record.get('project') != str(root) or record.get('owned') != list(OWNED) or not isinstance(record.get('install_id'),str):
        raise ValueError('Invalid installation ownership; no paths removed')
    allowed = set(OWNED)|{'ownership.json','ownership.pending','installation.json','installation.pending'}
    if any(p.name not in allowed for p in managed.iterdir()):
        raise ValueError('Unowned entries in installation root; no paths removed')
    if any((managed/name).is_symlink() for name in allowed):
        raise ValueError('Symlink installation entry; no paths removed')
    return record


def isolated_env(managed):
    env = {k:v for k,v in os.environ.items() if not k.startswith(('PYTHON','PIP_','UV_','ALPHAFOLD_','LOOP_')) and k not in ('VIRTUAL_ENV','CONDA_PREFIX','LD_PRELOAD','DYLD_INSERT_LIBRARIES')}
    env.update(PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',PIP_CONFIG_FILE=os.devnull,PIP_DISABLE_PIP_VERSION_CHECK='1',MPLBACKEND='Agg')
    for key,name in [('TMPDIR','tmp'),('TMP','tmp'),('TEMP','tmp'),('PIP_CACHE_DIR','cache/pip'),('XDG_CACHE_HOME','cache'),('MPLCONFIGDIR','cache/matplotlib'),('CLANG_MODULE_CACHE_PATH','cache/clang'),('SWIFT_MODULECACHE_PATH','cache/swift')]:
        path = managed/name; path.mkdir(parents=True,exist_ok=True); env[key] = str(path)
    return env


def download(path,pin):
    if path.exists():
        if digest(path) != pin['sha256']:
            raise ValueError('Cached download hash mismatch: '+str(path))
        return
    partial = path.with_suffix('.partial')
    print('Downloading verified artifact:',pin['url'],flush=True)
    offset = partial.stat().st_size if partial.is_file() else 0
    headers = {'User-Agent':'alphafold-installer'}
    if offset: headers['Range'] = 'bytes=%s-' % offset
    request = urllib.request.Request(pin['url'],headers=headers)
    with urllib.request.urlopen(request,timeout=120) as response:
        resumed = response.status == 206
        if resumed and not response.headers.get('Content-Range','').startswith('bytes %s-' % offset):
            raise ValueError('Unexpected download range response')
        with partial.open('ab' if resumed else 'wb') as out:
            shutil.copyfileobj(response,out)
    if digest(partial) != pin['sha256']:
        raise ValueError('Downloaded artifact hash mismatch: '+str(partial))
    partial.replace(path)


def extract_python(archive,destination):
    import posixpath
    with tarfile.open(archive) as tar:
        entries = tar.getmembers(); total = 0; names = set()
        links = set(m.name.rstrip('/') for m in entries if m.issym())
        for m in entries:
            p = Path(m.name); total += m.size
            if p.is_absolute() or '..' in p.parts or not p.parts or p.parts[0] != 'python' or not (m.isfile() or m.isdir() or m.issym()) or total > 1024**3 or m.name in names or any(str(parent) in links for parent in p.parents):
                raise ValueError('Unsafe interpreter archive')
            names.add(m.name)
            if m.issym():
                target = posixpath.normpath(posixpath.join(str(p.parent),m.linkname))
                if m.linkname.startswith('/') or not target.startswith('python/'):
                    raise ValueError('Escaping interpreter symlink')
        destination.mkdir(exist_ok=False)
        for m in entries:
            if not m.issym() and not m.name.endswith('.pyc'): tar.extract(m,destination)
        for m in entries:
            if m.issym(): tar.extract(m,destination)


def select_python(root,key,force_managed=False):
    managed = root/'.alphafold'
    pin = json.loads((root/'scripts/interpreters.json').read_text())[key]
    desired = tuple(int(x) for x in pin['version'].split('.')[:2])
    if not force_managed and platform.python_implementation() == 'CPython' and sys.version_info[:2] == desired:
        return Path(sys.executable)
    archive = managed/'downloads/python.tar.gz'; download(archive,pin)
    destination = managed/'python'; python = destination/'python/bin/python3'
    if not python.is_file():
        if destination.exists():
            raise ValueError('Incomplete interpreter extraction; uninstall and retry')
        staging = managed/'tmp'; staging.mkdir(exist_ok=True)
        pending = staging/('python-'+uuid.uuid4().hex)
        extract_python(archive,pending)
        pending.replace(destination)
    verify_python(managed,pin)
    return python


def verify_python(managed,pin):
    archive = managed/'downloads/python.tar.gz'
    if digest(archive) != pin['sha256']:
        raise ValueError('Interpreter archive integrity changed')
    with tarfile.open(archive) as tar:
        for member in tar:
            path = managed/'python'/member.name
            # CPython/ensurepip may regenerate bytecode with installation paths.
            # Admit only pinned source and native bytes; never execute writable
            # cached bytecode in lieu of verifying its corresponding source.
            if member.isfile() and member.name.endswith('.pyc'): continue
            if member.issym():
                if not path.is_symlink() or os.readlink(path) != member.linkname:
                    raise ValueError('Interpreter symlink changed: '+str(path))
            elif member.isfile():
                if path.is_symlink(): raise ValueError('Interpreter file replaced with link')
                h = hashlib.sha256()
                stream = tar.extractfile(member)
                for block in iter(lambda:stream.read(1024*1024),b''): h.update(block)
                if digest(path) != h.hexdigest(): raise ValueError('Interpreter file changed: '+str(path))
            elif member.isdir() and (path.is_symlink() or not path.is_dir()):
                raise ValueError('Interpreter directory changed: '+str(path))
    for directory,dirs,files in os.walk(str(managed/'python'),followlinks=False):
        for name in files:
            if name.endswith('.pyc'): (Path(directory)/name).unlink()


def source_identity(root,key):
    paths = ['scripts/managed_install.py','scripts/interpreters.json','scripts/requirements-%s.lock' % key]
    if key.startswith('Darwin'):
        paths += ['scripts/local_bridge.py','scripts/local_bridge_activation.py','scripts/install_macos_bridge.py']
        paths += [str(p.relative_to(root)) for p in sorted((root/'scripts/bridge_recipe').iterdir()) if p.is_file()]
    return {p:digest(root/p) for p in paths}


def install_chemistry(managed):
    directory = managed/'assets'; directory.mkdir(exist_ok=True)
    pin = dict(url='https://raw.githubusercontent.com/sokrypton/alphafold/44a144b1590956e80e95badb7c29bf9df49659c1/alphafold/common/stereo_chemical_props.txt',
               sha256='24510899eeb49167cffedec8fa45363a4d08279c0c637a403b452f7d0ac09451')
    download(directory/'stereo_chemical_props.txt',pin)
    save(directory/'chemistry-provenance.json',pin)


def ensure(root,backend,force_managed=False,runner=None,lock_fd=None):
    root = root.resolve(); key = host_key(); managed = root/'.alphafold'
    owner = ownership(root,create=True); env = isolated_env(managed)
    if lock_fd is not None: env['ALPHAFOLD_INSTALL_LOCK_FD'] = str(lock_fd)
    logs = managed/'logs'; logs.mkdir(exist_ok=True); log = logs/('install-%s.json' % time.time_ns())
    record = dict(status='FAIL',gates={},commands=[],caller=sys.version,backend=backend,
                  storage_before={p:shutil.disk_usage(p)._asdict() for p in ('/',str(root))},
                  temporary_paths={k:env[k] for k in ('TMPDIR','PIP_CACHE_DIR','CLANG_MODULE_CACHE_PATH','SWIFT_MODULECACHE_PATH')})
    def run(label,argv):
        print(label,flush=True)
        out = logs/(label+'-%s.stdout' % time.time_ns()); err = out.with_suffix('.stderr')
        with out.open('wb') as o,err.open('wb') as e:
            code = subprocess.call(argv,cwd=str(root),env=env,stdout=o,stderr=e,pass_fds=lock_fds(root,env))
        record['commands'].append(dict(argv=[str(x) for x in argv],exit_code=code,stdout=str(out),stderr=str(err),streams_closed=True))
        if code: raise RuntimeError('%s exit %s; see %s' % (label,code,err))
    execute = runner or run
    try:
        identity = source_identity(root,key); python = managed/'env/bin/python'; installed = managed/'installation.json'
        if installed.is_file():
            state = json.loads(installed.read_text())
            if state.get('status') != 'PASS' or state.get('source') != identity:
                raise ValueError('Installation/source changed; uninstall then reinstall')
            if (managed/'python').exists():
                verify_python(managed,json.loads((root/'scripts/interpreters.json').read_text())[key])
            execute('reuse-smoke',[str(python),'-I','-B',str(root/'scripts/installation_smoke.py'),'--managed',str(managed)])
            record.update(status='PASS',gates=dict(valid_install_reused=True))
            print('Reusing verified local installation; no download or rebuild',flush=True)
            return python
        (managed/'downloads').mkdir(exist_ok=True); base = select_python(root,key,force_managed)
        if not python.is_file():
            execute('venv',[str(base),'-I','-B','-m','venv','--without-pip',str(managed/'env')])
        # ensurepip internally launches Python again. With -I it drops the
        # bytecode environment flag in that child. A scrubbed environment plus
        # -s disables user sites while propagating PYTHONDONTWRITEBYTECODE.
        execute('ensurepip',[str(python),'-s','-B','-m','ensurepip','--upgrade','--default-pip'])
        execute('dependencies',[str(python),'-I','-B','-m','pip','install','--only-binary=:all:','--index-url','https://pypi.org/simple','--require-hashes','-r',str(root/('scripts/requirements-%s.lock' % key)),'--report',str(logs/'pip-install.json')])
        execute('pip-check',[str(python),'-I','-B','-m','pip','check'])
        install_chemistry(managed)
        execute('dependency-imports',[str(python),'-I','-B',str(root/'scripts/installation_smoke.py'),'--managed',str(managed),'--dependencies-only'])
        if key.startswith('Darwin'):
            execute('bridge-install',[str(python),'-I','-B',str(root/'scripts/install_macos_bridge.py'),'--work',str(managed/'bridge')])
        execute('imports',[str(python),'-I','-B',str(root/'scripts/installation_smoke.py'),'--managed',str(managed)])
        record.update(status='PASS',gates=dict(isolated_environment=True,hash_locked_dependencies=True,pip_check=True,backend_imports=True))
        save(installed,dict(status='PASS',source=identity,install_id=owner['install_id'],key=key))
        print('Installation ready:',python,flush=True); return python
    except Exception as exc:
        record['error'] = repr(exc); raise
    finally:
        record['storage_after'] = {p:shutil.disk_usage(p)._asdict() for p in ('/',str(root))}; save(log,record)


def uninstall(root,dry_run=False,purge_results=False):
    root = root.resolve(); managed = root/'.alphafold'; owner = ownership(root); results = []
    result_root = root/'benchmark_results'
    if not result_root.is_symlink() and result_root.is_dir():
        for path in result_root.iterdir():
            marker = path/'.alphafold-result.json'
            if path.is_dir() and not path.is_symlink() and marker.is_file() and not marker.is_symlink():
                data = json.loads(marker.read_text())
                if data.get('project') == str(root) and data.get('kind') == 'alphafold-results': results.append(path)
    planned = ([managed] if owner else [])+(results if purge_results else [])
    # Earlier runs placed native model caches and temp directories alongside
    # retained reports. They are software scratch, not benchmark evidence.
    # Only marked clone-owned result directories with a matching job are eligible.
    if not purge_results:
        for result in results:
            for target in result.iterdir():
                jobpath = target/'job.json'
                if target.is_symlink() or not target.is_dir() or not jobpath.is_file() or jobpath.is_symlink(): continue
                job = json.loads(jobpath.read_text())
                if job.get('out') != str(target): continue
                for name in ('coreml_cache','tmp','cache','matplotlib','scratch'):
                    path = target/name
                    if path.is_symlink(): raise ValueError('Refusing symlink result scratch')
                    if path.is_dir(): planned.append(path)
    for path in planned:
        size = sum(p.lstat().st_size for p in path.rglob('*') if not p.is_symlink() and p.is_file())
        print('%s %s (%s bytes)' % ('Would remove' if dry_run else 'Removing',path,size))
    print('Preserved: source, external assets, unowned results%s. OS-managed Core ML caches are outside installer ownership.' % ('' if purge_results else ', owned benchmark results'))
    if not dry_run:
        if not shutil.rmtree.avoids_symlink_attacks: raise RuntimeError('Platform lacks symlink-safe directory removal')
        for path in planned: shutil.rmtree(path)
    return planned
