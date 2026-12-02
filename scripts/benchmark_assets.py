"""Fixed biological inputs; reuse verified local assets before fetching new public MSAs."""
import hashlib
import html
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tarfile
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
GFP = ('MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLV'
       'TTFSYGVQCFSRYPDHMKQHDFFKSAMPEGYVQERTIFFKDDGNYKTRAEVKFEGDTLV'
       'NRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLAD'
       'HYQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITHGMDELYK')
TARGETS = {
    'gfp': ('GFP', 238, hashlib.sha256(GFP.encode()).hexdigest(), None, '880127b1a72e0b1752a0f5b89da7e3106301870e9bdde397eca3a8c57af8de94'),
    '500': ('T1079', 505, '755cff0de1fa657782bc064dfbb72427cfb78521d01ebe10eb42ed05e324b8d9', 'https://predictioncenter.org/casp14/target.cgi?target=T1079&view=sequence', '4d883715132a477d61cd2b58d76c8e1c0dc25199fe83307c0bb0349c4856db75'),
    '1000': ('T1061', 949, '7caafb829beb06d8f8a4e538c78b78c9f9289a4ab54dcc0e1b65411fcaa9d479', 'https://predictioncenter.org/casp14/target.cgi?target=T1061&view=sequence', None),
    '1500': ('P11388', 1531, 'md5:ae87b1102f96ae547f5c389e8403131a', 'https://rest.uniprot.org/uniprotkb/P11388.fasta', None),
    '2000': ('T1044', 2180, '1e76f727493830d097532854fd2469829183984f2f23aad8050a126dd44704d9', 'https://predictioncenter.org/casp14/target.cgi?target=T1044&view=sequence', None),
}
WEIGHTS_SHA256 = 'b53a724294cdd46a45d530b306bced8e429ffee74a4f9a2a897551b30966c415'
BRIDGE_SHA256 = 'c6b4801efbcf5e0054f3be2272983e2c15b8bf82d5088a4ac47fe14cdcfe110b'
STOCK_SHA256 = 'db697fc302e794284e39fae5b178a26a60dc4e848080434567e3b68681119aee'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path); tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False, default=lambda x: str(x) if isinstance(x, Path) else x.item()) + '\n'); tmp.replace(path)


def sequence(text):
    match = re.search(r'<pre[^>]*>(.*?)</pre>', text, re.I | re.S)
    if match: text = html.unescape(re.sub(r'<[^>]*>', '', match.group(1)))
    lines = text.strip().splitlines()
    if not lines or not lines[0].startswith('>') or any(s.startswith('>') for s in lines[1:]): raise ValueError('Expected a single FASTA record')
    return ''.join(''.join(lines[1:]).split()).upper()


def check_sequence(seq, key):
    name, n, expected, _, _ = TARGETS[key]
    actual = 'md5:' + hashlib.md5(seq.encode()).hexdigest() if expected.startswith('md5:') else hashlib.sha256(seq.encode()).hexdigest()
    if len(seq) != n or actual != expected or not re.fullmatch('[A-Z]+', seq): raise ValueError(f'{name}: sequence identity mismatch')
    return seq


def check_msa(path, seq, expected=None):
    h = digest(path)
    if expected and h != expected: raise ValueError(f'MSA SHA256 mismatch: {path}')
    query = []; rows = 0; width = 0
    with Path(path).open() as f:
        for line in f:
            line = line.strip()
            if not line: continue
            if line.startswith('>'):
                if rows and width != len(seq): raise ValueError(f'A3M aligned width mismatch: {path}')
                rows += 1; width = 0
            else:
                if not rows or not re.fullmatch('[A-Za-z-]+', line): raise ValueError(f'Invalid A3M: {path}')
                aligned = ''.join(c for c in line if not c.islower()); width += len(aligned)
                if rows == 1: query.append(aligned)
    if rows < 2 or width != len(seq) or ''.join(query) != seq: raise ValueError(f'A3M lacks matching query and homolog rows: {path}')
    return h, rows


def request(url, data=None):
    with urllib.request.urlopen(urllib.request.Request(url, data=data, headers={'User-Agent': 'alphafold-portable-benchmark/1.0'}), timeout=90) as response: return response.read()


def find_builds(reuse):
    """Reuse checkout-local assets and explicitly selected roots only."""
    roots = [ROOT/'assets', *[Path(p).expanduser() for p in reuse]]
    if os.environ.get('ALPHAFOLD_REUSE_ROOT'): roots.append(Path(os.environ['ALPHAFOLD_REUSE_ROOT']).expanduser())
    builds = []
    if (ROOT/'direct_run.json').is_file():
        cfg = json.loads((ROOT/'direct_run.json').read_text())
        for key in ('build','dependency_build'):
            if cfg.get(key): roots.append(ROOT/Path(cfg[key]))
    for root in roots:
        if not root.is_dir(): continue
        for p in [root, *root.glob('*/.loop/runtime/runner/*/build'), *root.glob('.loop/runtime/runner/*/build')]:
            p = p.resolve()
            if p not in builds: builds.append(p)
    return builds


def select_dependency(assets, builds, explicit=None):
    managed = ROOT/'.alphafold/bridge'
    if managed.exists() and explicit is None:
        from scripts.local_bridge_activation import verify_install
        verify_install(managed,'stock'); verify_install(managed,'native')
        return managed
    candidates = []
    if explicit or os.environ.get('ALPHAFOLD_BRIDGE_BUILD_ROOT'):
        candidates.append(Path(explicit or os.environ['ALPHAFOLD_BRIDGE_BUILD_ROOT']).expanduser())
    else:
        for p in (assets/'installation.json', ROOT/'direct_run.json'):
            if p.is_file():
                value = json.loads(p.read_text()).get('dependency_build')
                if value: candidates.append(p.parent / value)
        candidates.extend(builds)
    for p in candidates:
        p = p.resolve(); venv = p/'cleanroom/venv'; native = p/'native-main/site/coremltools/libcoremlpython.so'
        stock = venv/'lib/python3.12/site-packages/coremltools/libcoremlpython.so'
        if all(q.is_file() for q in (venv/'bin/python', native, stock, p/'cleanroom/bridge/activation-gate.json')) and digest(native) == BRIDGE_SHA256 and digest(stock) == STOCK_SHA256:
            save(assets/'installation.json', {'dependency_build': str(p), 'reused_verified_assets': True})
            return p
    raise FileNotFoundError('Verified macOS installation not found; use --dependency-build once (see BENCHMARK.md).')


def stage_weights(assets, builds):
    path = assets/'params/params_model_3_ptm.npz'
    if path.is_file():
        if digest(path) != WEIGHTS_SHA256: raise ValueError('Model weights SHA256 mismatch')
        return path
    for build in builds:
        for candidate in (build/'gfp_inputs/params/params_model_3_ptm.npz', build/'params/params_model_3_ptm.npz'):
            if candidate.is_file() and digest(candidate) == WEIGHTS_SHA256:
                path.parent.mkdir(parents=True, exist_ok=True); path.symlink_to(candidate.resolve()); return path
    # Official archive identity and model-member identity are distinct pins.
    from scripts.managed_install import download
    downloads = assets/'downloads'; downloads.mkdir(exist_ok=True)
    archive = downloads/'alphafold_params_2022-12-06.tar'
    pin = dict(url='https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar',
               sha256='36d4b0220f3c735f3296d301152b738c9776d16981d054845a68a1370b26cfe3')
    download(archive,pin)
    path.parent.mkdir(parents=True,exist_ok=True)
    pending = path.with_suffix('.partial')
    with tarfile.open(archive) as tar:
        matches = [m for m in tar.getmembers() if Path(m.name).name == path.name]
        if len(matches) != 1 or not matches[0].isfile() or not 0 < matches[0].size <= 1024**3:
            raise ValueError('Unexpected model parameter archive member')
        with tar.extractfile(matches[0]) as src,pending.open('wb') as dst:
            shutil.copyfileobj(src,dst)
    if digest(pending) != WEIGHTS_SHA256: raise ValueError('Extracted model weights SHA256 mismatch')
    pending.replace(path)
    save(downloads/'weights.json',dict(source=pin['url'],archive_sha256=pin['sha256'],model_sha256=WEIGHTS_SHA256))
    return path


def public_msa(directory, seq):
    api = 'https://api.colabfold.com'; ticket = directory/'ticket.json'
    if ticket.is_file(): response = json.loads(ticket.read_text())
    else:
        response = json.loads(request(api+'/ticket/msa', urllib.parse.urlencode({'q': '>101\n'+seq+'\n', 'mode': 'env'}).encode())); save(ticket, response)
    deadline = time.monotonic() + 1800
    while response.get('status') in ('RUNNING', 'PENDING', 'UNKNOWN'):
        if time.monotonic() >= deadline: raise TimeoutError('Public MSA service timeout (1800 seconds); ticket retained')
        time.sleep(10); response = json.loads(request(api+'/ticket/'+response['id'])); print('MSA', response, flush=True)
    if response.get('status') != 'COMPLETE': raise RuntimeError(f'Public MSA service: {response}')
    content = request(api+'/result/download/'+response['id']); archive_sha = hashlib.sha256(content).hexdigest()
    partial = directory/'msa.a3m.partial'
    with tarfile.open(fileobj=io.BytesIO(content), mode='r:gz') as tar, partial.open('wb') as out:
        for name in ('uniref.a3m', 'bfd.mgnify30.metaeuk30.smag30.a3m'):
            member = tar.getmember(name)
            if not member.isfile() or member.size > 512*1024**2: raise ValueError('Unexpected MSA archive member')
            out.write(tar.extractfile(member).read().replace(b'\x00', b'').rstrip() + b'\n')
    check_msa(partial, seq); partial.replace(directory/'msa.a3m')
    return {'source': api, 'mode': 'env', 'ticket': response['id'], 'archive_sha256': archive_sha}


def prepare_target(assets, key, builds, fetch=False):
    name, n, _, url, pinned = TARGETS[key]; directory = assets/'targets'/name; directory.mkdir(parents=True, exist_ok=True)
    fasta = directory/'target.fasta'; msa = directory/'msa.a3m'; receipt = directory/'manifest.json'
    old = json.loads(receipt.read_text()) if receipt.is_file() else None
    if fasta.is_file(): seq = check_sequence(sequence(fasta.read_text()), key)
    else:
        seq = GFP if key == 'gfp' else None
        for b in builds:
            for p in (b/'shape-c3-target-data'/(name+'.fasta'), b/'shape-c4-homologs'/(name+'.fasta'), b/'shape-c5-homologs'/(name+'.fasta'), b/'targets'/name/'target.fasta'):
                if seq is None and p.is_file():
                    try: seq = check_sequence(sequence(p.read_text()), key)
                    except ValueError: continue
        if seq is None and url: seq = check_sequence(sequence(request(url).decode()), key)
        if seq is None: raise FileNotFoundError(f'{name}: missing fixed FASTA; place it in {fasta}')
        fasta.write_text(f'>{name}\n{check_sequence(seq,key)}\n')
    expected = (old or {}).get('msa_sha256') or pinned; provenance = (old or {}).get('provenance', {'source': 'local supplied A3M'})
    profile = (old or {}).get('dataset_profile', 'historical-exact' if pinned else 'local-frozen')
    if not msa.is_file():
        if old: raise FileNotFoundError(f'{name}: frozen MSA missing; restore original bytes')
        for b in builds:
            candidates = [b/'targets'/name/'msa.a3m']
            if key == 'gfp': candidates.append(b/'gfp_inputs/uniref.a3m')
            for d in (b/'shape-c4-homologs', b/'shape-c5-homologs'):
                if d.is_dir(): candidates.extend(d.rglob('*.a3m'))
            for p in candidates:
                if not p.is_file(): continue
                try: check_msa(p, seq, expected)
                except (ValueError, OSError, UnicodeError): continue
                shutil.copyfile(p, msa); provenance = {'source': 'reused local alignment', 'original_path': str(p)}; break
            if msa.is_file(): break
        if not msa.is_file():
            if not fetch: raise FileNotFoundError(f'{name}: missing homolog MSA; use --fetch-msas once')
            print(name+': acquiring a fresh public dataset; historical comparisons require identical hashes',flush=True)
            provenance = public_msa(directory, seq)
            expected = None; profile = 'public-colabfold-env-'+time.strftime('%Y%m%d')
    h, rows = check_msa(msa, seq, expected)
    manifest = {'target': name, 'length': n, 'sequence_sha256': hashlib.sha256(seq.encode()).hexdigest(), 'fasta_sha256': digest(fasta), 'msa_sha256': h, 'msa_rows': rows, 'sequence_source': url or 'archived GFP sequence', 'provenance': provenance, 'dataset_profile':profile, 'historical_msa_sha256':pinned, 'historical_msa_match':bool(pinned and h == pinned)}
    if old and any(old.get(k) != manifest[k] for k in ('target','length','sequence_sha256','fasta_sha256','msa_sha256','msa_rows')): raise ValueError('Frozen benchmark manifest differs')
    if not old: save(receipt, manifest)
    return dict(manifest, fasta=str(fasta), msa=str(msa))
