"""Fetch official crystal structures, DSSP source and a hash-verified TM-align wheel."""
import hashlib
import json
import os
from pathlib import Path
import urllib.request
import zipfile


def main():
  work = Path(os.environ['LOOP_BUILD_ROOT']) / 'structure-analysis'
  work.mkdir(exist_ok=True)
  report = dict(status='FAIL', sources=[], gates={})
  def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={
        'User-Agent': 'alphafold-macos-structure-validation'}), timeout=60) as r:
      return r.read()
  def retain(url, target):
    data = get(url)
    target.write_bytes(data)
    report['sources'].append(dict(url=url, path=str(target),
        sha256=hashlib.sha256(data).hexdigest(), bytes=len(data)))
    return data
  for pdb in ('1GFL', '1W7S', '1EMA'):
    data = retain(f'https://files.rcsb.org/download/{pdb}.pdb', work / (pdb + '.pdb'))
    report['gates'][pdb + '_actual_atoms'] = b'ATOM  ' in data and pdb.encode() in data[:100]
  revision = json.loads(get('https://api.github.com/repos/PDB-REDO/dssp/commits/trunk'))['sha']
  retain('https://raw.githubusercontent.com/PDB-REDO/dssp/' + revision + '/libdssp/src/dssp.cpp',
         work / 'dssp-upstream.cpp')
  metadata = json.loads(get('https://pypi.org/pypi/tmtools/json'))
  wheels = [f for f in metadata['urls'] if 'cp312' in f['filename'] and
            'macosx' in f['filename'] and 'arm64' in f['filename']]
  wheel = next(iter(wheels))
  path = work / wheel['filename']
  data = retain(wheel['url'], path)
  report['gates']['wheel_sha256_matches_pypi'] = hashlib.sha256(data).hexdigest() == wheel['digests']['sha256']
  if not report['gates']['wheel_sha256_matches_pypi']:
    raise ValueError('TM-tools wheel checksum mismatch')
  with zipfile.ZipFile(path) as z:
    z.extractall(work / 'python')
  report.update(tmtools_version=metadata['info']['version'], dssp_revision=revision)
  report['status'] = 'PASS' if all(report['gates'].values()) else 'FAIL'
  (work / 'input-gate.json').write_text(json.dumps(report, indent=2))
  print(json.dumps(report, indent=2))


if __name__ == '__main__':
  main()
